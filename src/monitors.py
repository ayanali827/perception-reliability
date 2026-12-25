"""Runtime monitor signals, tested offline: do they move when the detector gets worse?

Signals per frame; none needs labels, so a car could compute them while driving:
  zone_density    LiDAR points per m^2 in the safety zone ahead (0 < x <= 30 m, |y| <= 2 m)
  points_in_view  LiDAR points that project into the camera image
  brightness      mean grey value / 255
  contrast        standard deviation of the grey values / 255 (RMS contrast)
  match_rate      share of deployed LiDAR cars with a camera match (from ``fuse.py``)

Two tests:
  1. Correlation between the mean signal of a condition and the AP of that condition (Car
     moderate R40: 3D for LiDAR and fusion, 2D for the camera). Conditions are not independent
     samples, so no p-values are given.
  2. Alarm: a frame raises an alarm if its signal leaves the range between the 2.5 % and 97.5 %
     quantiles of the clean TUNING slice. The alarm rate on clean evaluation frames is the
     false-alarm rate; on a corrupted condition it is the detection rate.

The corrupted frames are generated again with the seeds of the sweep, so they are identical.
Output: ``results/monitors/signals_{lidar,camera}.csv`` (per frame) and ``results/monitors/summary.json``.
"""
from __future__ import annotations

import csv
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.stats import pearsonr, spearmanr

from common import ROOT, load_config, make_parser, project_path, read_ids, setup_logging
from corrupt import corrupt_frame
from evaluate import git_state, result_path
from fuse import MODEL as FUSION
from fuse import Condition, conditions, fuse_split
from kitti_utils import Calibration, load_points
from run_sweep import AP_KEY, condition_name, model_name

SIGNALS = {"lidar": ("zone_density", "points_in_view"), "camera": ("brightness", "contrast")}
ALARM_QUANTILES = (0.025, 0.975)
EVAL, TUNE = "val_subset", "tune_slice"


# ---------------------------------------------------------------- signals

def lidar_signals(points: np.ndarray, calib: Calibration, image_hw: tuple[int, int], zone: dict[str, float]
                  ) -> dict[str, float]:
    """Point density in the safety zone and points in the camera view (velodyne frame, metres)."""
    x, y = points[:, 0], points[:, 1]
    area = zone["max_forward_m"] * 2 * zone["max_lateral_m"]
    inside = (x > 0) & (x <= zone["max_forward_m"]) & (np.abs(y) <= zone["max_lateral_m"])
    uv, _ = calib.velo_to_image(points[:, :3].astype(np.float64))     # NaN behind the camera: False below
    seen = (uv[:, 0] >= 0) & (uv[:, 0] < image_hw[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < image_hw[0])
    return {"zone_density": float(inside.sum() / area), "points_in_view": float(seen.sum())}


def camera_signals(image: np.ndarray) -> dict[str, float]:
    """Mean and standard deviation of the grey image, scaled to 0..1."""
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) / 255.0
    return {"brightness": float(grey.mean()), "contrast": float(grey.std())}


def frame_signals(job: tuple[str, str, str, int, str], cfg: dict[str, Any]) -> dict[str, Any]:
    """Signals of one frame; ``job`` is (split, sensor, corruption, severity, frame)."""
    split, sensor, corruption, severity, frame = job
    cv2.setNumThreads(1)
    train = project_path(cfg, "kitti_root") / "training"
    image_file = str(train / "image_2" / f"{frame}.png")
    if corruption != "clean":
        data = corrupt_frame(cfg, sensor, corruption, severity, frame)
    else:
        data = load_points(train / "velodyne" / f"{frame}.bin") if sensor == "lidar" else cv2.imread(image_file)
    if sensor == "lidar":
        calib = Calibration.from_file(train / "calib" / f"{frame}.txt")
        signals = lidar_signals(data, calib, cv2.imread(image_file).shape[:2], cfg["evaluation"]["safety_zone"])
    else:
        signals = camera_signals(data)
    name = corruption if corruption == "clean" else condition_name(corruption, severity)
    return {"split": split, "condition": name, "frame": frame, **signals}


def jobs(cfg: dict[str, Any], sensor: str) -> list[tuple[str, str, str, int, str]]:
    """Clean tuning slice, and every condition of the evaluation subset."""
    cases = [("clean", 0)] + [(c, s) for c in cfg["corruptions"][sensor] for s in cfg["corruptions"]["severities"]]
    cases += [("black", 0)] if sensor == "camera" else []
    listed = [(TUNE, "clean", 0)] + [(EVAL, c, s) for c, s in cases]
    return [(split, sensor, c, s, f) for split, c, s in listed for f in read_ids(ROOT / "splits" / f"{split}.txt")]


def match_rows(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Match rate per frame that has LiDAR cars: tuning slice fused here, the rest read from disk."""
    folder = project_path(cfg, "results") / FUSION
    alpha = json.loads((folder / "alpha.json").read_text())["alpha"]
    with tempfile.TemporaryDirectory() as scratch:
        counted = {(TUNE, "clean"): fuse_split(cfg, TUNE, Condition(), alpha, Path(scratch))}
    for name in conditions(cfg):
        with (folder / "monitor" / f"{name}.csv").open() as f:
            counted[EVAL, name] = list(csv.DictReader(f))
    return [{"split": split, "condition": name, "frame": r["frame"],
             "match_rate": int(r["matched_cars"]) / int(r["lidar_cars"])}
            for (split, name), rows in counted.items() for r in rows if int(r["lidar_cars"])]


# ---------------------------------------------------------------- tests

def alarm_limits(clean: np.ndarray) -> tuple[float, float]:
    """Normal range of a signal."""
    low, high = np.quantile(clean, ALARM_QUANTILES)
    return float(low), float(high)


def alarm_rate(values: np.ndarray, limits: tuple[float, float]) -> float:
    """Share of frames outside the normal range."""
    return float(((values < limits[0]) | (values > limits[1])).mean())


def analyse(rows: list[dict[str, Any]], signal: str, ap: dict[str, float]) -> dict[str, Any]:
    """Mean, alarm rate and AP per condition, and the correlation of mean and AP."""
    def values(split: str, condition: str) -> np.ndarray:
        return np.array([float(r[signal]) for r in rows if r["split"] == split and r["condition"] == condition])

    limits = alarm_limits(values(TUNE, "clean"))
    table = []
    for condition in dict.fromkeys(r["condition"] for r in rows if r["split"] == EVAL):
        v = values(EVAL, condition)
        table.append({"condition": condition, "ap": ap[condition], "mean": float(v.mean()),
                      "alarm_rate": alarm_rate(v, limits), "frames": len(v)})
    x, y = [t["mean"] for t in table], [t["ap"] for t in table]
    return {"normal_range": limits, "num_conditions": len(table), "pearson": float(pearsonr(x, y)[0]),
            "spearman": float(spearmanr(x, y)[0]), "conditions": table}


def ap_by_condition(cfg: dict[str, Any], model: str, key: str, names: list[str]) -> dict[str, float]:
    """Car moderate AP (R40) of each condition, from the result files."""
    return {n: json.loads(result_path(cfg, model, n, EVAL).read_text())["metrics"][key]["Car"]["r40"]["moderate"]
            for n in names}


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--workers", type=int, help="parallel processes (default: corruptions.workers)")
    args = parser.parse_args()
    cfg = load_config(args.config)
    logger = setup_logging(cfg, "monitors")
    folder = project_path(cfg, "results") / "monitors"
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / "summary.json"
    if out.exists() and not args.force:
        logger.info("%s exists; skipping (use --force)", out)
        return
    signals: dict[str, Any] = {}
    for sensor, names in SIGNALS.items():
        path = folder / f"signals_{sensor}.csv"
        if not path.exists() or args.force:
            with ProcessPoolExecutor(args.workers or cfg["corruptions"]["workers"], get_context("spawn")) as pool:
                rows = list(pool.map(partial(frame_signals, cfg=cfg), jobs(cfg, sensor), chunksize=10))
            with path.open("w", newline="") as f:
                writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            logger.info("wrote %s (%d rows)", path, len(rows))
        with path.open() as f:
            rows = list(csv.DictReader(f))
        ap = ap_by_condition(cfg, model_name(cfg, sensor), AP_KEY[sensor], list(dict.fromkeys(r["condition"] for r in rows)))
        for name in names:
            signals[name] = {"model": model_name(cfg, sensor), **analyse(rows, name, ap)}
    fused_ap = ap_by_condition(cfg, FUSION, "ap_3d", list(conditions(cfg)))
    signals["match_rate"] = {"model": FUSION, **analyse(match_rows(cfg), "match_rate", fused_ap)}
    for name, s in signals.items():
        logger.info("%s: Pearson %.3f, Spearman %.3f over %d conditions", name, s["pearson"], s["spearman"], s["num_conditions"])
    out.write_text(json.dumps({
        "alarm_quantiles": ALARM_QUANTILES, "alarm_range_from": TUNE, "eval_split": EVAL, "signals": signals,
        "git": git_state(), "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}, indent=2,
        allow_nan=False) + "\n")
    logger.info("wrote %s", out)


if __name__ == "__main__":
    main()
