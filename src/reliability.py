"""Confidence calibration fitted on the tuning slice, and a reliability summary of all conditions.

Two post-hoc maps of the confidence s, with z = logit(s) = ln(s / (1 - s)):
    temperature  p = sigmoid(z / T)         one parameter
    Platt        p = sigmoid(a z + b)       two parameters
Both minimise the negative log-likelihood of "this detection is a true positive" over the
pooled Car detections of the CLEAN tuning slice, and are then applied unchanged to every
condition of the evaluation subset. This tests whether a calibration made in good conditions
survives bad ones. The maps are increasing, so AP and AUROC stay the same; only the meaning of
a score, and hence of a fixed score threshold, changes.

Output: ``results/reliability/calibration.json`` and ``logs/reliability_summary.csv``.
"""
from __future__ import annotations

import csv
import json
import tempfile
from datetime import datetime, timezone
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.optimize import minimize

import run_camera
from common import ROOT, load_config, make_parser, project_path, read_ids, setup_logging
from evaluate import Matches, detection_ece, git_state, load_ground_truth, load_predictions, match_all, result_path
from fuse import MODEL as FUSION
from fuse import Condition, conditions, fuse_split
from inference import prediction_dir
from run_sweep import condition_name

EPS = 1e-6          # keeps logit finite for scores of exactly 0 or 1
FIT_SPLIT, EVAL_SPLIT = "tune_slice", "val_subset"


# ---------------------------------------------------------------- calibration maps

def logit(scores: np.ndarray) -> np.ndarray:
    """ln(s / (1 - s)), with s limited to [EPS, 1 - EPS]."""
    s = np.clip(scores, EPS, 1 - EPS)
    return np.log(s / (1 - s))


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-z))


def nll(z: np.ndarray, correct: np.ndarray) -> float:
    """Mean of -[y ln p + (1 - y) ln(1 - p)], p = sigmoid(z), in a form that cannot overflow."""
    return float(np.mean(np.logaddexp(0, z) - correct * z))


def fit_temperature(scores: np.ndarray, correct: np.ndarray) -> dict[str, float]:
    """T minimising the NLL (searched as ln T, so T > 0)."""
    z = logit(scores)
    best = minimize(lambda p: nll(z / np.exp(p[0]), correct), [0.0], method="Nelder-Mead")
    return {"a": float(np.exp(-best.x[0])), "b": 0.0, "T": float(np.exp(best.x[0]))}


def fit_platt(scores: np.ndarray, correct: np.ndarray) -> dict[str, float]:
    """a, b minimising the NLL."""
    z = logit(scores)
    best = minimize(lambda p: nll(p[0] * z + p[1], correct), [1.0, 0.0], method="Nelder-Mead")
    return {"a": float(best.x[0]), "b": float(best.x[1])}


def calibrate(scores: np.ndarray, params: dict[str, float]) -> np.ndarray:
    """sigmoid(a logit(s) + b)."""
    return sigmoid(params["a"] * logit(scores) + params["b"])


FITS: dict[str, Callable[[np.ndarray, np.ndarray], dict[str, float]]] = {
    "temperature": fit_temperature, "platt": fit_platt}


# ---------------------------------------------------------------- data

def car_matches(cfg: dict[str, Any], split: str, sensor: str, folder: Path) -> Matches:
    """Matched Car detections with the same rule as the result JSONs."""
    ids, ev = read_ids(ROOT / "splits" / f"{split}.txt"), cfg["evaluation"]
    return match_all(load_ground_truth(project_path(cfg, "kitti_root"), ids), load_predictions(folder, ids), sensor,
                     "Car", ev["iou_2d"] if sensor == "camera" else ev["iou_3d_car"], ev)


def matches_of(cfg: dict[str, Any], split: str, model: str, condition: str, alpha: float) -> Matches:
    """Matches of a model in a condition; fused predictions are made again from the cached detections."""
    if model != FUSION:
        sensor = "lidar" if model == cfg["models"]["lidar"] else "camera"
        return car_matches(cfg, split, sensor, prediction_dir(cfg, split, model, condition))
    case = Condition() if condition == "clean" else conditions(cfg)[condition]
    with tempfile.TemporaryDirectory() as folder:
        fuse_split(cfg, split, case, alpha, Path(folder))
        return car_matches(cfg, split, "fusion", Path(folder))


def model_conditions(cfg: dict[str, Any]) -> list[tuple[str, str]]:
    """(model, condition) of every evaluated result, clean first."""
    levels = cfg["corruptions"]["severities"]
    pairs = []
    for sensor, model in (("lidar", cfg["models"]["lidar"]), ("camera", run_camera.model_name(cfg))):
        pairs += [(model, "clean")] + [(model, condition_name(c, s)) for c in cfg["corruptions"][sensor] for s in levels]
    return pairs + [(FUSION, name) for name in conditions(cfg)]


def ece_row(pair: tuple[str, str], cfg: dict[str, Any], alpha: float, params: dict[str, dict[str, dict[str, float]]]
            ) -> dict[str, Any]:
    """D-ECE of one (model, condition) before and after each calibration map."""
    model, condition = pair
    m = matches_of(cfg, EVAL_SPLIT, model, condition, alpha)
    bins = cfg["evaluation"]["calibration_bins"]
    row = {"model": model, "condition": condition, "uncalibrated": detection_ece(m.scores, m.correct, bins)}
    saved = json.loads(result_path(cfg, model, condition, EVAL_SPLIT).read_text())["metrics"]["car"]["d_ece"]["value"]
    if row["uncalibrated"]["value"] != saved:
        raise ValueError(f"{pair}: D-ECE {row['uncalibrated']['value']} differs from the result file ({saved})")
    for name, p in params[model].items():
        row[name] = detection_ece(calibrate(m.scores, p), m.correct, bins)
    return row


# ---------------------------------------------------------------- summary

def summary_rows(cfg: dict[str, Any], calibration: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Reliability metrics of every condition, from the JSON files only."""
    rows = []
    for c in calibration:
        car = json.loads(result_path(cfg, c["model"], c["condition"], EVAL_SPLIT).read_text())["metrics"]["car"]
        miss, loose = car["silent_miss_rate"], car.get("silent_miss_rate_loose", {})
        rows.append({"model": c["model"], "condition": c["condition"], "d_ece": car["d_ece"]["value"],
                     **{f"d_ece_{k}": c[k]["value"] for k in FITS}, "failure_auroc": car["failure_auroc"],
                     "silent_miss": miss["value"], "silent_miss_count": miss["count"], "zone_cars": miss["total"],
                     "silent_miss_loose": loose.get("value"), "fp_per_frame": car["false_positives_per_frame"]})
    return rows


def main() -> None:
    args = make_parser(__doc__).parse_args()
    cfg = load_config(args.config)
    logger = setup_logging(cfg, "reliability")
    results = project_path(cfg, "results")
    out = results / "reliability" / "calibration.json"
    if not out.exists() or args.force:
        alpha = json.loads((results / FUSION / "alpha.json").read_text())["alpha"]
        pairs = model_conditions(cfg)
        fitted: dict[str, Any] = {}
        for model in dict.fromkeys(m for m, _ in pairs):
            m = matches_of(cfg, FIT_SPLIT, model, "clean", alpha)
            fitted[model] = {name: fit(m.scores, m.correct) for name, fit in FITS.items()}
            logger.info("%s: %d detections, %s", model, len(m.scores), fitted[model])
        with get_context("spawn").Pool(cfg["corruptions"]["workers"]) as pool:
            rows = pool.map(partial(ece_row, cfg=cfg, alpha=alpha, params=fitted), pairs, chunksize=1)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "fit_split": FIT_SPLIT, "fit_condition": "clean", "eval_split": EVAL_SPLIT, "map": "sigmoid(a logit(s) + b)",
            "parameters": fitted, "conditions": rows, "git": git_state(),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}, indent=2, allow_nan=False) + "\n")
        logger.info("wrote %s", out)
    rows = summary_rows(cfg, json.loads(out.read_text())["conditions"])
    path = project_path(cfg, "logs") / "reliability_summary.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    logger.info("wrote %s (%d rows)", path, len(rows))


if __name__ == "__main__":
    main()
