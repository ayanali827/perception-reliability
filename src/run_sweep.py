"""Corruption sweep: for every (sensor, corruption, severity) corrupt, detect, evaluate, clean up.

Conditions with an existing result JSON are skipped, so an interrupted sweep can be resumed.
At the end ``logs/sweep_summary.csv`` is rebuilt from the JSON files. Besides the metrics it
holds the relative corruption error RCE = (AP_clean - AP_corrupted) / AP_clean, where AP is
Car moderate R40: 3D AP for LiDAR, 2D AP at IoU 0.5 for the camera.
"""
from __future__ import annotations

import csv
import json
import logging
import shutil
from pathlib import Path
from typing import Any

import run_camera
import run_lidar
from common import ROOT, load_config, make_parser, project_path, read_ids, setup_logging
from corrupt import write_condition
from evaluate import evaluate_folder, result_path
from inference import ensure_predictions, prediction_dir

PREDICT = {"lidar": run_lidar.predict, "camera": run_camera.predict}
AP_KEY = {"lidar": "ap_3d", "camera": "ap_2d_iou50"}


def model_name(cfg: dict[str, Any], sensor: str) -> str:
    return cfg["models"]["lidar"] if sensor == "lidar" else run_camera.model_name(cfg)


def condition_name(corruption: str, severity: int) -> str:
    """File name of a condition; severity 0 marks a failure without severity levels."""
    return f"{corruption}_s{severity}" if severity else corruption


def run_condition(cfg: dict[str, Any], config_path: Path, sensor: str, corruption: str, severity: int,
                  split: str, force: bool, logger: logging.Logger) -> None:
    """Produce one result JSON; the corrupted data are deleted even if a step fails."""
    model, condition = model_name(cfg, sensor), condition_name(corruption, severity)
    if result_path(cfg, model, condition, split).exists() and not force:
        logger.info("%s/%s exists; skipping", model, condition)
        return
    ids = read_ids(ROOT / "splits" / f"{split}.txt")
    scratch = project_path(cfg, "scratch") / split / sensor / condition
    out = prediction_dir(cfg, split, model, condition)
    try:
        def predict(cfg: dict[str, Any], ids: list[str], data_dir: Path, folder: Path) -> None:
            write_condition(cfg, sensor, corruption, severity, ids, data_dir)
            PREDICT[sensor](cfg, ids, data_dir, folder)

        ensure_predictions(cfg, predict, ids, scratch, out, force)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    logger.info("wrote %s", evaluate_folder(cfg, config_path, out, model, condition, sensor, split))


def summary_row(cfg: dict[str, Any], sensor: str, corruption: str, severity: int, split: str) -> dict[str, Any] | None:
    """One CSV row from the JSON files, or None if the condition has not been run."""
    model = model_name(cfg, sensor)
    condition = "clean" if severity == 0 else condition_name(corruption, severity)
    path, clean_path = (result_path(cfg, model, c, split) for c in (condition, "clean"))
    if not path.exists() or not clean_path.exists():
        return None
    metrics, clean = (json.loads(p.read_text())["metrics"] for p in (path, clean_path))
    ap, ap_clean = (m[AP_KEY[sensor]]["Car"]["r40"]["moderate"] for m in (metrics, clean))
    car = metrics["car"]
    return {"model": model, "corruption": corruption, "severity": severity, "AP_mod": ap,
            "RCE": (ap_clean - ap) / ap_clean, "D-ECE": car["d_ece"]["value"],
            "silent_miss": car["silent_miss_rate"]["value"],
            "silent_miss_loose": car.get("silent_miss_rate_loose", {}).get("value"),
            "recall": car["recall"]["all"]["value"], "fp_per_frame": car["false_positives_per_frame"],
            "failure_auroc": car["failure_auroc"]}


def write_summary(cfg: dict[str, Any], split: str, path: Path) -> int:
    """Write the CSV; return the number of rows."""
    rows = []
    for sensor in PREDICT:
        cases = [("clean", 0)] + [(c, s) for c in cfg["corruptions"][sensor] for s in cfg["corruptions"]["severities"]]
        rows += [r for c, s in cases if (r := summary_row(cfg, sensor, c, s, split)) is not None]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--split", choices=("val_subset", "tune_slice"), default="val_subset")
    parser.add_argument("--sensor", choices=tuple(PREDICT), help="only this sensor")
    parser.add_argument("--corruption", help="only this corruption")
    args = parser.parse_args()
    cfg = load_config(args.config)
    logger = setup_logging(cfg, f"run_sweep_{args.sensor or 'all'}")
    for sensor in [args.sensor] if args.sensor else list(PREDICT):
        for corruption in cfg["corruptions"][sensor]:
            if args.corruption in (None, corruption):
                for severity in cfg["corruptions"]["severities"]:
                    run_condition(cfg, args.config, sensor, corruption, severity, args.split, args.force, logger)
    name = "sweep_summary.csv" if args.split == "val_subset" else "sweep_summary_tune.csv"
    path = project_path(cfg, "logs") / name
    logger.info("wrote %s (%d rows)", path, write_summary(cfg, args.split, path))


if __name__ == "__main__":
    main()
