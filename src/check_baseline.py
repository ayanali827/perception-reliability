"""Sanity check: PointPillars on the clean subset against the published full-val score.

The OpenPCDet model zoo publishes Car moderate 3D AP with 11 recall points (R11), so R11 is
compared with R11; R40 is stored next to it. The subset has fewer frames than the full val
split, so a 95 % percentile bootstrap over frames shows how far chance alone can move the AP:
frames are drawn with replacement B times, the AP is recomputed, and the 2.5 and 97.5 %
quantiles are reported.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from common import ROOT, load_config, make_parser, project_path, read_ids, setup_logging
from evaluate import METRIC_3D, git_state, load_ground_truth, load_predictions, official_ap
from inference import prediction_dir

SPLIT = "val_subset"
QUANTILES = (0.025, 0.975)


def bootstrap_ap(gt: list[Any], dt: list[Any], min_iou: float, resamples: int, seed: int) -> dict[str, list[float]]:
    """95 % interval of Car moderate 3D AP over frame resamples, for R40 and R11."""
    rng = np.random.default_rng(seed)
    values: dict[str, list[float]] = {"r40": [], "r11": []}
    for _ in range(resamples):
        pick = rng.integers(0, len(gt), len(gt))
        ap = official_ap([gt[i] for i in pick], [dt[i] for i in pick], "Car", METRIC_3D, min_iou)
        for key in values:
            values[key].append(ap[key]["moderate"])
    return {key: [float(q) for q in np.quantile(v, QUANTILES)] for key, v in values.items()}


def main() -> None:
    args = make_parser(__doc__).parse_args()
    cfg = load_config(args.config)
    logger = setup_logging(cfg, "check_baseline")
    model = cfg["models"]["lidar"]
    out = project_path(cfg, "results") / "sanity" / f"{model}_vs_published.json"
    if out.exists() and not args.force:
        logger.info("%s exists; skipping (use --force)", out)
        return
    ids_file = ROOT / "splits" / f"{SPLIT}.txt"
    ids = read_ids(ids_file)
    gt = load_ground_truth(project_path(cfg, "kitti_root"), ids)
    dt = load_predictions(prediction_dir(cfg, SPLIT, model, "clean"), ids)
    ev = cfg["evaluation"]
    measured = {k: v["moderate"] for k, v in official_ap(gt, dt, "Car", METRIC_3D, ev["iou_3d_car"]).items()}
    published = float(cfg["models"]["lidar_published_car_moderate_3d_r11"])
    interval = bootstrap_ap(gt, dt, ev["iou_3d_car"], ev["bootstrap_resamples"], cfg["seed"])
    result = {
        "model": model, "split": SPLIT, "num_frames": len(ids), "metric": "Car moderate 3D AP, IoU 0.7",
        "published_r11_full_val": published, "measured": measured,
        "gap_r11": measured["r11"] - published,
        "bootstrap": {"resamples": ev["bootstrap_resamples"], "seed": cfg["seed"], "ci95": interval},
        "split_sha256": hashlib.sha256(ids_file.read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
        "git": git_state(), "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    logger.info("wrote %s", out)


if __name__ == "__main__":
    main()
