"""Is the fusion gain larger than chance? Paired bootstrap over frames.

gain = AP_fused - AP_LiDAR, Car moderate 3D AP (R40), on the evaluation subset. Each resample
draws the 500 frames with replacement and scores both outputs on the same frames, so the
difficulty of the frames cancels. Reported: the 2.5 % and 97.5 % quantiles of the gain. An
interval that contains 0 means that the data do not show a difference.

Conditions: clean, every corruption at its highest severity, and the calibration errors. The
intervals are per condition, without correction for multiple comparisons.
Output: ``results/fusion/gain_bootstrap.json``.
"""
from __future__ import annotations

import json
import tempfile
from datetime import datetime, timezone
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from common import ROOT, load_config, make_parser, project_path, read_ids, setup_logging
from evaluate import METRIC_3D, git_state, load_ground_truth, load_predictions, official_ap
from fuse import MODEL, conditions, fuse_split
from inference import prediction_dir

SPLIT = "val_subset"
QUANTILES = (0.025, 0.975)


def selected(cfg: dict[str, Any]) -> list[str]:
    """Clean, highest severity of each corruption, calibration errors."""
    highest = f"_s{max(cfg['corruptions']['severities'])}"
    return [n for n in conditions(cfg) if n == "clean" or n.endswith(highest) or n.startswith("miscalibration")]


def gain_interval(name: str, cfg: dict[str, Any], alpha: float) -> dict[str, Any]:
    """Measured gain and its 95 % interval for one condition."""
    ids, case = read_ids(ROOT / "splits" / f"{SPLIT}.txt"), conditions(cfg)[name]
    gt = load_ground_truth(project_path(cfg, "kitti_root"), ids)
    lidar = load_predictions(prediction_dir(cfg, SPLIT, cfg["models"]["lidar"], case.lidar), ids)
    with tempfile.TemporaryDirectory() as folder:
        fuse_split(cfg, SPLIT, case, alpha, Path(folder))
        fused = load_predictions(Path(folder), ids)

    def gain(pick: np.ndarray) -> float:
        lidar_ap, fused_ap = (official_ap([gt[i] for i in pick], [side[i] for i in pick], "Car", METRIC_3D,
                                          cfg["evaluation"]["iou_3d_car"])["r40"]["moderate"] for side in (lidar, fused))
        return fused_ap - lidar_ap

    rng = np.random.default_rng(cfg["seed"])
    samples = [gain(rng.integers(0, len(ids), len(ids))) for _ in range(cfg["evaluation"]["bootstrap_resamples"])]
    low, high = (float(q) for q in np.quantile(samples, QUANTILES))
    return {"condition": name, "gain": gain(np.arange(len(ids))), "ci95": [low, high], "excludes_zero": low > 0 or high < 0}


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--workers", type=int, help="parallel processes (default: corruptions.workers)")
    args = parser.parse_args()
    cfg = load_config(args.config)
    logger = setup_logging(cfg, "fusion_uncertainty")
    out = project_path(cfg, "results") / MODEL / "gain_bootstrap.json"
    if out.exists() and not args.force:
        logger.info("%s exists; skipping (use --force)", out)
        return
    alpha = json.loads((out.parent / "alpha.json").read_text())["alpha"]
    with get_context("spawn").Pool(args.workers or cfg["corruptions"]["workers"]) as pool:
        rows = pool.map(partial(gain_interval, cfg=cfg, alpha=alpha), selected(cfg), chunksize=1)
    out.write_text(json.dumps({
        "quantity": "fused - LiDAR-only, Car moderate 3D AP R40", "split": SPLIT, "alpha": alpha,
        "resamples": cfg["evaluation"]["bootstrap_resamples"], "seed": cfg["seed"], "conditions": rows,
        "git": git_state(), "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}, indent=2) + "\n")
    for row in rows:
        logger.info("%s", row)
    logger.info("wrote %s", out)


if __name__ == "__main__":
    main()
