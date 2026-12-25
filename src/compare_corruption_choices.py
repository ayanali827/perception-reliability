"""Effect of implementation choices of the LiDAR corruptions, on the tuning slice only.

1. Fog: KITTI-C passes KITTI intensities (0..1) to a simulator that rounds them to integers,
   as if they were 0..255. I scale them to 0..255 first; "unscaled" is the literal KITTI-C call.
2. Beam reduction: beams from the elevation angle (used) or from the scan order of the file.
3. Snow: a control run of the snow simulator without any snow, to separate the effect of its
   detection threshold from that of the snowflakes.
"""
from __future__ import annotations

import json
import tempfile
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

import corrupt
from common import ROOT, load_config, make_parser, project_path, read_ids, setup_logging
from evaluate import evaluate_annotations, git_state, load_ground_truth, load_predictions
from kitti_utils import load_points
from run_lidar import predict

SPLIT = "tune_slice"


def fog(scale: float) -> Callable[..., np.ndarray]:
    return lambda cfg, points, severity, frame: corrupt.lidar_fog(
        points, severity, [], None, np.random.default_rng(corrupt.frame_seed(cfg, "lidar", "fog", severity, frame)),
        cfg, scale)


def beams(assign: Callable[[np.ndarray], np.ndarray]) -> Callable[..., np.ndarray]:
    return lambda cfg, points, severity, frame: points[
        assign(points) % int(corrupt.level(cfg, "beam_keep_every", severity)) == 0]


def clear_air(cfg: dict[str, Any], points: np.ndarray, severity: int, frame: str) -> np.ndarray:
    rng = np.random.default_rng(corrupt.frame_seed(cfg, "lidar", "snow", severity, frame))
    return corrupt.lidar_snow(points, severity, [], None, rng, cfg, snowflakes=False)


VARIANTS = {"fog_scaled": fog(corrupt.INTENSITY_SCALE), "fog_unscaled": fog(1.0),
            "beams_by_elevation": beams(corrupt.assign_beams), "beams_by_scan_order": beams(corrupt.scan_order_beams),
            "snow_simulator_without_snow": clear_air}


def main() -> None:
    args = make_parser(__doc__).parse_args()
    cfg = load_config(args.config)
    logger = setup_logging(cfg, "compare_corruption_choices")
    out = project_path(cfg, "results") / "tune" / cfg["models"]["lidar"] / "corruption_choices.json"
    if out.exists() and not args.force:
        logger.info("%s exists; skipping (use --force)", out)
        return
    ids, root = read_ids(ROOT / "splits" / f"{SPLIT}.txt"), project_path(cfg, "kitti_root")
    gt = load_ground_truth(root, ids)
    variants: dict[str, Any] = {}
    for name, make in VARIANTS.items():
        for severity in cfg["corruptions"]["severities"][:1 if make is clear_air else None]:
            with tempfile.TemporaryDirectory() as folder:
                data, detections = Path(folder) / "data", Path(folder) / "detections"
                data.mkdir(), detections.mkdir()
                for frame in ids:
                    points = load_points(root / "training" / "velodyne" / f"{frame}.bin")
                    make(cfg, points, severity, frame).astype(np.float32).tofile(data / f"{frame}.bin")
                predict(cfg, ids, data, detections)
                variants[f"{name}_s{severity}"] = evaluate_annotations(gt, load_predictions(detections, ids), "lidar", cfg)
            logger.info("%s s%d done", name, severity)
    out.write_text(json.dumps({"split": SPLIT, "num_frames": len(ids), "git": git_state(),
                               "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                               "variants": variants}, indent=2, allow_nan=False) + "\n")
    logger.info("wrote %s", out)


if __name__ == "__main__":
    main()
