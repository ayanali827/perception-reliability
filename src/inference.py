"""Shared command line and caching for the detector scripts: predict, then evaluate."""
from __future__ import annotations

import argparse
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from common import ROOT, load_config, make_parser, project_path, read_ids, setup_logging
from evaluate import evaluate_folder, result_path

# predict(cfg, frame IDs, input folder, output folder): writes one KITTI-format file per frame
Predictor = Callable[[dict[str, Any], list[str], Path, Path], None]


def prediction_dir(cfg: dict[str, Any], split: str, model: str, condition: str) -> Path:
    """Cache folder of the KITTI-format detections of one condition."""
    return project_path(cfg, "predictions") / split / model / condition


def ensure_predictions(cfg: dict[str, Any], predict: Predictor, ids: list[str], data_dir: Path,
                       out: Path, force: bool = False) -> bool:
    """Run ``predict`` unless the cached folder is complete; return True if it ran.

    Files are written to a temporary folder that is renamed at the end, so an interrupted
    run never leaves a partial cache behind.
    """
    if not force and out.is_dir() and {p.stem for p in out.glob("*.txt")} == set(ids):
        return False
    partial = out.with_name(out.name + ".partial")
    for old in (partial, out):
        if old.exists():
            shutil.rmtree(old)      # only this script's own cache folders
    partial.mkdir(parents=True)
    predict(cfg, ids, data_dir, partial)
    partial.rename(out)
    return True


def run_detector(description: str, script: str, sensor: str, input_folder: str,
                 model_name: Callable[[dict[str, Any]], str], predict: Predictor) -> None:
    """Command line shared by run_lidar.py and run_camera.py."""
    parser: argparse.ArgumentParser = make_parser(description)
    parser.add_argument("--condition", default="clean", help="condition name, e.g. clean or fog_s3")
    parser.add_argument("--data-dir", type=Path, help=f"input folder (default: the KITTI {input_folder} folder)")
    parser.add_argument("--split", choices=("val_subset", "tune_slice"), default="val_subset")
    args = parser.parse_args()
    if (args.condition == "clean") != (args.data_dir is None):
        parser.error("--data-dir is required for corrupted conditions and not allowed for clean")
    cfg = load_config(args.config)
    logger = setup_logging(cfg, script)
    model = model_name(cfg)
    result = result_path(cfg, model, args.condition, args.split)
    if result.exists() and not args.force:
        logger.info("%s exists; skipping (use --force)", result)
        return
    ids = read_ids(ROOT / "splits" / f"{args.split}.txt")
    data_dir = args.data_dir or project_path(cfg, "kitti_root") / "training" / input_folder
    out = prediction_dir(cfg, args.split, model, args.condition)
    ran = ensure_predictions(cfg, predict, ids, data_dir, out, args.force)
    logger.info("%s predictions for %d frames in %s", "wrote" if ran else "reused", len(ids), out)
    logger.info("wrote %s", evaluate_folder(cfg, args.config, out, model, args.condition, sensor, args.split))
