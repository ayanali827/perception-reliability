"""Which COCO classes should count as a KITTI Car? Compared on the tuning slice only.

KITTI labels trucks separately, and a correct truck detection mapped to Car is counted as a
false positive. This script measures the trade-off; it does not change the config.
"""
from __future__ import annotations

import copy
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from common import ROOT, load_config, make_parser, project_path, read_ids, setup_logging
from evaluate import evaluate_annotations, git_state, load_ground_truth, load_predictions
from run_camera import model_name, predict

SPLIT = "tune_slice"
VARIANTS = {"car+truck+bus": (), "car+truck": ("bus",), "car": ("truck", "bus")}     # name -> classes removed


def main() -> None:
    args = make_parser(__doc__).parse_args()
    cfg = load_config(args.config)
    logger = setup_logging(cfg, "compare_class_maps")
    out = project_path(cfg, "results") / "tune" / model_name(cfg) / "class_map_comparison.json"
    if out.exists() and not args.force:
        logger.info("%s exists; skipping (use --force)", out)
        return
    ids, root = read_ids(ROOT / "splits" / f"{SPLIT}.txt"), project_path(cfg, "kitti_root")
    gt = load_ground_truth(root, ids)
    variants = {}
    for name, removed in VARIANTS.items():
        changed = copy.deepcopy(cfg)
        for coco in removed:
            del changed["models"]["camera"]["class_map"][coco]
        with tempfile.TemporaryDirectory() as folder:
            predict(changed, ids, root / "training" / "image_2", Path(folder))
            variants[name] = evaluate_annotations(gt, load_predictions(Path(folder), ids), "camera", changed)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "split": SPLIT, "num_frames": len(ids), "git": git_state(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "variants": variants}, indent=2, allow_nan=False) + "\n")
    logger.info("wrote %s", out)


if __name__ == "__main__":
    main()
