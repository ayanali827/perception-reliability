"""YOLOv8 (pretrained on COCO) inference on the left colour images, then evaluation.

COCO classes are mapped to KITTI classes by the config. Several COCO classes can map to one
KITTI class (car, truck, bus -> Car), and YOLO removes duplicates only within a COCO class,
so non-maximum suppression is applied once more after the mapping.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("YOLO_AUTOINSTALL", "false")     # never let Ultralytics change the environment

from common import project_path
from inference import run_detector


def model_name(cfg: dict[str, Any]) -> str:
    return Path(cfg["models"]["camera"]["weights"]).stem


def load_model(cfg: dict[str, Any]) -> Any:
    """Load the configured weights; they must already be on disk."""
    from ultralytics import YOLO

    weights = project_path(cfg, "yolo_weights_dir") / cfg["models"]["camera"]["weights"]
    if not weights.is_file():
        raise FileNotFoundError(f"{weights} (see setup/INSTALL.md)")
    return YOLO(str(weights))


def to_kitti_lines(boxes: Any, names: dict[int, str], class_map: dict[str, str], nms_iou: float) -> list[str]:
    """Map classes, merge duplicates and format detections as KITTI lines.

    Fields without meaning for a 2D detector get KITTI's "unknown" values (-1, -10, -1000).
    """
    import torch
    from torchvision.ops import batched_nms

    if len(boxes) == 0:
        return []
    kitti_names = sorted(set(class_map.values()))
    mapped = [class_map[names[int(c)]] for c in boxes.cls]
    group = torch.tensor([kitti_names.index(m) for m in mapped], device=boxes.conf.device)
    keep = batched_nms(boxes.xyxy, boxes.conf, group, nms_iou).tolist()
    xyxy, conf = boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy()
    return ["{} -1 -1 -10 {:.2f} {:.2f} {:.2f} {:.2f} -1 -1 -1 -1000 -1000 -1000 -10 {:.4f}".format(
        mapped[i], *xyxy[i], conf[i]) for i in keep]


def predict(cfg: dict[str, Any], ids: list[str], data_dir: Path, out: Path) -> None:
    """Write one KITTI-format detection file per frame to ``out``; input is ``<frame>.png``."""
    camera = cfg["models"]["camera"]
    model = load_model(cfg)
    wanted = [i for i, name in model.names.items() if name in camera["class_map"]]
    for frame in ids:
        (result,) = model.predict(str(data_dir / f"{frame}.png"), imgsz=camera["imgsz"], device=0,
                                  conf=camera["conf_threshold"], iou=camera["nms_iou"], classes=wanted, verbose=False)
        lines = to_kitti_lines(result.boxes, model.names, camera["class_map"], camera["nms_iou"])
        (out / f"{frame}.txt").write_text("".join(f"{x}\n" for x in lines))


if __name__ == "__main__":
    run_detector(__doc__, "run_camera", "camera", "image_2", model_name, predict)
