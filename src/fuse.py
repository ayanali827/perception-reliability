"""Late fusion of PointPillars 3D boxes with YOLOv8 2D boxes, and its stress tests.

For every frame:
  1. Each LiDAR 3D box is projected to an image box (min/max of its eight projected corners).
  2. LiDAR and camera boxes of the same class are matched one to one by the Hungarian
     algorithm, maximising the total IoU over pairs with IoU >= ``match_iou_2d``.
  3. Scores: matched    s = 1 - (1 - s_L)(1 - s_C)   (noisy OR)
             LiDAR only s = alpha * s_L
             camera only: counted, not output, because there is no 3D box.
The 3D box is always the LiDAR box, so fusion changes the confidence, not the position.
``alpha`` is chosen on the tuning slice only (highest clean Car moderate 3D AP, R40).

Conditions: weather corrupts both sensors at the same severity; sensor-specific corruptions
hit one sensor and the other stays clean; ``camera_black`` is a camera failure;
``miscalibration_*deg`` rotates the extrinsic calibration used for step 1.

Monitor signal, saved per frame in ``results/fusion/monitor/<condition>.csv``: the share of
deployed LiDAR cars (score >= threshold, visible in the image) that have a camera match.
"""
from __future__ import annotations

import csv
import json
import logging
import tempfile
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

import run_camera
from common import ROOT, load_config, make_parser, project_path, read_ids, setup_logging
from evaluate import (METRIC_3D, evaluate_folder, git_state, load_ground_truth, load_predictions, official_ap,
                      pairwise_iou_2d, result_path)
from inference import prediction_dir
from kitti_utils import Calibration, Label, box_corners_rect, box_to_image, read_labels
from run_sweep import condition_name, run_condition

MODEL = "fusion"
MONITOR_CLASS = "Car"
WEATHER = ("fog", "snow")       # corrupt both sensors


@dataclass(frozen=True)
class Condition:
    """Inputs of one fusion run: the condition of each sensor and the calibration error."""

    lidar: str = "clean"
    camera: str = "clean"
    rotation_deg: float = 0.0


def conditions(cfg: dict[str, Any]) -> dict[str, Condition]:
    """All fusion conditions by name."""
    corruptions = cfg["corruptions"]
    cases = {"clean": Condition()}
    for severity in corruptions["severities"]:
        for name in dict.fromkeys(corruptions["lidar"] + corruptions["camera"]):
            full = condition_name(name, severity)
            cases[full] = Condition(full if name in corruptions["lidar"] else "clean",
                                    full if name in corruptions["camera"] else "clean")
            assert name in WEATHER or "clean" in (cases[full].lidar, cases[full].camera)
    cases["camera_black"] = Condition(camera="black")
    for angle in cfg["fusion"]["extrinsic_rotation_deg"]:
        cases[f"miscalibration_{angle}deg"] = Condition(rotation_deg=angle)
    return cases


# ---------------------------------------------------------------- geometry

def rotate_extrinsics(calib: Calibration, angle_deg: float) -> Calibration:
    """Calibration with a yaw error: Tr' = [R_y(a) R | t], Tr = [R | t].

    The axis is the vertical (y) axis of the camera, so objects shift sideways in the image by
    about f * tan(a), 13 px per degree for KITTI (f = 721 px). The sensor position is unchanged.
    """
    a = np.radians(angle_deg)
    rot = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    return replace(calib, tr=np.column_stack([rot @ calib.tr[:, :3], calib.tr[:, 3]]))


def project_box(label: Label, calib: Calibration, assumed: Calibration, image_hw: tuple[int, int]) -> np.ndarray | None:
    """Image box of a LiDAR detection, or None if it is not (fully) in front of the camera.

    ``label`` is stored in the rect frame, computed with the true ``calib``. It is taken back to
    the velodyne frame, where it was measured, and projected with the ``assumed`` calibration.
    """
    corners = calib.rect_to_velo(box_corners_rect(label.dims_hwl, label.location, label.rotation_y))
    return box_to_image(assumed.velo_to_rect(corners), assumed, image_hw)


# ---------------------------------------------------------------- fusion

def match_boxes(lidar: np.ndarray, camera: np.ndarray, lidar_cls: np.ndarray, camera_cls: np.ndarray,
                min_iou: float) -> list[tuple[int, int]]:
    """One-to-one (LiDAR, camera) pairs of equal class with IoU >= ``min_iou``, maximum total IoU."""
    iou = pairwise_iou_2d(lidar, camera)
    iou[(iou < min_iou) | (lidar_cls[:, None] != camera_cls[None, :])] = 0.0
    rows, cols = linear_sum_assignment(iou, maximize=True)
    return [(int(i), int(j)) for i, j in zip(rows, cols) if iou[i, j] > 0]


def fuse_scores(lidar: np.ndarray, camera: np.ndarray, pairs: list[tuple[int, int]], alpha: float) -> np.ndarray:
    """Fused score of every LiDAR box: noisy OR if matched, else alpha * s_L."""
    fused = alpha * lidar
    for i, j in pairs:
        fused[i] = 1 - (1 - lidar[i]) * (1 - camera[j])
    return fused


@dataclass(frozen=True)
class FusedFrame:
    """Fused score of every LiDAR detection and the car counts for the monitor."""

    scores: np.ndarray
    lidar_cars: int             # deployed LiDAR cars visible in the image
    matched_cars: int           # of these, with a camera match
    camera_only_cars: int       # deployed camera cars without a LiDAR match


def fuse_detections(lidar: list[Label], camera: list[Label], calib: Calibration, assumed: Calibration,
                    image_hw: tuple[int, int], alpha: float, min_iou: float, threshold: float) -> FusedFrame:
    """Fuse the detections of one frame."""
    boxes = [project_box(x, calib, assumed, image_hw) for x in lidar]
    visible = np.array([i for i, b in enumerate(boxes) if b is not None], dtype=int)
    scores_l, scores_c = (np.array([x.score for x in side], dtype=float) for side in (lidar, camera))
    cls_l, cls_c = (np.array([x.cls for x in side], dtype=object) for side in (lidar, camera))
    pairs = [(int(visible[i]), j) for i, j in match_boxes(
        np.array([boxes[i] for i in visible]).reshape(-1, 4), np.array([x.box2d for x in camera]).reshape(-1, 4),
        cls_l[visible], cls_c, min_iou)]
    fused = fuse_scores(scores_l, scores_c, pairs, alpha)
    monitored = {int(i) for i in visible if cls_l[i] == MONITOR_CLASS and scores_l[i] >= threshold}
    matched_camera = {j for _, j in pairs}
    return FusedFrame(fused, len(monitored), sum(i in monitored for i, _ in pairs), sum(
        c == MONITOR_CLASS and s >= threshold and j not in matched_camera
        for j, (c, s) in enumerate(zip(cls_c, scores_c))))


def rescored(text: str, scores: np.ndarray) -> str:
    """KITTI prediction file with its score column (field 16) replaced; boxes stay as they are."""
    lines = [line for line in text.splitlines() if line.strip()]
    return "".join(" ".join(line.split()[:15] + [f"{s:.6f}"]) + "\n" for line, s in zip(lines, scores, strict=True))


def fuse_split(cfg: dict[str, Any], split: str, condition: Condition, alpha: float, out: Path) -> list[dict[str, Any]]:
    """Write fused predictions of a split to ``out``; return the monitor counts per frame."""
    root = project_path(cfg, "kitti_root") / "training"
    lidar_dir = prediction_dir(cfg, split, cfg["models"]["lidar"], condition.lidar)
    camera_dir = prediction_dir(cfg, split, run_camera.model_name(cfg), condition.camera)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for frame in read_ids(ROOT / "splits" / f"{split}.txt"):
        calib = Calibration.from_file(root / "calib" / f"{frame}.txt")
        with Image.open(root / "image_2" / f"{frame}.png") as image:
            width, height = image.size
        lidar_file = lidar_dir / f"{frame}.txt"
        fused = fuse_detections(read_labels(lidar_file), read_labels(camera_dir / f"{frame}.txt"), calib,
                                rotate_extrinsics(calib, condition.rotation_deg), (height, width), alpha,
                                cfg["fusion"]["match_iou_2d"], cfg["evaluation"]["deployed_score_threshold"])
        (out / f"{frame}.txt").write_text(rescored(lidar_file.read_text(), fused.scores))
        rows.append({"frame": frame, "lidar_cars": fused.lidar_cars, "matched_cars": fused.matched_cars,
                     "camera_only_cars": fused.camera_only_cars})
    return rows


def tune_alpha(cfg: dict[str, Any], path: Path) -> float:
    """Pick alpha on the clean tuning slice (ties: the larger alpha) and save all candidates."""
    split = "tune_slice"
    ids = read_ids(ROOT / "splits" / f"{split}.txt")
    gt = load_ground_truth(project_path(cfg, "kitti_root"), ids)

    def ap(folder: Path) -> float:
        return official_ap(gt, load_predictions(folder, ids), "Car", METRIC_3D,
                           cfg["evaluation"]["iou_3d_car"])["r40"]["moderate"]

    values = {}
    for alpha in cfg["fusion"]["alpha_grid"]:
        with tempfile.TemporaryDirectory() as folder:
            fuse_split(cfg, split, Condition(), alpha, Path(folder))
            values[alpha] = ap(Path(folder))
    best = max(values, key=lambda a: (values[a], a))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "alpha": best, "split": split, "num_frames": len(ids), "objective": "Car moderate 3D AP R40, clean",
        "candidates": [{"alpha": a, "ap_3d_moderate_r40": v} for a, v in values.items()],
        "lidar_only": ap(prediction_dir(cfg, split, cfg["models"]["lidar"], "clean")),
        "git": git_state(), "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")},
        indent=2) + "\n")
    return best


def monitor_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Pooled match rate and its mean over the frames that have at least one LiDAR car."""
    cars, matched = (np.array([r[k] for r in rows]) for k in ("lidar_cars", "matched_cars"))
    has = cars > 0
    return {"match_rate": float(matched.sum() / cars.sum()) if cars.any() else None,
            "mean_frame_match_rate": float((matched[has] / cars[has]).mean()) if has.any() else None,
            "frames_with_lidar_cars": int(has.sum()), "lidar_cars": int(cars.sum()),
            "matched_cars": int(matched.sum()), "camera_only_cars": int(sum(r["camera_only_cars"] for r in rows))}


def run_fusion(cfg: dict[str, Any], config_path: Path, name: str, condition: Condition, alpha: float, force: bool,
               logger: logging.Logger) -> None:
    """Fuse, evaluate and save one condition on the evaluation subset."""
    split = "val_subset"
    result = result_path(cfg, MODEL, name, split)
    if result.exists() and not force:
        logger.info("%s exists; skipping", result.name)
        return
    with tempfile.TemporaryDirectory() as folder:
        rows = fuse_split(cfg, split, condition, alpha, Path(folder))
        evaluate_folder(cfg, config_path, Path(folder), MODEL, name, "fusion", split)
    monitor = project_path(cfg, "results") / MODEL / "monitor" / f"{name}.csv"
    monitor.parent.mkdir(exist_ok=True)
    with monitor.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    data = json.loads(result.read_text())
    data["fusion"] = {"alpha": alpha, "inputs": vars(condition), "monitor": monitor_summary(rows)}
    result.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    logger.info("wrote %s", result)


# ---------------------------------------------------------------- summary

def summary(cfg: dict[str, Any], cases: dict[str, Condition]) -> list[dict[str, Any]]:
    """One row per condition, from the JSON files only.

    gain_3d = fused - LiDAR 3D AP (the camera alone has no 3D output);
    gain_2d = fused - best single-sensor 2D AP; degradation = fused 3D AP / clean fused 3D AP.
    """
    def metrics(model: str, condition: str) -> dict[str, Any]:
        return json.loads(result_path(cfg, model, condition, "val_subset").read_text())

    def ap(data: dict[str, Any], key: str) -> float:
        return data["metrics"][key]["Car"]["r40"]["moderate"]

    clean = ap(metrics(MODEL, "clean"), "ap_3d")
    rows = []
    for name, case in cases.items():
        fused = metrics(MODEL, name)
        lidar, camera = metrics(cfg["models"]["lidar"], case.lidar), metrics(run_camera.model_name(cfg), case.camera)
        car = {k: d["metrics"]["car"] for k, d in (("lidar", lidar), ("fused", fused))}
        rows.append({
            "condition": name, "lidar_ap3d": ap(lidar, "ap_3d"), "fused_ap3d": ap(fused, "ap_3d"),
            "gain_3d": ap(fused, "ap_3d") - ap(lidar, "ap_3d"), "degradation": ap(fused, "ap_3d") / clean,
            "lidar_ap2d": ap(lidar, "ap_2d_iou50"), "camera_ap2d": ap(camera, "ap_2d_iou50"),
            "fused_ap2d": ap(fused, "ap_2d_iou50"),
            "gain_2d": ap(fused, "ap_2d_iou50") - max(ap(lidar, "ap_2d_iou50"), ap(camera, "ap_2d_iou50")),
            **{f"{k}_{m}": v for k, c in car.items() for m, v in (
                ("d_ece", c["d_ece"]["value"]), ("silent_miss", c["silent_miss_rate"]["value"]),
                ("silent_miss_loose", c["silent_miss_rate_loose"]["value"]),
                ("fp_per_frame", c["false_positives_per_frame"]), ("recall", c["recall"]["all"]["value"]))},
            "match_rate": fused["fusion"]["monitor"]["match_rate"],
            "camera_only_cars": fused["fusion"]["monitor"]["camera_only_cars"]})
    return rows


def main() -> None:
    args = make_parser(__doc__).parse_args()
    cfg = load_config(args.config)
    logger = setup_logging(cfg, "fuse")
    run_condition(cfg, args.config, "camera", "black", 0, "val_subset", args.force, logger)
    alpha_file = project_path(cfg, "results") / MODEL / "alpha.json"
    alpha = (json.loads(alpha_file.read_text())["alpha"] if alpha_file.exists() and not args.force
             else tune_alpha(cfg, alpha_file))
    logger.info("alpha = %s", alpha)
    cases = conditions(cfg)
    for name, condition in cases.items():
        run_fusion(cfg, args.config, name, condition, alpha, args.force, logger)
    rows = summary(cfg, cases)
    path = project_path(cfg, "logs") / "fusion_summary.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    logger.info("wrote %s (%d rows)", path, len(rows))


if __name__ == "__main__":
    main()
