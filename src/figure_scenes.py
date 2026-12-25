"""Three example frames: a success, a fog failure and a miscalibration failure.

The frames are picked by rule, not by hand (evaluation subset; a car is found if a detection at
or above the deployed threshold overlaps it with 3D IoU >= 0.7; ties: first frame):
  success         most labelled cars within 40 m and at most partly occluded, all found, no
                  false positive
  fog             largest drop in labelled cars found from clean to the most severe fog, at any
                  distance
  miscalibration  largest drop in LiDAR-camera matches from clean to the largest rotation error
The choice is saved in ``results/qualitative/frames.json``.
"""
from __future__ import annotations

import csv
import json
import tempfile
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle

import run_camera
from common import ROOT, project_path, read_ids
from corrupt import corrupt_frame
from evaluate import Annotation, Matches, git_state, load_ground_truth, load_predictions, match_all
from figure_style import COLOURS, MISSED, NAMES
from fuse import MODEL as FUSION
from fuse import conditions, fuse_split, project_box, rotate_extrinsics
from inference import prediction_dir
from kitti_utils import Calibration, Label, box_corners_rect, load_points

SPLIT, MAX_DISTANCE_M, MAX_OCCLUSION = "val_subset", 40.0, 1
BEV_FORWARD_M, BEV_SIDE_M = 70.0, 20.0


def labels_of(anno: Annotation, threshold: float) -> list[Label]:
    """Detected cars at or above the threshold."""
    return [Label(str(anno["name"][i]), -1, -1, 0.0, anno["bbox"][i], anno["dimensions"][i][[1, 2, 0]],
                  anno["location"][i], float(anno["rotation_y"][i]), float(anno["score"][i]))
            for i in range(len(anno["name"])) if anno["name"][i] == "Car" and anno["score"][i] >= threshold]


def found(m: Matches, threshold: float) -> np.ndarray:
    """Per labelled car: matched by a detection at or above the threshold."""
    return np.nan_to_num(m.gt_score, nan=-np.inf) >= threshold


def considered(m: Matches) -> np.ndarray:
    """Per labelled car: near and visible enough to count for the choice."""
    return (m.gt_distance <= MAX_DISTANCE_M) & (m.gt_occlusion <= MAX_OCCLUSION)


def pick_frames(clean: list[Matches], fog: list[Matches], drop: np.ndarray, threshold: float) -> dict[str, int]:
    """Index of the chosen frame per scene, by the rules in the module docstring."""
    perfect = [int(considered(m).sum()) if found(m, threshold)[considered(m)].all()
               and not (~m.correct & (m.scores >= threshold)).any() else -1 for m in clean]
    lost = [int(found(a, threshold).sum() - found(b, threshold).sum()) for a, b in zip(clean, fog)]
    return {"success": int(np.argmax(perfect)), "fog": int(np.argmax(lost)), "miscalibration": int(np.argmax(drop))}


def outline(ax: plt.Axes, box: np.ndarray, colour: str, dashed: bool = False) -> None:
    """2D image box."""
    ax.add_patch(Rectangle(box[:2], box[2] - box[0], box[3] - box[1], fill=False, edgecolor=colour,
                           linewidth=1.6, linestyle="--" if dashed else "-"))


def footprint_of_truth(box: np.ndarray) -> np.ndarray:
    """(4, 2) ground corners of a velodyne box [x, y, z, l, w, h, yaw]."""
    c, s = np.cos(box[6]), np.sin(box[6])
    corners = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * box[3:5] / 2
    return corners @ np.array([[c, s], [-s, c]]) + box[:2]


def draw_bev(ax: plt.Axes, points: np.ndarray, detections: list[Label], calib: Calibration, truth: np.ndarray,
             hit: np.ndarray) -> None:
    """Bird's-eye view, velodyne frame in metres, forward to the right."""
    ax.scatter(points[:, 0], points[:, 1], s=0.25, color="#8a8a8a", linewidths=0, rasterized=True)
    for box, ok in zip(truth, hit):
        if not ok:
            ax.add_patch(Polygon(footprint_of_truth(box), fill=False, edgecolor=MISSED, linewidth=1.6, linestyle="--"))
    for d in detections:
        corners = calib.rect_to_velo(box_corners_rect(d.dims_hwl, d.location, d.rotation_y)[:4])[:, :2]
        ax.add_patch(Polygon(corners, fill=False, edgecolor=COLOURS[FUSION], linewidth=1.6))
    ax.set(xlim=(0, BEV_FORWARD_M), ylim=(-BEV_SIDE_M, BEV_SIDE_M), aspect="equal", xlabel="forward (m)", ylabel="left (m)")
    ax.grid(False)


def scenes(cfg: dict[str, Any]) -> plt.Figure:
    """One row per scene: camera image and bird's-eye view."""
    ids, ev = read_ids(ROOT / "splits" / f"{SPLIT}.txt"), cfg["evaluation"]
    threshold, train = ev["deployed_score_threshold"], project_path(cfg, "kitti_root") / "training"
    truth, results = load_ground_truth(project_path(cfg, "kitti_root"), ids), project_path(cfg, "results")
    angle, severity = max(cfg["fusion"]["extrinsic_rotation_deg"]), max(cfg["corruptions"]["severities"])
    names = {"success": "clean", "fog": f"fog_s{severity}", "miscalibration": f"miscalibration_{angle}deg"}
    alpha = json.loads((results / FUSION / "alpha.json").read_text())["alpha"]

    fused: dict[str, list[Annotation]] = {}
    for scene, condition in names.items():
        with tempfile.TemporaryDirectory() as folder:
            fuse_split(cfg, SPLIT, conditions(cfg)[condition], alpha, Path(folder))
            fused[scene] = load_predictions(Path(folder), ids)

    def match(scene: str, i: int) -> Matches:
        return match_all([truth[i]], [fused[scene][i]], "fusion", "Car", ev["iou_3d_car"], ev)

    def matched_cars(condition: str) -> np.ndarray:
        with (results / FUSION / "monitor" / f"{condition}.csv").open() as f:
            return np.array([int(r["matched_cars"]) for r in csv.DictReader(f)])

    per_frame = {s: [match(s, i) for i in range(len(ids))] for s in names}
    drop = matched_cars("clean") - matched_cars(names["miscalibration"])
    chosen = pick_frames(per_frame["success"], per_frame["fog"], drop, threshold)
    titles = {"success": "Success: clean data", "fog": f"Failure: fog, severity {severity}",
              "miscalibration": f"Failure: calibration error of {angle:g}°"}
    fig, axes = plt.subplots(3, 2, figsize=(11, 7.6), width_ratios=[2.35, 1])
    record = {}
    for (left, right), (scene, i) in zip(axes, chosen.items()):
        frame, calib = ids[i], Calibration.from_file(train / "calib" / f"{ids[i]}.txt")
        if scene == "fog":
            image, points = (corrupt_frame(cfg, sensor, "fog", severity, frame) for sensor in ("camera", "lidar"))
        else:
            image, points = cv2.imread(str(train / "image_2" / f"{frame}.png")), load_points(train / "velodyne" / f"{frame}.bin")
        m, g = per_frame[scene][i], truth[i]
        hit, cars = found(m, threshold), g["name"] == "Car"
        detections = labels_of(fused[scene][i], threshold)
        left.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        if scene == "miscalibration":
            assumed = rotate_extrinsics(calib, angle)
            for d in detections:
                if (box := project_box(d, calib, assumed, image.shape[:2])) is not None:
                    outline(left, box, COLOURS["pointpillars"])
            (camera,) = load_predictions_one(prediction_dir(cfg, SPLIT, run_camera.model_name(cfg), "clean"), frame)
            for d in labels_of(camera, threshold):
                outline(left, d.box2d, COLOURS["yolov8s"])
            before, after = (int(matched_cars(c)[i]) for c in ("clean", names[scene]))
            detail = f"LiDAR–camera matches {before} → {after}"
            record[scene] = {"frame": frame, "condition": names[scene], "matches_clean": before, "matches": after}
        else:
            for box, ok in zip(g["bbox"][cars], hit):
                if not ok:
                    outline(left, box, MISSED, dashed=True)
            for d in detections:
                outline(left, d.box2d, COLOURS[FUSION])
            use = considered(m) if scene == "success" else np.ones_like(hit)
            now, all_cars = int((hit & use).sum()), int(use.sum())
            record[scene] = {"frame": frame, "condition": names[scene], "cars": all_cars, "found": now}
            detail = f"{now} of {all_cars} cars {f'within {MAX_DISTANCE_M:g} m ' if scene == 'success' else ''}matched"
            if scene == "fog":
                clean = per_frame["success"][i]
                record[scene]["found_clean"] = int(found(clean, threshold).sum())
                detail += f" (clean: {record[scene]['found_clean']})"
        left.set_title(f"{titles[scene]} · frame {frame} · {detail}")
        left.axis("off")
        real = g["name"] != "DontCare"
        draw_bev(right, points, detections, calib, g["gt_boxes_lidar"][g["name"][real] == "Car"], hit)
    handles = [Line2D([], [], color=COLOURS[FUSION], label="fused detection"),
               Line2D([], [], color=MISSED, linestyle="--", label=f"labelled car without match (3D IoU ≥ {ev['iou_3d_car']})"),
               Line2D([], [], color=COLOURS["pointpillars"], label="LiDAR box, wrong calibration"),
               Line2D([], [], color=COLOURS["yolov8s"], label=f"{NAMES['yolov8s']} box")]
    fig.legend(handles=handles, loc="outside lower center", ncols=4)
    out = results / "qualitative" / "frames.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"rule": __doc__, "threshold": threshold, "scenes": record, "git": git_state()}, indent=2) + "\n")
    return fig


def load_predictions_one(folder: Path, frame: str) -> list[Annotation]:
    """Predictions of a single frame from a folder that holds many."""
    with tempfile.TemporaryDirectory() as scratch:
        (Path(scratch) / f"{frame}.txt").write_text((folder / f"{frame}.txt").read_text())
        return load_predictions(Path(scratch), [frame])
