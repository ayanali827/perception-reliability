"""Evaluation core: accuracy, recall breakdown and reliability metrics for one condition.

Accuracy (AP) comes from the official KITTI evaluation shipped with OpenPCDet. The other
metrics use one shared matching rule, :func:`match_frame`, for the headline class (Car).

Input : KITTI-format prediction files, one ``<frame>.txt`` per frame of the chosen split.
Output: ``results/<model>/<condition>.json`` (``results/tune/...`` for the tuning slice).
"""
from __future__ import annotations

import hashlib
import json
import pickle
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from common import ROOT, load_config, make_parser, project_path, read_ids, setup_logging
from kitti_utils import read_labels

Annotation = dict[str, Any]
DIFFICULTIES: tuple[str, ...] = ("easy", "moderate", "hard")
KITTI_CLASS_IDS: dict[str, int] = {"Car": 0, "Pedestrian": 1, "Cyclist": 2}
METRIC_2D, METRIC_BEV, METRIC_3D = 0, 1, 2     # metric codes of the official evaluation
NEIGHBOUR_CLASS: dict[str, str] = {"Car": "Van", "Pedestrian": "Person_sitting"}
SENSORS: tuple[str, ...] = ("lidar", "camera", "fusion")
TP, FP, IGNORED = 1, 0, -1


# ---------------------------------------------------------------- loading

def load_ground_truth(kitti_root: Path, ids: list[str]) -> list[Annotation]:
    """Ground-truth annotations from OpenPCDet's val info file, in the order of ``ids``."""
    with open(kitti_root / "kitti_infos_val.pkl", "rb") as f:
        infos = {i["point_cloud"]["lidar_idx"]: i["annos"] for i in pickle.load(f)}
    return [infos[i] for i in ids]


def load_predictions(folder: Path, ids: list[str]) -> list[Annotation]:
    """Read KITTI-format prediction files into the structure the official evaluation expects.

    Boxes stay in the rect frame: ``location`` is the bottom centre (m), ``dimensions`` is
    length, height, width (m).
    """
    found = {p.stem for p in folder.glob("*.txt")}
    if found != set(ids):
        raise ValueError(f"{folder}: {len(set(ids) - found)} frames missing, {len(found - set(ids))} unexpected")
    annos = []
    for frame in ids:
        labels = read_labels(folder / f"{frame}.txt")
        if any(x.score is None for x in labels):
            raise ValueError(f"{folder / frame}.txt: prediction without score")
        n = len(labels)
        hwl = np.array([x.dims_hwl for x in labels]).reshape(n, 3)
        location = np.array([x.location for x in labels]).reshape(n, 3)
        annos.append({
            "name": np.array([x.cls for x in labels], dtype=object),
            "truncated": np.array([x.truncation for x in labels]),
            "occluded": np.array([x.occlusion for x in labels]),
            "alpha": np.array([x.alpha for x in labels]),
            "bbox": np.array([x.box2d for x in labels]).reshape(n, 4),
            "dimensions": hwl[:, [2, 0, 1]],           # l, h, w, as in the official evaluation
            "location": location, "rotation_y": np.array([x.rotation_y for x in labels]),
            "score": np.array([x.score for x in labels], dtype=np.float64),
        })
    return annos


# ---------------------------------------------------------------- accuracy

def official_ap(gt: list[Annotation], dt: list[Annotation], cls: str, metric: int,
                min_iou: float) -> dict[str, dict[str, float]]:
    """Official KITTI AP in percent, for Easy/Moderate/Hard, with 40 and 11 recall points.

    AP_R40 = 1/40 * sum over r in {1/40, ..., 1} of  max_{r' >= r} precision(r')
    AP_R11 = the same with r in {0, 0.1, ..., 1}; kept only to compare with published values.
    """
    from pcdet.datasets.kitti.kitti_object_eval_python.eval import eval_class, get_mAP, get_mAP_R40

    thresholds = np.full((1, 3, 1), min_iou)        # [overlap set, metric, class]
    precision = eval_class(gt, dt, [KITTI_CLASS_IDS[cls]], [0, 1, 2], metric, thresholds)["precision"]
    return {name: dict(zip(DIFFICULTIES, (float(v) for v in fn(precision)[0, :, 0])))
            for name, fn in (("r40", get_mAP_R40), ("r11", get_mAP))}


# ---------------------------------------------------------------- matching

def pairwise_iou_2d(a: np.ndarray, b: np.ndarray, over_a: bool = False) -> np.ndarray:
    """(N, M) IoU of image boxes; with ``over_a`` the intersection is divided by area(a)."""
    wh = np.clip(np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2]), 0, None)
    inter = wh.prod(axis=2)
    area_a = (a[:, 2:] - a[:, :2]).prod(axis=1)[:, None]
    area_b = (b[:, 2:] - b[:, :2]).prod(axis=1)[None]
    denominator = np.broadcast_to(area_a, inter.shape) if over_a else area_a + area_b - inter
    return np.divide(inter, denominator, out=np.zeros_like(inter), where=denominator > 0)


def pairwise_iou_3d(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(N, M) 3D IoU of rect-frame boxes [x, y, z, l, h, w, rotation_y] (metres, radians).

    Uses the overlap code of the official KITTI evaluation, so AP and the matching below
    agree. Checked against exact polygon clipping: error < 3e-4 for distinct boxes. Known
    flaw: edges that coincide to within ~0.1 mm (identical boxes, or a box slid exactly
    along its own edge) can give a wrong value. That matters only when labels are used as
    predictions; detector output never lines up that exactly.
    """
    from pcdet.datasets.kitti.kitti_object_eval_python.eval import d3_box_overlap

    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    return d3_box_overlap(a.astype(np.float64), b.astype(np.float64)).astype(np.float64)


def rect_boxes(anno: Annotation, keep: np.ndarray) -> np.ndarray:
    """Selected boxes as [x, y, z, l, h, w, rotation_y]; (x, y, z) is the bottom centre."""
    return np.column_stack([anno["location"][keep], anno["dimensions"][keep], anno["rotation_y"][keep]])


def match_frame(scores: np.ndarray, iou: np.ndarray, ignore: np.ndarray, min_iou: float
                ) -> tuple[np.ndarray, np.ndarray]:
    """Greedy one-to-one matching of one frame.

    Detections are visited in descending score. Each takes the free ground-truth object with
    the highest IoU >= ``min_iou`` (TP). Otherwise it is IGNORED if ``ignore`` is set, else
    FP; a second detection of the same object is therefore an FP. Because of the order, a
    score cut-off can be applied afterwards without matching again.

    Returns the outcome per detection, and per object the score of its match (NaN if missed).
    """
    outcome = np.full(len(scores), FP)
    matched_score = np.full(iou.shape[1], np.nan)
    for d in np.argsort(-scores, kind="stable"):
        free = np.where(np.isnan(matched_score), iou[d], -1.0)
        if free.size and free.max() >= min_iou:
            matched_score[int(free.argmax())] = scores[d]
            outcome[d] = TP
        elif ignore[d]:
            outcome[d] = IGNORED
    return outcome, matched_score


@dataclass(frozen=True)
class Matches:
    """Matching outcome pooled over all frames: detections first, then GT objects."""

    scores: np.ndarray          # detection confidence, ignored detections removed
    correct: np.ndarray         # bool, True for TP
    gt_score: np.ndarray        # score of the matching detection, NaN if never matched
    gt_occlusion: np.ndarray    # KITTI occlusion level 0..3
    gt_distance: np.ndarray     # horizontal distance from the LiDAR (m)
    gt_in_zone: np.ndarray      # bool, centre inside the safety zone


def match_all(gt: list[Annotation], dt: list[Annotation], sensor: str, cls: str, min_iou: float,
              cfg: dict[str, Any]) -> Matches:
    """Match every frame, by 2D IoU for the camera and by 3D IoU for LiDAR and fusion.

    All labelled objects of ``cls`` count, including small, truncated and heavily occluded
    ones that the official AP skips. Detections on the neighbour class (Van for Car), or
    lying mostly inside an unlabelled DontCare region, are ignored instead of counted as FP.
    """
    zone, dontcare_share = cfg["safety_zone"], cfg["iou_dontcare"]
    parts: list[tuple[np.ndarray, ...]] = []
    for g, d in zip(gt, dt):
        keep = d["name"] == cls
        scores, boxes2d = d["score"][keep], d["bbox"][keep]
        real = g["name"] != "DontCare"              # gt_boxes_lidar has no DontCare rows
        names, boxes = g["name"][real], g["gt_boxes_lidar"]
        if sensor == "camera":
            iou = pairwise_iou_2d(boxes2d, g["bbox"][real])
        else:
            iou = pairwise_iou_3d(rect_boxes(d, keep), rect_boxes(g, real))
        target = names == cls
        near_neighbour = (iou[:, names == NEIGHBOUR_CLASS.get(cls)] >= min_iou).any(axis=1)
        in_dontcare = (pairwise_iou_2d(boxes2d, g["bbox"][~real], over_a=True) >= dontcare_share).any(axis=1)
        outcome, gt_score = match_frame(scores, iou[:, target], near_neighbour | in_dontcare, min_iou)
        x, y = boxes[target, 0], boxes[target, 1]   # velodyne: x forward, y left (m)
        counted = outcome != IGNORED
        parts.append((scores[counted], outcome[counted] == TP, gt_score, g["occluded"][real][target],
                      np.hypot(x, y), (x > 0) & (x <= zone["max_forward_m"]) & (np.abs(y) <= zone["max_lateral_m"])))
    return Matches(*(np.concatenate(column) for column in zip(*parts)))


# ---------------------------------------------------------------- metrics on matches

def rate(hits: np.ndarray) -> dict[str, float | int | None]:
    """Share of True values with its counts; None when there is nothing to count."""
    n = int(hits.size)
    return {"value": float(hits.mean()) if n else None, "count": int(hits.sum()), "total": n}


def recall_breakdown(m: Matches, threshold: float, occlusion_levels: list[int],
                     distance_bins: list[float]) -> dict[str, Any]:
    """Recall = matched objects with score >= threshold / all objects, per stratum.

    Distance bins are half-open [low, high) in metres.
    """
    found = np.nan_to_num(m.gt_score, nan=-np.inf) >= threshold
    return {
        "all": rate(found),
        "by_occlusion": {str(o): rate(found[m.gt_occlusion == o]) for o in occlusion_levels},
        "by_distance_m": {f"{lo}-{hi}": rate(found[(m.gt_distance >= lo) & (m.gt_distance < hi)])
                          for lo, hi in zip(distance_bins[:-1], distance_bins[1:])},
    }


def detection_ece(scores: np.ndarray, correct: np.ndarray, n_bins: int) -> dict[str, Any]:
    """Detection expected calibration error over equal-width confidence bins.

    D-ECE = sum_m |B_m| / N * |precision(B_m) - mean_confidence(B_m)|
    B_m holds the detections with confidence in [(m-1)/M, m/M); 1.0 falls in the last bin.
    """
    index = np.minimum((scores * n_bins).astype(int), n_bins - 1)
    bins, total = [], 0.0
    for b in range(n_bins):
        inside = index == b
        n = int(inside.sum())
        precision = float(correct[inside].mean()) if n else None
        confidence = float(scores[inside].mean()) if n else None
        bins.append({"low": b / n_bins, "high": (b + 1) / n_bins, "count": n,
                     "precision": precision, "mean_confidence": confidence})
        if n:
            total += n / len(scores) * abs(precision - confidence)
    return {"value": total if len(scores) else None, "num_detections": len(scores), "bins": bins}


def failure_auroc(scores: np.ndarray, correct: np.ndarray) -> float | None:
    """AUROC = P(score of a random TP > score of a random FP) + 0.5 P(tie).

    0.5 means confidence says nothing about correctness. None if TPs or FPs are missing.
    """
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(correct, scores)) if correct.any() and not correct.all() else None


def silent_miss_rate(m: Matches, threshold: float) -> dict[str, float | int | None]:
    """Share of safety-zone objects without a matching detection at the deployed threshold."""
    missed = ~(np.nan_to_num(m.gt_score, nan=-np.inf) >= threshold)
    return rate(missed[m.gt_in_zone])


def evaluate_annotations(gt: list[Annotation], dt: list[Annotation], sensor: str,
                         cfg: dict[str, Any]) -> dict[str, Any]:
    """Compute every metric for one condition; ``cfg`` is the full configuration."""
    ev = cfg["evaluation"]
    threshold = ev["deployed_score_threshold"]
    metrics: dict[str, Any] = {"ap_2d_iou50": {
        cls: official_ap(gt, dt, cls, METRIC_2D, ev["iou_2d"]) for cls in ("Car", "Pedestrian")}}
    if sensor != "camera":
        for key, code in (("ap_3d", METRIC_3D), ("ap_bev", METRIC_BEV)):
            metrics[key] = {"Car": official_ap(gt, dt, "Car", code, ev["iou_3d_car"])}
    min_iou = ev["iou_2d"] if sensor == "camera" else ev["iou_3d_car"]
    m = match_all(gt, dt, sensor, "Car", min_iou, ev)
    metrics["car"] = {
        "match_iou": min_iou,
        "match_type": "2d" if sensor == "camera" else "3d",
        "recall": recall_breakdown(m, threshold, ev["occlusion_levels"], ev["distance_bins_m"]),
        "d_ece": detection_ece(m.scores, m.correct, ev["calibration_bins"]),
        "failure_auroc": failure_auroc(m.scores, m.correct),
        "silent_miss_rate": silent_miss_rate(m, threshold),
        "false_positives_per_frame": float((~m.correct & (m.scores >= threshold)).sum() / len(gt)),
    }
    if sensor != "camera":
        loose = match_all(gt, dt, sensor, "Car", ev["iou_3d_loose"], ev)
        metrics["car"]["silent_miss_rate_loose"] = {"match_iou": ev["iou_3d_loose"],
                                                    **silent_miss_rate(loose, threshold)}
    return metrics


# ---------------------------------------------------------------- output

def git_state() -> dict[str, Any]:
    """Current commit, and whether code or config differ from it."""
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD"),
            "uncommitted_changes": bool(git("status", "--porcelain", "--", "src", "configs", "splits"))}


def result_path(cfg: dict[str, Any], model: str, condition: str, split: str) -> Path:
    """Tuning-slice results live in their own folder, so they cannot be mistaken for results."""
    base = project_path(cfg, "results")
    return (base if split == "val_subset" else base / "tune") / model / f"{condition}.json"


def evaluate_folder(cfg: dict[str, Any], config_path: Path, predictions: Path, model: str,
                    condition: str, sensor: str, split: str = "val_subset") -> Path:
    """Evaluate a folder of prediction files and write the result JSON."""
    ids_file = ROOT / "splits" / f"{split}.txt"
    ids, kitti_root = read_ids(ids_file), project_path(cfg, "kitti_root")
    metrics = evaluate_annotations(load_ground_truth(kitti_root, ids),
                                   load_predictions(predictions, ids), sensor, cfg)
    result = {
        "model": model, "condition": condition, "sensor": sensor, "split": split,
        "num_frames": len(ids),
        "split_sha256": hashlib.sha256(ids_file.read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256(Path(config_path).read_bytes()).hexdigest(),
        "git": git_state(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "deployed_score_threshold": cfg["evaluation"]["deployed_score_threshold"],
        "metrics": metrics,
    }
    out = result_path(cfg, model, condition, split)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return out


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--predictions", type=Path, required=True, help="folder of KITTI-format .txt files")
    parser.add_argument("--model", required=True, help="model name, e.g. pointpillars")
    parser.add_argument("--condition", required=True, help="condition name, e.g. clean or fog_s3")
    parser.add_argument("--sensor", choices=SENSORS, required=True)
    parser.add_argument("--split", choices=("val_subset", "tune_slice"), default="val_subset")
    args = parser.parse_args()
    cfg = load_config(args.config)
    logger = setup_logging(cfg, "evaluate")
    out = result_path(cfg, args.model, args.condition, args.split)
    if out.exists() and not args.force:
        logger.info("%s exists; skipping (use --force)", out)
        return
    logger.info("wrote %s", evaluate_folder(cfg, args.config, args.predictions, args.model,
                                            args.condition, args.sensor, args.split))


if __name__ == "__main__":
    main()
