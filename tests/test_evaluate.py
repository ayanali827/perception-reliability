"""Metric tests on small synthetic cases whose answers are worked out by hand."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

import evaluate as ev
from common import DEFAULT_CONFIG, ROOT, load_config, project_path, read_ids

CFG = load_config()
KITTI = project_path(CFG, "kitti_root")
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="3D IoU needs CUDA")
needs_kitti = pytest.mark.skipif(not (KITTI / "kitti_infos_val.pkl").exists(), reason="KITTI not prepared")


def anno(boxes: list[tuple[float, float]], scores: list[float] | None = None, occluded: int = 0,
         names: list[str] | None = None) -> dict:
    """Cars at (forward, left) metres with distinct 100 x 50 px image boxes, one per row.

    With ``scores`` they become detections, placed 5 cm further ahead: the official overlap
    code is unreliable for bit-identical boxes, which real detections never are.
    """
    n = len(boxes)
    xy = np.array(boxes, dtype=float).reshape(n, 2)
    bbox = np.array([[0, 60 * i, 100, 60 * i + 50] for i in range(n)], dtype=float).reshape(n, 4)
    lidar = np.column_stack([xy, np.full(n, -1.0), np.tile([4.0, 1.6, 1.5, 0.0], (n, 1))]).reshape(n, 7)
    out = {"name": np.array(names or ["Car"] * n, dtype=object), "truncated": np.zeros(n),
           "occluded": np.full(n, occluded), "alpha": np.zeros(n), "bbox": bbox,
           "dimensions": np.tile([4.0, 1.5, 1.6], (n, 1)).reshape(n, 3),
           "location": np.column_stack([-xy[:, 1], np.full(n, 1.7), xy[:, 0]]).reshape(n, 3),
           "rotation_y": np.full(n, -np.pi / 2), "score": np.zeros(n)}
    if scores is None:
        out["gt_boxes_lidar"] = lidar
    else:
        out["score"] = np.array(scores, dtype=float)
        out["location"][:, 2] += 0.05
    return out


def test_match_frame() -> None:
    """Best score wins the object; its duplicate is FP; the flagged one is ignored."""
    iou = np.array([[0.8, 0.0], [0.9, 0.0], [0.0, 0.4], [0.0, 0.0]])
    outcome, gt_score = ev.match_frame(np.array([0.9, 0.5, 0.7, 0.6]), iou,
                                       np.array([False, False, False, True]), min_iou=0.7)
    assert outcome.tolist() == [ev.TP, ev.FP, ev.FP, ev.IGNORED]
    assert gt_score[0] == 0.9 and np.isnan(gt_score[1])


def test_d_ece() -> None:
    """Bins: 0.8-0.9 has conf 0.85, prec 0.5 (2 of 4); 0.2-0.3 has conf 0.25, prec 0.5.

    D-ECE = 4/6 * 0.35 + 2/6 * 0.25 = 0.31667. Perfect calibration gives 0.
    """
    scores = np.array([0.85] * 4 + [0.25] * 2)
    result = ev.detection_ece(scores, np.array([1, 1, 0, 0, 1, 0], bool), 10)
    assert result["value"] == pytest.approx(4 / 6 * 0.35 + 2 / 6 * 0.25)
    assert [b["count"] for b in result["bins"]] == [0, 0, 2, 0, 0, 0, 0, 0, 4, 0]
    assert ev.detection_ece(np.ones(3), np.ones(3, bool), 10)["value"] == 0.0
    assert ev.detection_ece(np.array([]), np.array([], bool), 10)["value"] is None


def test_failure_auroc() -> None:
    """TP scores {0.9, 0.4} against FP {0.6, 0.1}: 3 of 4 pairs are ordered correctly."""
    assert ev.failure_auroc(np.array([0.9, 0.4, 0.6, 0.1]), np.array([1, 1, 0, 0], bool)) == 0.75
    assert ev.failure_auroc(np.array([0.5, 0.5]), np.array([1, 0], bool)) == 0.5
    assert ev.failure_auroc(np.array([0.9]), np.array([True])) is None


def test_recall_and_silent_miss() -> None:
    m = ev.Matches(scores=np.array([]), correct=np.array([], bool),
                   gt_score=np.array([0.9, 0.2, np.nan, 0.3]), gt_occlusion=np.array([0, 0, 1, 3]),
                   gt_distance=np.array([5.0, 20.0, 39.9, 50.0]), gt_in_zone=np.array([1, 1, 0, 0], bool))
    r = ev.recall_breakdown(m, 0.3, [0, 1, 2], [0, 20, 40, 1000])
    assert r["all"] == {"value": 0.5, "count": 2, "total": 4}
    assert [r["by_occlusion"][k]["value"] for k in "012"] == [0.5, 0.0, None]
    assert [b["value"] for b in r["by_distance_m"].values()] == [1.0, 0.0, 1.0]
    assert ev.silent_miss_rate(m, 0.3) == {"value": 0.5, "count": 1, "total": 2}


def test_pairwise_iou_2d() -> None:
    a, b = np.array([[0.0, 0, 2, 2]]), np.array([[1.0, 0, 3, 2], [0, 0, 4, 4]])
    assert ev.pairwise_iou_2d(a, b) == pytest.approx(np.array([[1 / 3, 0.25]]))
    assert ev.pairwise_iou_2d(a, b, over_a=True) == pytest.approx(np.array([[0.5, 1.0]]))
    assert ev.pairwise_iou_2d(a, np.zeros((0, 4))).shape == (1, 0)


@needs_gpu
@pytest.mark.parametrize("sensor", ["lidar", "camera"])
def test_match_all_zone_van_and_dontcare(sensor: str) -> None:
    """Zone: x in (0, 30], |y| <= 2. Detections on a Van or in DontCare are not FPs."""
    gt = anno([(10, 0), (10, 5), (29, 1), (31, 0), (20, -8)], names=["Car"] * 4 + ["Van"])
    gt["name"] = np.append(gt["name"], "DontCare")
    gt["occluded"] = np.append(gt["occluded"], -1)
    gt["bbox"] = np.vstack([gt["bbox"], [500, 0, 900, 300]])
    gt["location"] = np.vstack([gt["location"], [-1000] * 3])
    gt["dimensions"] = np.vstack([gt["dimensions"], [-1] * 3])
    gt["rotation_y"] = np.append(gt["rotation_y"], -10)
    dt = anno([(10, 0), (10, 5), (60, 0), (60, 9), (20, -8), (70, 0)], [0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    dt["bbox"][2], dt["bbox"][3], dt["bbox"][5] = [600, 10, 700, 60], [200, 0, 300, 50], [470, 0, 520, 50]
    m = ev.match_all([gt], [dt], sensor, "Car", 0.5, CFG["evaluation"])
    assert m.gt_in_zone.tolist() == [True, False, True, False]
    assert m.scores.tolist() == [0.9, 0.8, 0.6, 0.4]    # Van (0.5) and DontCare (0.7) removed
    # Only 20 of the 50 px width of the 0.4 box lies in DontCare (share 0.4 < 0.5): still an FP.
    assert m.correct.tolist() == [True, True, False, False]


@needs_gpu
def test_pairwise_iou_3d() -> None:
    """Concentric 2 x 2 squares at 45 degrees meet in an octagon of area 8(sqrt 2 - 1).

    IoU = A / (8 - A) = 1/sqrt 2 at equal height; raising one 1 m box by 0.5 m halves the
    intersection: (A/2) / (8 - A/2). A 2 m shift of a 4 m long box gives 1/3
    (with 0.001 rad extra yaw, so that the long edges do not coincide exactly).
    """
    square = np.array([[0.0, 0, 10, 2, 1, 2, 0]])
    turned = np.array([[0.0, 0, 10, 2, 1, 2, np.pi / 4], [0, -0.5, 10, 2, 1, 2, np.pi / 4]])
    a = 8 * (np.sqrt(2) - 1)
    assert ev.pairwise_iou_3d(square, turned) == pytest.approx(np.array([[a / (8 - a), a / 2 / (8 - a / 2)]]), abs=1e-3)
    car = np.array([[0.0, 0, 10, 4, 1.5, 2, 0.3]])
    shifted = car + np.array([2 * np.cos(0.3), 0, -2 * np.sin(0.3), 0, 0, 0, 0.001])
    assert ev.pairwise_iou_3d(car, shifted) == pytest.approx(np.array([[1 / 3]]), abs=2e-3)


@needs_gpu
def test_official_ap_known_cases() -> None:
    """All 80 cars found gives AP 100; only the first half found, with no FPs, gives about 50."""
    gt = [anno([(10, 0)]) for _ in range(80)]
    scores = np.linspace(0.99, 0.2, 80)
    full = [anno([(10, 0)], [s]) for s in scores]
    half = full[:40] + [anno([], []) for _ in range(40)]
    for metric in (ev.METRIC_2D, ev.METRIC_BEV, ev.METRIC_3D):
        assert ev.official_ap(gt, full, "Car", metric, 0.7)["r40"]["moderate"] == pytest.approx(100)
        assert ev.official_ap(gt, half, "Car", metric, 0.7)["r40"]["moderate"] == pytest.approx(50, abs=2.5)


@needs_gpu
def test_3d_ap_rejects_shifted_boxes() -> None:
    """A 1.05 m shift of a 4 m car gives IoU 2.95/5.05 = 0.58: wrong at 0.7, right at 0.5."""
    gt = [anno([(10, 0)]) for _ in range(80)]
    dt = [anno([(11, 0)], [s]) for s in np.linspace(0.99, 0.2, 80)]
    assert ev.official_ap(gt, dt, "Car", ev.METRIC_3D, 0.7)["r40"]["moderate"] == 0
    assert ev.official_ap(gt, dt, "Car", ev.METRIC_3D, 0.5)["r40"]["moderate"] == pytest.approx(100)


@needs_gpu
@needs_kitti
def test_ground_truth_as_predictions(tmp_path: Path) -> None:
    """End to end on real tuning frames: labels moved by 2 cm must score perfectly."""
    ids = read_ids(ROOT / "splits" / "tune_slice.txt")
    rng = np.random.default_rng(CFG["seed"])
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    for frame in ids:
        lines = [x for x in (KITTI / "training/label_2" / f"{frame}.txt").read_text().splitlines()
                 if not x.startswith("DontCare")]
        out_lines = []
        for fields in (x.split() for x in lines):
            fields[13] = f"{float(fields[13]) + 0.02:.4f}"      # z, forward in the rect frame (m)
            out_lines.append(" ".join(fields) + f" {rng.uniform(0.5, 1):.4f}\n")
        (predictions / f"{frame}.txt").write_text("".join(out_lines))
    cfg = {**CFG, "paths": {**CFG["paths"], "results": str(tmp_path)}}
    out = ev.evaluate_folder(cfg, DEFAULT_CONFIG, predictions, "oracle", "clean", "lidar", "tune_slice")
    assert out == tmp_path / "tune" / "oracle" / "clean.json"
    metrics = json.loads(out.read_text())["metrics"]
    for key in ("ap_3d", "ap_bev", "ap_2d_iou50"):
        assert metrics[key]["Car"]["r40"]["moderate"] == pytest.approx(100)
    car = metrics["car"]
    assert (car["recall"]["all"]["value"], car["silent_miss_rate"]["value"], car["false_positives_per_frame"]) == (1, 0, 0)
    assert car["silent_miss_rate"]["total"] > 0
    (predictions / f"{ids[0]}.txt").unlink()
    with pytest.raises(ValueError, match="1 frames missing"):
        ev.load_predictions(predictions, ids)
