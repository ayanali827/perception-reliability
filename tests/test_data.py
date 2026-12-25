"""Tests for the splits, the projection chain, labels and 3D boxes."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from common import ROOT, load_config, project_path, read_ids
from kitti_utils import (Calibration, box_corners_rect, box_to_image, iou_2d, load_points, read_labels)
from make_splits import sample_splits

CFG = load_config()
KITTI = project_path(CFG, "kitti_root")
needs_kitti = pytest.mark.skipif(not (KITTI / "training" / "calib").exists(), reason="KITTI not linked")

# Axis change only: rect x = -velo y, rect y = -velo z, rect z = velo x. f = 100 px, centre (50, 40).
TOY = Calibration(p2=np.array([[100.0, 0, 50, 0], [0, 100, 40, 0], [0, 0, 1, 0]]), r0=np.eye(3),
                  tr=np.array([[0.0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0]]))


def test_projection_known_point() -> None:
    """10 m ahead, 1 m left, 2 m up: u = 50 - 100/10 = 40, v = 40 - 200/10 = 20."""
    uv, depth = TOY.velo_to_image(np.array([[10.0, 1.0, 2.0], [-5.0, 0.0, 0.0]]))
    assert uv[0] == pytest.approx([40, 20]) and depth[0] == pytest.approx(10)
    assert np.isnan(uv[1]).all()  # behind the camera


def test_box_corners_known_values() -> None:
    """At yaw 0 length lies along x; at yaw 90 degrees the front (+x) points to -z."""
    dims, loc = np.array([1.5, 2.0, 4.0]), np.array([1.0, 1.0, 10.0])
    c = box_corners_rect(dims, loc, 0.0)
    assert c.min(axis=0) == pytest.approx([-1, -0.5, 9]) and c.max(axis=0) == pytest.approx([3, 1, 11])
    front = box_corners_rect(dims, loc, np.pi / 2)[[0, 1, 4, 5]]
    assert front[:, 2] == pytest.approx([8, 8, 8, 8])


def test_iou_2d_known_values() -> None:
    a = np.array([0.0, 0, 2, 2])
    assert iou_2d(a, a) == 1.0
    assert iou_2d(a, np.array([1.0, 0, 3, 2])) == pytest.approx(1 / 3)
    assert iou_2d(a, np.array([5.0, 5, 6, 6])) == 0.0


def test_read_labels(tmp_path: Path) -> None:
    path = tmp_path / "x.txt"
    path.write_text("Car 0.10 2 -1.5 1 2 3 4 1.5 1.6 3.9 5 6 7 0.3 0.9\n")
    (label,) = read_labels(path)
    assert (label.cls, label.truncation, label.occlusion, label.rotation_y, label.score) == ("Car", 0.1, 2, 0.3, 0.9)
    assert label.dims_hwl.tolist() == [1.5, 1.6, 3.9] and label.location.tolist() == [5, 6, 7]


def test_sample_splits_synthetic() -> None:
    ids = [f"{i:06d}" for i in range(50)]
    a, b = sample_splits(ids, 20, 10, seed=1)
    assert (len(a), len(b), len(set(a) & set(b))) == (20, 10, 0)
    assert sample_splits(ids[::-1], 20, 10, seed=1) == (a, b)
    with pytest.raises(ValueError):
        sample_splits(ids, 45, 10, seed=1)


@needs_kitti
def test_written_splits() -> None:
    """Official sizes; subsets come from val only, do not overlap and match the config."""
    train, val = (read_ids(KITTI / "ImageSets" / f"{n}.txt") for n in ("train", "val"))
    evaluation, tuning = (read_ids(ROOT / "splits" / f"{n}.txt") for n in ("val_subset", "tune_slice"))
    assert (len(train), len(val), len(set(train) & set(val))) == (3712, 3769, 0)
    assert set(evaluation) | set(tuning) <= set(val) and not set(evaluation) & set(tuning)
    sizes = CFG["splits"]
    assert (evaluation, tuning) == sample_splits(val, sizes["val_subset_size"], sizes["tune_slice_size"], CFG["seed"])


@needs_kitti
def test_matches_openpcdet_calibration() -> None:
    """Our projection agrees with OpenPCDet's on real points, and the inverse recovers them.

    KITTI defines the pixel as (uw, vw) / w with w = z + P2[2, 3] (about z + 0.003 m).
    OpenPCDet divides by z instead, so its pixels must equal ours times w / z.
    """
    from pcdet.utils.calibration_kitti import Calibration as PcdetCalibration

    frame = read_ids(ROOT / "splits" / "tune_slice.txt")[0]
    path = KITTI / "training" / "calib" / f"{frame}.txt"
    xyz = load_points(KITTI / "training" / "velodyne" / f"{frame}.bin")[:, :3].astype(np.float64)
    xyz = xyz[xyz[:, 0] > 5]
    ours, reference = Calibration.from_file(path), PcdetCalibration(path)
    uv, z = ours.velo_to_image(xyz)
    ratio = ((z + ours.p2[2, 3]) / z)[:, None]
    assert uv * ratio == pytest.approx(reference.lidar_to_img(xyz)[0], abs=1e-3)
    assert ours.rect_to_velo(ours.velo_to_rect(xyz)) == pytest.approx(xyz, abs=1e-6)


@needs_kitti
def test_projected_gt_boxes_match_2d_labels() -> None:
    """Projected 3D GT boxes of fully visible cars overlap their labelled 2D boxes."""
    ious = []
    for frame in read_ids(ROOT / "splits" / "tune_slice.txt"):
        calib = Calibration.from_file(KITTI / "training" / "calib" / f"{frame}.txt")
        for x in read_labels(KITTI / "training" / "label_2" / f"{frame}.txt"):
            if x.cls == "Car" and x.occlusion == 0 and x.truncation == 0:
                box = box_to_image(box_corners_rect(x.dims_hwl, x.location, x.rotation_y), calib, (375, 1242))
                ious.append(0.0 if box is None else iou_2d(box, x.box2d))
    print(f"visible cars: {len(ious)}, median IoU {np.median(ious):.3f}, minimum {min(ious):.3f}")
    assert len(ious) > 50 and np.median(ious) > 0.8
