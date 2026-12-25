"""Tests of the late fusion on small cases with known answers."""
from __future__ import annotations

import numpy as np
import pytest

import fuse
from common import load_config
from kitti_utils import Calibration, Label, box_corners_rect, box_to_image, parse_labels

CFG = load_config()
TOY = Calibration(p2=np.array([[700.0, 0, 600, 0], [0, 700, 180, 0], [0, 0, 1, 0]]), r0=np.eye(3),
                  tr=np.array([[0.0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0]]))
HW = (375, 1242)


def line(cls: str, box: list[float], x: float, z: float, score: float) -> str:
    """KITTI prediction: a 4 x 2 x 1.5 m object facing the camera axis at (x, 1.5, z)."""
    return f"{cls} -1 -1 0 {' '.join(map(str, box))} 1.5 2.0 4.0 {x} 1.5 {z} {-np.pi / 2} {score}\n"


def test_scores() -> None:
    """Matched 0.6 and 0.5: 1 - 0.4 * 0.5 = 0.8. Unmatched 0.4 with alpha 0.5: 0.2."""
    assert fuse.fuse_scores(np.array([0.6, 0.4]), np.array([0.5]), [(0, 0)], 0.5) == pytest.approx([0.8, 0.2])


def test_matching_is_globally_optimal_and_class_aware() -> None:
    """Greedy would pair L0-C0 (best IoU) and leave L1 alone; the assignment pairs both."""
    lidar = np.array([[0.0, 0, 100, 100], [12, 0, 112, 100]])
    camera = np.array([[2.0, 0, 102, 100], [-25, 0, 75, 100]])
    car = np.array(["Car", "Car"], dtype=object)
    assert fuse.match_boxes(lidar, camera, car, car, 0.5) == [(0, 1), (1, 0)]
    assert fuse.match_boxes(lidar, camera, car, np.array(["Pedestrian"] * 2, dtype=object), 0.5) == []
    assert fuse.match_boxes(lidar[:1], camera[1:], car[:1], car[:1], 0.7) == []
    assert fuse.match_boxes(lidar, np.zeros((0, 4)), car, np.array([], dtype=object), 0.5) == []


def test_yaw_error_shifts_image_sideways() -> None:
    """A point straight ahead moves by f tan(1 deg) = 12.2 px to the right and not vertically."""
    point = np.array([[20.0, 0, 0]])
    (uv,), (shifted,) = TOY.velo_to_image(point)[0], fuse.rotate_extrinsics(TOY, 1.0).velo_to_image(point)[0]
    assert shifted - uv == pytest.approx([700 * np.tan(np.radians(1)), 0])


def test_project_box_matches_direct_projection() -> None:
    label = Label("Car", 0, 0, 0, np.zeros(4), np.array([1.5, 2, 4]), np.array([1.0, 1.5, 15]), 0.4, 0.9)
    direct = box_to_image(box_corners_rect(label.dims_hwl, label.location, label.rotation_y), TOY, HW)
    assert fuse.project_box(label, TOY, TOY, HW) == pytest.approx(direct)


def test_fuse_detections() -> None:
    """One matched car, one LiDAR-only car, one car behind the camera, one camera-only car."""
    corners = box_corners_rect(np.array([1.5, 2, 4]), np.array([0, 1.5, 15.0]), -np.pi / 2)
    seen = box_to_image(corners, TOY, HW).tolist()
    text = (line("Car", seen, 0, 15, 0.6) + line("Car", [0, 0, 1, 1], -8, 20, 0.4) + line("Car", [0, 0, 1, 1], 0, 1, 0.9))
    lidar = parse_labels(text.splitlines())
    camera = parse_labels([line("Car", seen, 0, 0, 0.5), line("Car", [1100, 100, 1200, 200], 0, 0, 0.7)])
    out = fuse.fuse_detections(lidar, camera, TOY, TOY, HW, 0.5, 0.5, 0.3)
    assert out.scores == pytest.approx([0.8, 0.2, 0.45])
    assert (out.lidar_cars, out.matched_cars, out.camera_only_cars) == (2, 1, 1)
    written = fuse.rescored(text, out.scores).splitlines()
    assert [x.split()[:15] for x in written] == [x.split()[:15] for x in text.splitlines()]
    assert [float(x.split()[15]) for x in written] == pytest.approx([0.8, 0.2, 0.45])
    wrong = fuse.fuse_detections(lidar, camera, TOY, fuse.rotate_extrinsics(TOY, 5), HW, 0.5, 0.5, 0.3)
    assert wrong.matched_cars == 0 and wrong.camera_only_cars == 2


def test_empty_frames() -> None:
    out = fuse.fuse_detections([], [], TOY, TOY, HW, 0.5, 0.5, 0.3)
    assert out.scores.size == 0 and (out.lidar_cars, out.matched_cars, out.camera_only_cars) == (0, 0, 0)
    assert fuse.rescored("", out.scores) == ""


def test_conditions() -> None:
    """Weather hits both sensors, other corruptions exactly one."""
    cases = fuse.conditions(CFG)
    assert cases["fog_s3"] == fuse.Condition("fog_s3", "fog_s3")
    assert cases["low_light_s5"] == fuse.Condition("clean", "low_light_s5")
    assert cases["beam_reduction_s1"] == fuse.Condition("beam_reduction_s1", "clean")
    assert len(cases) == 1 + 3 * 9 + 1 + 3


def test_monitor_summary() -> None:
    """Frames: 1 of 2 matched, 1 of 1 matched, no LiDAR cars. Pooled 2/3, mean of frames 0.75."""
    rows = [{"lidar_cars": a, "matched_cars": b, "camera_only_cars": c} for a, b, c in ((2, 1, 0), (1, 1, 2), (0, 0, 1))]
    s = fuse.monitor_summary(rows)
    assert s["match_rate"] == pytest.approx(2 / 3) and s["mean_frame_match_rate"] == pytest.approx(0.75)
    assert s["frames_with_lidar_cars"] == 2 and s["camera_only_cars"] == 3
