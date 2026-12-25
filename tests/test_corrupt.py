"""Tests of the corruptions on small cases with known answers."""
from __future__ import annotations

import numpy as np
import pytest

import corrupt
from common import load_config, project_path
from kitti_utils import Calibration, Label

CFG = load_config()
needs_kitti_c = pytest.mark.skipif(not project_path(CFG, "kitti_c_code").exists(), reason="KITTI-C code missing")
TOY = Calibration(p2=np.array([[100.0, 0, 50, 0], [0, 100, 40, 0], [0, 0, 1, 0]]), r0=np.eye(3),
                  tr=np.array([[0.0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0]]))
# 4 x 2 x 1.5 m car whose bottom centre is 10 m ahead and 1 m below the sensors; length along rect x.
CAR = Label("Car", 0.0, 0, 0.0, np.array([20.0, 30, 60, 50]), np.array([1.5, 2.0, 4.0]), np.array([0.0, 1.0, 10.0]), 0.0)


def rng() -> np.random.Generator:
    return np.random.default_rng(0)


def cloud(n: int = 2000) -> np.ndarray:
    r = rng()
    return np.column_stack([r.uniform(2, 60, n), r.uniform(-10, 10, n), r.uniform(-2, 1, n),
                            r.uniform(0, 1, n)]).astype(np.float32)


def test_fog_formula() -> None:
    """At beta d = ln 2 the image and the airlight mix half and half."""
    image = np.full((2, 2, 3), 100, np.uint8)
    foggy = corrupt.blend_fog(image, np.array([[0.0, 10], [10, 1e6]]), np.log(2) / 10, 200)
    assert foggy[..., 0].tolist() == [[100, 150], [150, 200]]


def test_dense_depth_nearest_fill_and_closest_point() -> None:
    """Points at 10 m (u 40) and, on one pixel (u 60), at 20 and 5 m: gaps copy the nearest."""
    points = np.array([[10.0, 1, 0, 0], [20.0, -2, 0, 0], [5.0, -0.5, 0, 0]])
    depth = corrupt.dense_depth(points, TOY, (80, 100))
    assert depth[40, 40] == depth[0, 10] == pytest.approx(10)
    assert depth[40, 60] == depth[70, 90] == pytest.approx(5)


def test_beams() -> None:
    """Points placed exactly on each beam are recognised; k = 2 keeps the even beams."""
    e = np.radians(corrupt.BEAM_ELEVATIONS_DEG)
    points = np.column_stack([20 * np.cos(e), np.zeros(64), 20 * np.sin(e), np.arange(64)])
    assert corrupt.assign_beams(points).tolist() == list(range(64))
    for severity, k in ((1, 2), (5, 8)):
        kept = corrupt.lidar_beam_reduction(points, severity, [], TOY, rng(), CFG)
        assert kept[:, 3].tolist() == list(range(0, 64, k))


def test_in_box() -> None:
    inside = np.array([[1.9, 0.9, 10.9], [2.1, 0.9, 10], [0, 1.1, 10], [0, -0.6, 10], [0, 0, 11.1]])
    assert corrupt.in_box(inside, CAR).tolist() == [True, False, False, False, False]
    turned = Label(**{**CAR.__dict__, "rotation_y": np.pi / 2})       # length now along z
    assert corrupt.in_box(np.array([[0, 0, 11.9], [1.9, 0, 10]]), turned).tolist() == [True, False]


@needs_kitti_c
@pytest.mark.parametrize("severity, share", [(1, 0.06), (5, 0.30)])
def test_point_dropout_share(severity: int, share: float) -> None:
    assert len(corrupt.lidar_point_dropout(cloud(), severity, [], TOY, rng(), CFG)) == round(2000 * (1 - share))


@needs_kitti_c
def test_local_dropout_only_inside_boxes() -> None:
    """Severity 5 removes half of the points inside the box and none outside."""
    r = rng()
    inside = np.column_stack([r.uniform(9.1, 10.9, 100), r.uniform(-1.9, 1.9, 100), r.uniform(-0.9, 0.4, 100), np.ones(100)])
    outside = np.column_stack([r.uniform(20, 30, 50), np.zeros(50), np.zeros(50), np.zeros(50)])
    kept = corrupt.lidar_local_dropout(np.vstack([inside, outside]), 5, [CAR], TOY, rng(), CFG)
    assert (kept[:, 3] == 1).sum() == 50 and (kept[:, 3] == 0).sum() == 50


@needs_kitti_c
@pytest.mark.parametrize("name", ["fog", "snow"])
def test_lidar_weather(name: str) -> None:
    """No points are added and the total returned intensity falls with the severity.

    (Not the mean: lost points are the dimmest ones, so the mean of the rest can rise.)
    """
    points, totals = cloud(), []
    for severity in (1, 5):
        out = corrupt.LIDAR[name](points, severity, [], TOY, rng(), CFG)
        assert 0 < len(out) <= len(points) and np.isfinite(out).all()
        assert out[:, 3].min() >= 0 and out[:, 3].max() <= 1
        totals.append(out[:, 3].sum())
    assert totals[1] < totals[0] < points[:, 3].sum()


def test_fog_hard_target_intensity() -> None:
    """Without a fog echo the intensity is exp(-2 alpha r) I, not rounded to 0 or 1."""
    if not project_path(CFG, "fog_tables").exists():
        pytest.skip("fog tables missing")
    out = corrupt.lidar_fog(np.array([[10.0, 0, 0, 0.6]], np.float32), 1, [], TOY, rng(), CFG)
    assert out[0, :3] == pytest.approx([10, 0, 0]) and out[0, 3] == pytest.approx(0.6 * np.exp(-0.1), abs=1 / 255)


def test_low_light_statistics() -> None:
    """Severity 1 on white: mean 1 (clipped noise aside), on 0.5 grey: mean 0.5^1.5 = 0.354."""
    grey = np.full((200, 200, 3), 127, np.uint8)
    out = corrupt.camera_low_light(grey, 1, [], TOY, None, rng(), CFG) / 255.0
    expected = (127 / 255) ** 1.5
    assert out.mean() == pytest.approx(expected, abs=2e-3)
    assert out.std() == pytest.approx(np.sqrt(expected / 400 + 0.005**2), rel=0.03)


def test_occlusion_patch_area() -> None:
    """Severity 5 covers half of the 40 x 20 px box, inside the box only."""
    out = corrupt.camera_occlusion_patch(np.zeros((80, 100, 3), np.uint8), 5, [CAR], TOY, None, rng(), CFG)
    covered = out[..., 0] > 0
    assert covered[30:50, 20:60].sum() == covered.sum() == pytest.approx(400, rel=0.1)


@needs_kitti_c
@pytest.mark.parametrize("name", ["snow", "gaussian_noise", "motion_blur"])
def test_kitti_c_camera(name: str) -> None:
    """Same shape and type, changed content, repeatable, and stronger at severity 5."""
    image = rng().integers(0, 255, (96, 128, 3)).astype(np.uint8)
    image = np.repeat(np.repeat(image[:12, :16], 8, axis=0), 8, axis=1)
    weak, again, strong = (corrupt.CAMERA[name](image, s, [], TOY, None, rng(), CFG) for s in (1, 1, 5))
    assert weak.shape == image.shape and weak.dtype == np.uint8 and (weak == again).all()
    change = [np.abs(x.astype(int) - image).mean() for x in (weak, strong)]
    assert 0 < change[0] < change[1]


def test_frame_seed_is_stable_and_distinct() -> None:
    a = corrupt.frame_seed(CFG, "lidar", "fog", 1, "000001")
    assert a == corrupt.frame_seed(CFG, "lidar", "fog", 1, "000001") != corrupt.frame_seed(CFG, "lidar", "fog", 1, "000002")
