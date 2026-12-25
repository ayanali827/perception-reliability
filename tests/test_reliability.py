"""Tests of the calibration maps and the monitor signals on cases with known answers."""
from __future__ import annotations

import numpy as np
import pytest

import monitors
import reliability as rel
from kitti_utils import Calibration

RNG = np.random.default_rng(0)
TOY = Calibration(p2=np.array([[700.0, 0, 600, 0], [0, 700, 180, 0], [0, 0, 1, 0]]), r0=np.eye(3),
                  tr=np.array([[0.0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0]]))


def test_fits_recover_known_distortion() -> None:
    """True probability sigmoid(0.5 z - 1) for scores sigmoid(z): Platt finds a = 0.5, b = -1."""
    z = RNG.normal(0, 2, 200_000)
    platt = rel.fit_platt(rel.sigmoid(z), RNG.random(z.size) < rel.sigmoid(0.5 * z - 1))
    assert (platt["a"], platt["b"]) == pytest.approx((0.5, -1), abs=0.03)
    temperature = rel.fit_temperature(rel.sigmoid(z), RNG.random(z.size) < rel.sigmoid(z / 2))
    assert temperature["T"] == pytest.approx(2, abs=0.05) and temperature["a"] == pytest.approx(1 / temperature["T"])


def test_identity_map_and_order() -> None:
    s = np.array([0.1, 0.5, 0.9])
    assert rel.calibrate(s, {"a": 1.0, "b": 0.0}) == pytest.approx(s)
    assert (np.diff(rel.calibrate(s, {"a": 0.3, "b": -2.0})) > 0).all()
    assert np.isfinite(rel.calibrate(np.array([0.0, 1.0]), {"a": 1.0, "b": 0.0})).all()


def test_nll_known_value() -> None:
    """z = 0 gives p = 0.5, so the NLL is ln 2 whatever the outcome."""
    assert rel.nll(np.zeros(2), np.array([True, False])) == pytest.approx(np.log(2))


def test_lidar_signals() -> None:
    """Two of four points lie in the 30 m x 4 m zone; the one behind the car is not in view."""
    points = np.array([[10.0, 0, 0, 1], [20, 1.5, 0, 1], [10, 5, 0, 1], [-10, 0, 0, 1]])
    s = monitors.lidar_signals(points, TOY, (375, 1242), {"max_forward_m": 30.0, "max_lateral_m": 2.0})
    assert s == {"zone_density": pytest.approx(2 / 120), "points_in_view": 3.0}


def test_camera_signals() -> None:
    """Half black, half white: mean 0.5, standard deviation 0.5."""
    image = np.zeros((4, 4, 3), np.uint8)
    image[:2] = 255
    assert monitors.camera_signals(image) == pytest.approx({"brightness": 0.5, "contrast": 0.5})


def test_alarm_and_correlation() -> None:
    """The alarm uses the clean tuning range; a signal proportional to AP correlates perfectly."""
    rows = [{"split": "tune_slice", "condition": "clean", "x": v} for v in np.linspace(0, 1, 101)]
    for name, v in (("clean", 0.5), ("mild", 0.4), ("severe", -1.0)):
        rows += [{"split": "val_subset", "condition": name, "x": v}] * 4
    out = monitors.analyse(rows, "x", {"clean": 50.0, "mild": 40.0, "severe": -100.0})
    assert out["normal_range"] == pytest.approx((0.025, 0.975))
    assert [c["alarm_rate"] for c in out["conditions"]] == [0, 0, 1]
    assert out["pearson"] == pytest.approx(1) and out["spearman"] == pytest.approx(1)
