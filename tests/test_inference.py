"""Tests for the detector scripts: class mapping, output format and prediction caching."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import run_camera
from inference import ensure_predictions

NAMES = {0: "person", 2: "car", 7: "truck"}
CLASS_MAP = {"person": "Pedestrian", "car": "Car", "truck": "Car"}


class Boxes(SimpleNamespace):
    def __len__(self) -> int:
        return len(self.conf)


def boxes(rows: list[tuple[float, ...]]) -> Boxes:
    t = torch.tensor(rows, dtype=torch.float32).reshape(-1, 6)
    return Boxes(xyxy=t[:, :4], conf=t[:, 4], cls=t[:, 5])


def test_duplicate_after_class_mapping_is_merged() -> None:
    """The same vehicle found as car (0.9) and truck (0.6) gives one Car; a person there stays."""
    found = boxes([(0, 0, 100, 100, 0.6, 7), (0, 0, 100, 98, 0.9, 2), (0, 0, 100, 100, 0.5, 0),
                   (200, 0, 300, 100, 0.4, 7)])
    lines = [x.split() for x in run_camera.to_kitti_lines(found, NAMES, CLASS_MAP, 0.7)]
    assert [(x[0], float(x[-1])) for x in lines] == [("Car", 0.9), ("Pedestrian", 0.5), ("Car", 0.4)]
    assert all(len(x) == 16 for x in lines)
    assert [float(v) for v in lines[0][4:8]] == [0, 0, 100, 98]


def test_no_detections() -> None:
    assert run_camera.to_kitti_lines(boxes([]), NAMES, CLASS_MAP, 0.7) == []


def test_prediction_cache(tmp_path: Path) -> None:
    """Complete folders are reused; incomplete, forced and interrupted runs are redone."""
    calls: list[int] = []

    def fake(cfg: dict, ids: list[str], data: Path, out: Path) -> None:
        calls.append(1)
        for i in ids:
            (out / f"{i}.txt").write_text("")

    out = tmp_path / "model" / "clean"
    assert ensure_predictions({}, fake, ["1", "2"], tmp_path, out)
    assert not ensure_predictions({}, fake, ["1", "2"], tmp_path, out)
    assert ensure_predictions({}, fake, ["1", "2"], tmp_path, out, force=True)
    (out / "2.txt").unlink()
    assert ensure_predictions({}, fake, ["1", "2"], tmp_path, out)
    assert len(calls) == 3

    def broken(cfg: dict, ids: list[str], data: Path, folder: Path) -> None:
        raise RuntimeError("stopped")

    with pytest.raises(RuntimeError):
        ensure_predictions({}, broken, ["1", "2", "3"], tmp_path, out)
    assert not out.exists()
