"""Phase 0 smoke tests: CUDA, compiled OpenPCDet ops and a PointPillars forward pass.

The point cloud is synthetic random noise. These tests only prove that the software
stack runs on the GPU; they produce no performance metric.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

ROOT: Path = Path(__file__).resolve().parents[1]
CONFIG: dict = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
MODEL_FILES: list[Path] = [ROOT / CONFIG["paths"][key] for key in ("openpcdet", "pointpillars_cfg", "pointpillars_ckpt")]
requires_model = pytest.mark.skipif(not all(p.exists() for p in MODEL_FILES), reason="OpenPCDet code or checkpoint missing")


@requires_cuda
def test_cuda_matmul() -> None:
    """I @ A = A, computed on the GPU."""
    a = torch.arange(9.0, device="cuda").reshape(3, 3)
    assert torch.equal(torch.eye(3, device="cuda") @ a, a)


@requires_cuda
def test_iou3d_known_values() -> None:
    """Compiled CUDA op: 3D IoU is 1 for identical boxes and 1/3 for a half-length shift.

    Boxes are [x, y, z, dx, dy, dz, yaw] in metres and radians (LiDAR frame). Shifting a
    4 m long box by 2 m gives intersection 2wh and union 6wh, so IoU = 1/3.
    """
    from pcdet.ops.iou3d_nms.iou3d_nms_utils import boxes_iou3d_gpu

    box = torch.tensor([[10.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0]], device="cuda")
    shifted = box.clone()
    shifted[0, 0] += 2.0
    iou = boxes_iou3d_gpu(box, torch.cat([box, shifted]))
    assert iou.cpu().numpy() == pytest.approx(np.array([[1.0, 1.0 / 3.0]]), abs=1e-3)


@requires_cuda
@requires_model
def test_pointpillars_forward(monkeypatch: pytest.MonkeyPatch) -> None:
    """The KITTI checkpoint loads completely and runs on the GPU."""
    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.datasets import DatasetTemplate
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.utils import common_utils

    logger = common_utils.create_logger()
    # OpenPCDet resolves _BASE_CONFIG_ relative to its tools/ folder.
    monkeypatch.chdir(ROOT / CONFIG["paths"]["openpcdet"] / "tools")
    cfg_from_yaml_file(os.fspath(ROOT / CONFIG["paths"]["pointpillars_cfg"]), cfg)
    dataset = DatasetTemplate(
        dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, training=False,
        root_path=ROOT / "data" / "kitti", logger=logger,
    )
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=dataset)
    ckpt = ROOT / CONFIG["paths"]["pointpillars_ckpt"]
    state = torch.load(ckpt, map_location="cpu")["model_state"]
    own = model.state_dict()
    mismatched = [k for k in own if k not in state or state[k].shape != own[k].shape]
    assert [k for k in mismatched if k != "global_step"] == []
    model.load_params_from_file(filename=os.fspath(ckpt), logger=logger, to_cpu=True)
    model.cuda().eval()

    rng = np.random.default_rng(CONFIG["seed"])
    low, high = [0.0, -39.0, -3.0, 0.0], [69.0, 39.0, 1.0, 1.0]  # x, y, z (m), reflectance
    points = rng.uniform(low, high, size=(20000, 4)).astype(np.float32)
    batch = dataset.collate_batch([dataset.prepare_data({"points": points, "frame_id": 0})])
    load_data_to_gpu(batch)
    with torch.no_grad():
        predictions, _ = model(batch)
    assert predictions[0]["pred_boxes"].shape[1] == 7
    assert torch.isfinite(predictions[0]["pred_scores"]).all()
