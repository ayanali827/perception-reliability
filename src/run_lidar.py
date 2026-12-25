"""PointPillars (OpenPCDet, pretrained on KITTI) inference on a frame list, then evaluation.

Preprocessing, the score threshold (0.1) and NMS are those of OpenPCDet's KITTI config. Only
points inside the camera's field of view are used, as in training.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from common import project_path
from inference import run_detector


def load_model_and_data(cfg: dict[str, Any], ids: list[str], data_dir: Path) -> tuple[Any, Any, list[str]]:
    """Return (model on the GPU in eval mode, dataset over ``ids``, class names).

    ``data_dir`` holds ``<frame>.bin`` scans, clean or corrupted. Ground-truth annotations are
    removed from the dataset, so the detector cannot see them.
    """
    import logging

    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    from pcdet.models import build_network

    class FolderKitti(KittiDataset):
        """KITTI val restricted to ``ids``, reading the scans from ``data_dir``."""

        def get_lidar(self, idx: str) -> np.ndarray:
            return np.fromfile(data_dir / f"{idx}.bin", dtype=np.float32).reshape(-1, 4)

    logger = logging.getLogger("pcdet")
    cwd = Path.cwd()
    os.chdir(project_path(cfg, "openpcdet") / "tools")  # _BASE_CONFIG_ is relative to tools/
    try:
        model_cfg = cfg_from_yaml_file(str(project_path(cfg, "pointpillars_cfg")), EasyDict())
    finally:
        os.chdir(cwd)
    dataset = FolderKitti(dataset_cfg=model_cfg.DATA_CONFIG, class_names=model_cfg.CLASS_NAMES,
                          training=False, root_path=project_path(cfg, "kitti_root"), logger=logger)
    infos = {i["point_cloud"]["lidar_idx"]: {k: v for k, v in i.items() if k != "annos"}
             for i in dataset.kitti_infos}
    dataset.kitti_infos = [infos[i] for i in ids]
    model = build_network(model_cfg=model_cfg.MODEL, num_class=len(model_cfg.CLASS_NAMES), dataset=dataset)
    model.load_params_from_file(filename=str(project_path(cfg, "pointpillars_ckpt")), logger=logger, to_cpu=True)
    return model.cuda().eval(), dataset, model_cfg.CLASS_NAMES


def predict(cfg: dict[str, Any], ids: list[str], data_dir: Path, out: Path) -> None:
    """Write one KITTI-format detection file per frame to ``out``."""
    import torch
    from pcdet.models import load_data_to_gpu
    from torch.utils.data import DataLoader

    model, dataset, class_names = load_model_and_data(cfg, ids, data_dir)
    loader = DataLoader(dataset, batch_size=4, num_workers=4, shuffle=False, collate_fn=dataset.collate_batch)
    with torch.no_grad():
        for batch in loader:
            load_data_to_gpu(batch)
            predictions, _ = model(batch)
            dataset.generate_prediction_dicts(batch, predictions, class_names, output_path=out)
    for frame in ids:
        (out / f"{frame}.txt").touch()      # frames without detections still get a file


if __name__ == "__main__":
    run_detector(__doc__, "run_lidar", "lidar", "velodyne", lambda cfg: cfg["models"]["lidar"], predict)
