"""Adapter for the corruption code of Dong et al. (CVPR 2023, "KITTI-C"), used unmodified.

That code imports packages it needs only for corruptions not used here (open3d, h5py,
mmdet3d, distortion); empty stand-ins are registered for them. It also expects older
library versions, so removed aliases (``scipy.integrate.trapz``, ``np.bool``) are restored.
"""
from __future__ import annotations

import importlib
import sys
import types
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

UNUSED_IMPORTS = ("open3d", "h5py", "distortion", "mmdet3d", "mmdet3d.core", "mmdet3d.core.bbox",
                  "mmdet3d.core.bbox.structures", "mmdet3d.core.bbox.structures.utils")


@lru_cache(maxsize=1)
def load(code_dir: Path, fog_tables: Path) -> types.SimpleNamespace:
    """Import the KITTI-C modules: ``lidar``, ``camera``, ``fog_sim``, ``lisa`` and ``bbox``."""
    import scipy.integrate

    for name in UNUSED_IMPORTS:
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["mmdet3d.core.bbox.structures.utils"].points_cam2img = None      # sunlight only
    if not hasattr(scipy.integrate, "trapz"):
        scipy.integrate.trapz = scipy.integrate.trapezoid
    if "bool" not in np.__dict__:
        np.bool = bool
    sys.path[:0] = [str(code_dir), str(code_dir / "utils")]
    names = {"lidar": "LiDAR_corruptions", "camera": "Camera_corruptions", "fog_sim": "utils.fog_sim",
             "lisa": "utils.lisa", "bbox": "utils.bbox_util"}
    modules: dict[str, Any] = {key: importlib.import_module(name) for key, name in names.items()}
    modules["fog_sim"].INTEGRAL_PATH = fog_tables       # the tables are not shipped with KITTI-C
    return types.SimpleNamespace(**modules)
