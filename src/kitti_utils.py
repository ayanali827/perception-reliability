"""KITTI calibration, projection, labels and 3D boxes; run as a script to draw a check image.

Coordinate frames (all metric units are metres, all angles radians):
  velodyne : x forward, y left,  z up      (LiDAR points)
  rect     : x right,   y down,  z forward (rectified camera 0; KITTI labels live here)
  image    : u right,   v down   (pixels of the left colour camera, image_2)

Projection chain, with homogeneous coordinates where needed:
  x_rect = R0_rect (Tr_velo_to_cam [x_velo; 1])
  [u w, v w, w]^T = P2 [x_rect; 1],   pixel = (u, v)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from common import ROOT, load_config, make_parser, project_path, read_ids, setup_logging

MIN_DEPTH_M: float = 1e-3  # points must lie in front of the camera to be projected
# Corner pairs forming the 12 edges of a box, for the corner order of box_corners_rect.
BOX_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))


@dataclass(frozen=True)
class Calibration:
    """Matrices of one frame: P2 (3x4), R0_rect (3x3), Tr_velo_to_cam (3x4)."""

    p2: np.ndarray
    r0: np.ndarray
    tr: np.ndarray

    @classmethod
    def from_file(cls, path: Path) -> "Calibration":
        rows = dict(line.split(":", 1) for line in path.read_text().splitlines() if ":" in line)
        mat = {k: np.array(v.split(), dtype=np.float64) for k, v in rows.items()}
        return cls(mat["P2"].reshape(3, 4), mat["R0_rect"].reshape(3, 3),
                   mat["Tr_velo_to_cam"].reshape(3, 4))

    def velo_to_rect(self, xyz: np.ndarray) -> np.ndarray:
        """x_rect = R0_rect (R x_velo + t) for (N, 3) points, Tr_velo_to_cam = [R | t]."""
        return (xyz @ self.tr[:, :3].T + self.tr[:, 3]) @ self.r0.T

    def rect_to_velo(self, xyz: np.ndarray) -> np.ndarray:
        """Inverse of :meth:`velo_to_rect`."""
        cam = np.linalg.solve(self.r0, xyz.T).T
        return np.linalg.solve(self.tr[:, :3], (cam - self.tr[:, 3]).T).T

    def rect_to_image(self, xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project (N, 3) rect points; return (N, 2) pixels and the (N,) rect depth z.

        Pixels are NaN where the point is not in front of the camera.
        """
        uvw = xyz @ self.p2[:, :3].T + self.p2[:, 3]
        front = (xyz[:, 2] > MIN_DEPTH_M) & (uvw[:, 2] > MIN_DEPTH_M)
        uv = np.full((len(xyz), 2), np.nan)
        uv[front] = uvw[front, :2] / uvw[front, 2:3]
        return uv, xyz[:, 2]

    def velo_to_image(self, xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Velodyne points directly to pixels and rect depth."""
        return self.rect_to_image(self.velo_to_rect(xyz))


@dataclass(frozen=True)
class Label:
    """One line of a KITTI label file."""

    cls: str
    truncation: float           # 0 (inside the image) .. 1 (fully outside)
    occlusion: int              # 0 visible, 1 partly, 2 largely occluded, 3 unknown
    alpha: float                # observation angle
    box2d: np.ndarray           # left, top, right, bottom (pixels)
    dims_hwl: np.ndarray        # height, width, length (m)
    location: np.ndarray        # bottom-centre of the box in the rect frame (m)
    rotation_y: float           # yaw about the rect y axis
    score: float | None = None  # only in prediction files


def read_labels(path: Path) -> list[Label]:
    """Parse a KITTI label (15 fields) or prediction (16 fields, with score) file."""
    return parse_labels(path.read_text().splitlines())


def parse_labels(lines: list[str]) -> list[Label]:
    """Parse lines in KITTI format; empty lines are skipped."""
    labels = []
    for line in lines:
        f = line.split()
        if not f:
            continue
        v = [float(x) for x in f[1:]]
        labels.append(Label(f[0], v[0], int(v[1]), v[2], np.array(v[3:7]), np.array(v[7:10]),
                            np.array(v[10:13]), v[13], v[14] if len(v) > 14 else None))
    return labels


def box_corners_rect(dims_hwl: np.ndarray, location: np.ndarray, rotation_y: float) -> np.ndarray:
    """Eight corners (8, 3) of a KITTI box in the rect frame.

    Object frame: x along the length, z along the width, y from 0 (bottom) to -h (top).
    x_rect = R_y(r) x_obj + t,  R_y(r) = [[cos r, 0, sin r], [0, 1, 0], [-sin r, 0, cos r]].
    Corners 0-3 are the bottom face, 4-7 the top face; 0, 1, 4, 5 are the front (+x).
    """
    h, w, l = dims_hwl
    x = np.array([1, 1, -1, -1] * 2) * l / 2
    y = np.array([0] * 4 + [-1] * 4) * h
    z = np.array([1, -1, -1, 1] * 2) * w / 2
    c, s = np.cos(rotation_y), np.sin(rotation_y)
    rot = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.stack([x, y, z], axis=1) @ rot.T + location


def box_to_image(corners: np.ndarray, calib: Calibration, image_hw: tuple[int, int]) -> np.ndarray | None:
    """Image box [left, top, right, bottom]: min/max of the projected corners, clipped.

    Returns None if any corner is behind the camera or the clipped box is empty.
    """
    uv, _ = calib.rect_to_image(corners)
    if np.isnan(uv).any():
        return None
    limit = np.array([image_hw[1] - 1, image_hw[0] - 1])
    low, high = np.clip(uv.min(axis=0), 0, limit), np.clip(uv.max(axis=0), 0, limit)
    return np.concatenate([low, high]) if (high > low).all() else None


def iou_2d(a: np.ndarray, b: np.ndarray) -> float:
    """IoU = |A ∩ B| / |A ∪ B| of two [left, top, right, bottom] boxes."""
    wh = np.clip(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0, None)
    inter = float(wh.prod())
    union = float((a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod()) - inter
    return inter / union if union > 0 else 0.0


def load_points(path: Path) -> np.ndarray:
    """Read a velodyne scan as (N, 4) float32: x, y, z (m, velodyne frame), reflectance."""
    return np.fromfile(path, dtype=np.float32).reshape(-1, 4)


def draw_projection(frame: str, kitti_root: Path, max_depth_m: float = 60.0) -> np.ndarray:
    """Overlay LiDAR points (colour = depth, red near) and 3D GT boxes on the left image."""
    train = kitti_root / "training"
    image = cv2.imread(str(train / "image_2" / f"{frame}.png"))
    calib = Calibration.from_file(train / "calib" / f"{frame}.txt")
    uv, depth = calib.velo_to_image(load_points(train / "velodyne" / f"{frame}.bin")[:, :3])
    h, w = image.shape[:2]
    with np.errstate(invalid="ignore"):
        keep = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    scaled = (255 * (1 - np.clip(depth[keep] / max_depth_m, 0, 1))).astype(np.uint8)
    colours = cv2.applyColorMap(scaled.reshape(-1, 1), cv2.COLORMAP_JET)[:, 0]
    for (u, v), colour in zip(uv[keep].astype(int), colours):
        cv2.circle(image, (int(u), int(v)), 1, colour.tolist(), -1)
    for label in read_labels(train / "label_2" / f"{frame}.txt"):
        if label.cls == "DontCare":
            continue
        corners, _ = calib.rect_to_image(box_corners_rect(label.dims_hwl, label.location, label.rotation_y))
        if np.isnan(corners).any():
            continue
        for i, j in BOX_EDGES:
            cv2.line(image, corners[i].astype(int).tolist(), corners[j].astype(int).tolist(),
                     (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(image, f"{label.cls} {label.location[2]:.0f} m", corners[4:].min(axis=0).astype(int).tolist(),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return image


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--frame", help="KITTI frame ID (default: the tuning frame with most cars)")
    args = parser.parse_args()
    cfg = load_config(args.config)
    logger = setup_logging(cfg, "kitti_utils")
    out = project_path(cfg, "figures") / "debug_projection.png"
    if out.exists() and not args.force:
        logger.info("%s exists; skipping (use --force)", out)
        return
    kitti_root = project_path(cfg, "kitti_root")
    frame = args.frame or max(
        read_ids(ROOT / "splits" / "tune_slice.txt"),
        key=lambda i: sum(x.cls == "Car" for x in read_labels(kitti_root / "training/label_2" / f"{i}.txt")))
    cv2.imwrite(str(out), draw_projection(frame, kitti_root))
    logger.info("wrote %s (frame %s)", out, frame)


if __name__ == "__main__":
    main()
