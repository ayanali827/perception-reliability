"""Corrupted KITTI data: 5 LiDAR and 6 camera corruptions at severities 1 to 5.

From KITTI-C (Dong et al., CVPR 2023), called through ``kitti_c.py``: LiDAR fog, snow, point
dropout and local dropout; camera snow, Gaussian noise and motion blur. Written here, with
the formula in each docstring: LiDAR beam reduction; camera fog, low light and occlusion
patches. See docs/corruptions.md. Run as a script to write the example images.

Every frame has its own random seed, made from (config seed, sensor, corruption, severity,
frame), so the data do not depend on the order or number of worker processes.
"""
from __future__ import annotations

import multiprocessing
import zlib
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np

import kitti_c
from common import ROOT, load_config, make_parser, project_path, read_ids, setup_logging
from kitti_utils import Calibration, Label, box_corners_rect, load_points, read_labels

INTENSITY_SCALE = 255.0     # the fog simulator works with 8-bit intensities, KITTI stores 0..1
# Elevation of each of the 64 beams (degrees, top to bottom) in the velodyne frame, measured
# on the tuning slice: KITTI files store the scan ring by ring, so rings can be separated at the
# jumps in azimuth; each value is the median over 100 frames of the ring's median elevation.
BEAM_ELEVATIONS_DEG = np.array([
    2.57, 2.20, 1.97, 1.51, 1.26, 0.85, 0.59, 0.17,
    -0.15, -0.56, -0.85, -1.13, -1.50, -1.83, -2.15, -2.49,
    -2.77, -3.14, -3.41, -3.79, -4.08, -4.42, -4.75, -5.03,
    -5.43, -5.75, -6.03, -6.31, -6.69, -7.07, -7.27, -7.65,
    -8.29, -8.83, -9.30, -9.70, -10.17, -10.77, -11.27, -11.70,
    -12.16, -12.58, -13.10, -13.63, -14.20, -14.64, -15.13, -15.49,
    -16.11, -16.63, -17.19, -17.64, -18.14, -18.55, -19.00, -19.54,
    -20.05, -20.65, -21.13, -21.53, -21.98, -22.61, -23.14, -23.62,
])


def frame_seed(cfg: dict[str, Any], *parts: object) -> int:
    """Stable 32-bit seed from the config seed and the given parts."""
    return zlib.crc32("/".join(map(str, (cfg["seed"], *parts))).encode())


def kitti_c_code(cfg: dict[str, Any]) -> SimpleNamespace:
    return kitti_c.load(project_path(cfg, "kitti_c_code"), project_path(cfg, "fog_tables"))


def level(cfg: dict[str, Any], key: str, severity: int) -> float:
    """Parameter ``key`` at severity 1..5."""
    return cfg["corruptions"][key][severity - 1]


# ---------------------------------------------------------------- LiDAR, velodyne frame, (N, 4)

def front_sector(points: np.ndarray, max_azimuth_deg: float) -> np.ndarray:
    """Points within +-max_azimuth of forward (+x). Wider than the camera's field of view;
    the detector discards everything outside that view anyway."""
    return points[np.abs(np.degrees(np.arctan2(points[:, 1], points[:, 0]))) <= max_azimuth_deg]


def lidar_fog(points: np.ndarray, severity: int, labels: list[Label], calib: Calibration,
              rng: np.random.Generator, cfg: dict[str, Any], intensity_scale: float = INTENSITY_SCALE) -> np.ndarray:
    """KITTI-C fog. Echoes fade by exp(-2 alpha r); where the fog's own echo is stronger, the
    point moves to the fog. Intensities are scaled to 0..255 for the simulator (it rounds
    them to integers) and back."""
    code = kitti_c_code(cfg)
    code.fog_sim.RNG = rng
    cloud = front_sector(points, cfg["corruptions"]["weather_max_azimuth_deg"]).astype(np.float64)
    cloud[:, 3] *= intensity_scale
    cloud = code.lidar.fog_sim(cloud, severity)
    cloud[:, 3] /= intensity_scale
    return cloud


@lru_cache(maxsize=1)
def snow_model(code_dir: Path, fog_tables: Path) -> Any:
    """LISA snow model (Marshall-Gunn). The first call ever computes Mie tables and caches them."""
    return kitti_c.load(code_dir, fog_tables).lisa.LISA(mode="gunn")


def lidar_snow(points: np.ndarray, severity: int, labels: list[Label], calib: Calibration,
               rng: np.random.Generator, cfg: dict[str, Any], snowflakes: bool = True) -> np.ndarray:
    """KITTI-C snow (LISA Monte Carlo per beam): beams are weakened, lost, or reflected by a
    snowflake. Lost points, which the simulator leaves at the origin, are removed.

    A return is also lost when I exp(-2 alpha r) / r^2 < 0.9 / r_max^2 (r_max = 120 m), which
    removes dark, distant points even in clear air. ``snowflakes=False`` is that control case:
    no particles and alpha = 0."""
    model = snow_model(project_path(cfg, "kitti_c_code"), project_path(cfg, "fog_tables"))
    rate = level(cfg, "snow_rate_mm_h", severity)
    alpha = model.alpha(model.Nd(model.D, rate)) if snowflakes else 0.0
    density = model.density if snowflakes else (lambda rate, diameter: 0.0)
    np.random.seed(int(rng.integers(2**32)))        # LISA draws from numpy's global generator
    beam = kitti_c_code(cfg).lisa.monte_carlo_lisa
    cloud = front_sector(points, cfg["corruptions"]["weather_max_azimuth_deg"]).astype(np.float64)
    out = np.array([beam(*p, rate, False, model.r_min, model.r_max, model.beam_divergence, model.min_diameter,
                         model.refractive_index, model.range_accuracy, alpha, model.signal, density,
                         model.diameters) for p in cloud]).reshape(-1, 6)
    return out[out[:, 4] != 0, :4]


def assign_beams(points: np.ndarray) -> np.ndarray:
    """Beam index 0 (top) .. 63 (bottom): the beam nearest in elevation.

    KITTI stores no ring index, so it is estimated from e = atan2(z, sqrt(x^2 + y^2)). Bin
    limits are halfway between neighbouring beams.
    """
    elevation = np.degrees(np.arctan2(points[:, 2], np.hypot(points[:, 0], points[:, 1])))
    limits = (BEAM_ELEVATIONS_DEG[:-1] + BEAM_ELEVATIONS_DEG[1:]) / 2
    return np.searchsorted(-limits, -elevation)


def scan_order_beams(points: np.ndarray) -> np.ndarray:
    """Beam index from the file order: a new ring starts where the azimuth jumps back by over
    180 degrees. Needs an unmodified scan. Used only to check :func:`assign_beams`."""
    azimuth = np.degrees(np.arctan2(points[:, 1], points[:, 0])) % 360
    return np.cumsum(np.r_[0, np.diff(azimuth) < -180])


def lidar_beam_reduction(points: np.ndarray, severity: int, labels: list[Label], calib: Calibration,
                         rng: np.random.Generator, cfg: dict[str, Any]) -> np.ndarray:
    """Keep every k-th beam, as if a sensor with fewer beams were used."""
    return points[assign_beams(points) % int(level(cfg, "beam_keep_every", severity)) == 0]


def lidar_point_dropout(points: np.ndarray, severity: int, labels: list[Label], calib: Calibration,
                        rng: np.random.Generator, cfg: dict[str, Any]) -> np.ndarray:
    """KITTI-C "density decrease": remove 6, 12, 18, 24 or 30 % of all points at random."""
    np.random.seed(int(rng.integers(2**32)))
    return kitti_c_code(cfg).lidar.density_dec_global(points, severity)


def in_box(points_rect: np.ndarray, label: Label) -> np.ndarray:
    """Mask of rect-frame points inside a labelled 3D box.

    p_obj = R_y(rotation_y)^T (p - location); inside if |x| <= l/2, -h <= y <= 0, |z| <= w/2.
    """
    h, w, l = label.dims_hwl
    c, s = np.cos(label.rotation_y), np.sin(label.rotation_y)
    p = (points_rect - label.location) @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return (np.abs(p[:, 0]) <= l / 2) & (p[:, 1] <= 0) & (p[:, 1] >= -h) & (np.abs(p[:, 2]) <= w / 2)


def lidar_local_dropout(points: np.ndarray, severity: int, labels: list[Label], calib: Calibration,
                        rng: np.random.Generator, cfg: dict[str, Any]) -> np.ndarray:
    """KITTI-C "local density decrease": remove 10 to 50 % of the points inside each labelled
    box. The removal is KITTI-C's; the point-in-box test is replaced by a vectorised one."""
    np.random.seed(int(rng.integers(2**32)))
    density = kitti_c_code(cfg).bbox.density
    for label in labels:
        mask = in_box(calib.velo_to_rect(points[:, :3].astype(np.float64)), label)
        if mask.any():
            points = np.concatenate([points[~mask], density(points[mask], severity)])
    return points


# ---------------------------------------------------------------- camera, BGR uint8 (H, W, 3)

def dense_depth(points: np.ndarray, calib: Calibration, image_hw: tuple[int, int]) -> np.ndarray:
    """Depth map (m): projected LiDAR depths, gaps filled from the nearest pixel with a depth.

    Where several points share a pixel, the closest one counts. The sky has no LiDAR return
    and so takes the depth of the nearest structure, which makes it too clear; no labelled
    object is affected.
    """
    from scipy.ndimage import distance_transform_edt

    h, w = image_hw
    uv, z = calib.velo_to_image(points[:, :3].astype(np.float64))
    with np.errstate(invalid="ignore"):
        keep = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    uv, z = uv[keep].astype(int), z[keep]
    order = np.argsort(-z)                          # far to near: near points overwrite far ones
    depth = np.zeros((h, w))
    depth[uv[order, 1], uv[order, 0]] = z[order]
    rows, cols = distance_transform_edt(depth == 0, return_distances=False, return_indices=True)
    return depth[rows, cols]


def blend_fog(image: np.ndarray, depth: np.ndarray, beta: float, airlight: float) -> np.ndarray:
    """I = J t + A (1 - t) with transmission t = exp(-beta d)."""
    t = np.exp(-beta * depth)[..., None]
    return np.clip(np.rint(image * t + airlight * (1 - t)), 0, 255).astype(np.uint8)


def camera_fog(image: np.ndarray, severity: int, labels: list[Label], calib: Calibration, points: np.ndarray,
               rng: np.random.Generator, cfg: dict[str, Any]) -> np.ndarray:
    """Depth-dependent fog. beta equals the extinction of the LiDAR fog at the same severity,
    so both sensors see the same weather (visibility = ln 20 / beta)."""
    return blend_fog(image, dense_depth(points, calib, image.shape[:2]),
                     level(cfg, "fog_extinction_per_m", severity), cfg["corruptions"]["fog_airlight"])


def camera_low_light(image: np.ndarray, severity: int, labels: list[Label], calib: Calibration, points: np.ndarray,
                     rng: np.random.Generator, cfg: dict[str, Any]) -> np.ndarray:
    """Gamma darkening, then shot and read noise: x = (I/255)^gamma, y = Poisson(K x)/K + N(0, s^2)."""
    photons = level(cfg, "low_light_photons", severity)
    x = (image / 255.0) ** level(cfg, "low_light_gamma", severity)
    y = rng.poisson(photons * x) / photons + rng.normal(0, level(cfg, "low_light_read_noise", severity), x.shape)
    return np.clip(np.rint(255 * y), 0, 255).astype(np.uint8)


def camera_occlusion_patch(image: np.ndarray, severity: int, labels: list[Label], calib: Calibration,
                           points: np.ndarray, rng: np.random.Generator, cfg: dict[str, Any]) -> np.ndarray:
    """One grey rectangle per labelled object, at a random place inside its 2D box, with the
    shape of the box and a share f of its area (sides scaled by sqrt(f))."""
    image, scale = image.copy(), np.sqrt(level(cfg, "occlusion_area", severity))
    for label in labels:
        left, top, right, bottom = label.box2d
        size = np.array([right - left, bottom - top]) * scale
        corner = rng.uniform([left, top], np.array([right, bottom]) - size)
        (u0, v0), (u1, v1) = np.rint(corner).astype(int), np.rint(corner + size).astype(int)
        image[max(v0, 0):v1, max(u0, 0):u1] = cfg["corruptions"]["occlusion_grey"]
    return image


def from_kitti_c(make: Callable[[Any, int, int], Callable[..., np.ndarray]], image: np.ndarray, severity: int,
                 labels: list[Label], calib: Calibration, points: np.ndarray, rng: np.random.Generator,
                 cfg: dict[str, Any]) -> np.ndarray:
    """Apply a KITTI-C image corruption (it expects RGB). ``make(module, severity, seed)``."""
    seed = int(rng.integers(2**31))
    np.random.seed(seed)
    return make(kitti_c_code(cfg).camera, severity, seed)(image=image[..., ::-1].copy())[..., ::-1]


def camera_black(image: np.ndarray, *_: Any) -> np.ndarray:
    """Camera failure: an all-black image. Has no severity levels (severity 0)."""
    return np.zeros_like(image)


LIDAR: dict[str, Callable[..., np.ndarray]] = {
    "fog": lidar_fog, "snow": lidar_snow, "beam_reduction": lidar_beam_reduction,
    "point_dropout": lidar_point_dropout, "local_dropout": lidar_local_dropout}
CAMERA: dict[str, Callable[..., np.ndarray]] = {
    "fog": camera_fog, "low_light": camera_low_light, "occlusion_patch": camera_occlusion_patch,
    "black": camera_black,
    "snow": partial(from_kitti_c, lambda m, s, seed: m.ImageAddSnow(s, seed)),
    "gaussian_noise": partial(from_kitti_c, lambda m, s, seed: m.ImageAddGaussianNoise(s, seed)),
    "motion_blur": partial(from_kitti_c, lambda m, s, seed: m.ImageMotionBlurFrontBack(s))}


# ---------------------------------------------------------------- frames and folders

def corrupt_frame(cfg: dict[str, Any], sensor: str, name: str, severity: int, frame: str) -> np.ndarray:
    """Corrupted point cloud (float32) or image (BGR uint8) of one frame."""
    train = project_path(cfg, "kitti_root") / "training"
    points = load_points(train / "velodyne" / f"{frame}.bin")
    calib = Calibration.from_file(train / "calib" / f"{frame}.txt")
    labels = [x for x in read_labels(train / "label_2" / f"{frame}.txt") if x.cls != "DontCare"]
    rng = np.random.default_rng(frame_seed(cfg, sensor, name, severity, frame))
    if sensor == "lidar":
        return np.ascontiguousarray(LIDAR[name](points, severity, labels, calib, rng, cfg), dtype=np.float32)
    image = cv2.imread(str(train / "image_2" / f"{frame}.png"))
    return np.ascontiguousarray(CAMERA[name](image, severity, labels, calib, points, rng, cfg))


def write_frame(cfg: dict[str, Any], sensor: str, name: str, severity: int, out: Path, frame: str) -> None:
    """Corrupt one frame and save it in KITTI format."""
    cv2.setNumThreads(1)            # one process per core already
    data = corrupt_frame(cfg, sensor, name, severity, frame)
    if sensor == "lidar":
        data.tofile(out / f"{frame}.bin")
    elif not cv2.imwrite(str(out / f"{frame}.png"), data, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        raise OSError(f"could not write {out / frame}.png")


def write_condition(cfg: dict[str, Any], sensor: str, name: str, severity: int, ids: list[str], out: Path) -> None:
    """Write all frames of one condition to ``out``, in parallel."""
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(cfg["corruptions"]["workers"], multiprocessing.get_context("spawn")) as pool:
        list(pool.map(partial(write_frame, cfg, sensor, name, severity, out), ids, chunksize=8))


# ---------------------------------------------------------------- example images

def draw_bev(points: np.ndarray, labels: list[Label], calib: Calibration, forward_m: float = 60.0,
             side_m: float = 20.0, scale: float = 14.0) -> np.ndarray:
    """Bird's-eye view, forward to the right: points (brighter = stronger return), boxes green."""
    image = np.zeros((int(2 * side_m * scale), int(forward_m * scale), 3), np.uint8)

    def to_pixels(xy: np.ndarray) -> np.ndarray:
        return np.stack([xy[:, 0] * scale, (side_m - xy[:, 1]) * scale], axis=1).astype(int)

    for label in labels:
        corners = calib.rect_to_velo(box_corners_rect(label.dims_hwl, label.location, label.rotation_y)[:4])
        cv2.polylines(image, [to_pixels(corners).astype(np.int32)], True, (0, 200, 0), 2)
    shown = points[(points[:, 0] > 0) & (points[:, 0] < forward_m) & (np.abs(points[:, 1]) < side_m)]
    shown = shown[np.argsort(shown[:, 3])]          # strong returns are drawn last
    pixels = to_pixels(shown)
    grey = 60 + 195 * np.clip(shown[:, 3:4] / 0.5, 0, 1)
    image[np.clip(pixels[:, 1], 0, image.shape[0] - 1), np.clip(pixels[:, 0], 0, image.shape[1] - 1)] = grey
    return image


def example_grid(cfg: dict[str, Any], sensor: str, folder: Path, width: int = 620, bar: int = 30) -> np.ndarray:
    """Labelled grid of the saved examples: one row per corruption, one column per severity."""
    def tile(name: str, title: str) -> np.ndarray:
        image = cv2.imread(str(folder / f"{sensor}_{name}.png"))
        image = cv2.resize(image, (width, round(image.shape[0] * width / image.shape[1])), interpolation=cv2.INTER_AREA)
        strip = np.full((bar, width, 3), 255, np.uint8)
        cv2.putText(strip, title, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        return np.vstack([strip, image])

    severities = cfg["corruptions"]["severities"]
    blank = np.full_like(tile("clean", ""), 255)
    rows = [np.hstack([tile("clean", f"{sensor}: clean")] + [blank] * (len(severities) - 1))]
    for name in cfg["corruptions"][sensor]:
        rows.append(np.hstack([tile(f"{name}_s{s}", f"{name.replace('_', ' ')}, severity {s}") for s in severities]))
    return np.vstack(rows)


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--frame", help="frame for the examples (default: the tuning frame with most cars)")
    args = parser.parse_args()
    cfg = load_config(args.config)
    logger = setup_logging(cfg, "corrupt")
    out = project_path(cfg, "figures") / "corruption_examples"
    out.mkdir(parents=True, exist_ok=True)
    train = project_path(cfg, "kitti_root") / "training"
    frame = args.frame or max(read_ids(ROOT / "splits" / "tune_slice.txt"), key=lambda i: sum(
        x.cls == "Car" for x in read_labels(train / "label_2" / f"{i}.txt")))
    calib = Calibration.from_file(train / "calib" / f"{frame}.txt")
    labels = [x for x in read_labels(train / "label_2" / f"{frame}.txt") if x.cls != "DontCare"]

    def save(path: Path, data: np.ndarray, sensor: str) -> None:
        cv2.imwrite(str(path), draw_bev(data, labels, calib) if sensor == "lidar" else data)

    save(out / "lidar_clean.png", load_points(train / "velodyne" / f"{frame}.bin"), "lidar")
    save(out / "camera_clean.png", cv2.imread(str(train / "image_2" / f"{frame}.png")), "camera")
    for sensor in ("lidar", "camera"):
        for name in cfg["corruptions"][sensor]:
            for severity in cfg["corruptions"]["severities"]:
                path = out / f"{sensor}_{name}_s{severity}.png"
                if path.exists() and not args.force:
                    continue
                save(path, corrupt_frame(cfg, sensor, name, severity, frame), sensor)
                logger.info("wrote %s", path.name)
    for sensor in ("lidar", "camera"):
        cv2.imwrite(str(out / f"grid_{sensor}.png"), example_grid(cfg, sensor, out))
    logger.info("wrote the two grids")


if __name__ == "__main__":
    main()
