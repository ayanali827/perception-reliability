# Corruptions

Eleven corruptions, each at severities 1, 3 and 5 of a 1 to 5 scale. Code: `src/corrupt.py`.
"KITTI-C" is the code of Dong et al., CVPR 2023 (reference 1), used unmodified through the adapter
`src/kitti_c.py`. Examples: `figures/corruption_examples/grid_lidar.png` and `grid_camera.png`.

Each frame has its own random seed, so results do not depend on order or number of processes.

## LiDAR

| Name | Source | Model | Severity 1 / 3 / 5 |
|---|---|---|---|
| fog | KITTI-C | Intensity × exp(−2αr); if the fog's own echo is stronger, the point moves to the fog (about 4.7 m) | α = 0.005 / 0.02 / 0.06 per m (visibility ln 20/α = 599 / 150 / 50 m) |
| snow | KITTI-C (LISA) | Monte Carlo per beam: weakened, lost, or reflected by a snowflake | 0.20 / 1.5625 / 7.29 mm/h water equivalent |
| beam_reduction | own | Keep every k-th of 64 beams | k = 2 / 4 / 8 (32 / 16 / 8 beams) |
| point_dropout | KITTI-C "density decrease" | Remove random points | 6 / 18 / 30 % |
| local_dropout | KITTI-C "local density decrease" | Remove random points inside each labelled box | 10 / 30 / 50 % |

**Fog, intensity range.** The simulator rounds intensities to integers, as for 8-bit data. KITTI
stores 0 to 1, and KITTI-C passes these values directly, so almost every intensity is rounded to 0 or 1.
I scale to 0..255 before the simulation and back afterwards. Both variants are compared on the tuning
slice in `results/tune/pointpillars/corruption_choices.json`. My fog results are therefore not directly
comparable with those published for KITTI-C. As in KITTI-C, the backscatter coefficient does not change
with severity; only the extinction does.

**Fog, lookup tables.** KITTI-C does not ship the simulator's integral tables. They come from the
simulator's original repository (see `setup/INSTALL.md`). I recomputed the integral independently at
r = 5, 20 and 60 m for all five α; the values agree to better than 0.01 %.

**Snow, detection limit.** The simulator drops a return when I·exp(−2αr)/r² < 0.9/r_max² with
r_max = 120 m. Many dark, distant KITTI points fail this test even without snow. A control run with no
snowflakes (`snow_simulator_without_snow` in the same JSON) lowers the AP about as much as the snow
conditions do. The LiDAR snow results therefore mainly show a reduced sensor range, and they
barely depend on severity.

**Beam reduction.** KITTI has no ring index, so each point is assigned to the beam nearest in elevation,
atan2(z, √(x² + y²)). The beam elevations were measured on the tuning slice. The nominal values of the
sensor are about 0.6° off in the velodyne frame. Neighbouring beams overlap in elevation, so the
assignment is approximate. Assigning beams from the scan order of the files instead gives similar
results (same JSON).

**Weather field of view.** Fog and snow are simulated only within ±50° of the driving direction. The detector
discards points outside the camera image anyway.

## Camera

| Name | Source | Model | Severity 1 / 3 / 5 |
|---|---|---|---|
| fog | own | I = J·t + A·(1−t), t = exp(−βd), A = 200 | β = 0.005 / 0.02 / 0.06 per m, as for the LiDAR |
| snow | KITTI-C | Snow layer, greyer and darker image | KITTI-C severity |
| low_light | own | x = (I/255)^γ; Poisson(Kx)/K + N(0, σ²) | γ = 1.5 / 2.5 / 3.5; K = 400 / 100 / 25 photons; σ = 0.005 / 0.015 / 0.03 |
| gaussian_noise | KITTI-C | Additive Gaussian noise | KITTI-C severity |
| motion_blur | KITTI-C (front/back, as KITTI-C uses for KITTI) | Average of zoomed copies | zoom up to 2 / 6 / 10 % |
| occlusion_patch | own | One grey rectangle per labelled object, random position inside its 2D box | 10 / 30 / 50 % of the box area |

**Fog depth.** d is the projected LiDAR depth; gaps take the value of the nearest pixel with a depth.
The sky has no LiDAR return and takes the depth of the nearest structure, so it looks too clear, and
visible edges appear there. The LiDAR and camera use the same extinction, so both see the same weather.

## Limits
- These are simulations; real weather also changes road, traffic and sensor surfaces.
- `local_dropout` and `occlusion_patch` use the ground-truth boxes to place the damage. This makes them
  targeted stress tests, not natural conditions. The detectors never see the labels.
- The severities of different corruptions are not comparable with each other.
