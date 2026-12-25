| Condition | Fused 3D AP | Gain over LiDAR | 95 % interval | Match rate |
|:-------------------|--------:|--------:|----------------:|--------:|
| clean | 78.95 | +0.24 | −0.56 to +0.56 | 79 % |
| fog 5 | 74.56 | +0.40 | −0.72 to +1.13 | 48 % |
| snow 5 | 34.75 | −1.72 | −2.38 to −0.68 | 78 % |
| fewer beams 5 | 35.14 | +1.83 | +0.30 to +2.50 | 74 % |
| point dropout 5 | 75.13 | +0.02 | −0.40 to +1.16 | 81 % |
| local dropout 5 | 70.24 | +0.28 | −0.19 to +1.39 | 79 % |
| low light 5 | 77.94 | −0.77 | −1.29 to −0.19 | 57 % |
| noise 5 | 78.80 | +0.09 | −0.11 to +0.26 | 14 % |
| motion blur 5 | 77.69 | −1.02 | −1.98 to −0.38 | 69 % |
| occlusion 5 | 76.49 | −2.22 | −3.15 to −1.41 | 53 % |
| calib. error 0.5° | 78.87 | +0.16 | −0.72 to +0.52 | 75 % |
| calib. error 1.0° | 78.13 | −0.58 | −1.43 to −0.26 | 59 % |
| calib. error 2.0° | 75.73 | −2.98 | −4.04 to −2.18 | 37 % |
| camera black | 78.71 | – | – | 0 % |

Table: Table 4: Late fusion at the highest severity, with calibration errors and with a black camera. The interval comes from 200 bootstrap resamples of the frames; it was not computed for the black camera.
