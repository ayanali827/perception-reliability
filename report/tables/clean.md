| Model | Match rule | AP R40 | Recall | FP / frame |
|:----------------------|-------------:|--------:|--------:|--------:|
| PointPillars (LiDAR) | 3D, IoU 0.7 | 78.71 | 0.73 | 1.72 |
| YOLOv8s (camera) | 2D, IoU 0.5 | 89.43 | 0.89 | 1.19 |
| Late fusion | 3D, IoU 0.7 | 78.95 | 0.74 | 1.97 |

Table: Table 3: Car results on clean data (500 frames). AP is for the moderate level. Recall and false positives (FP) use the score threshold 0.3 and count every labelled car.
