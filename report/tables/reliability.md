| Model | D-ECE | after temperature | after Platt | AUROC | Silent misses | at 3D IoU 0.5 |
|:----------------------|--------:|-------------:|--------:|--------:|---------:|--------:|
| PointPillars (LiDAR) | 0.139 | 0.120 | 0.012 | 0.962 | 12 / 68 | 0 / 68 |
| YOLOv8s (camera) | 0.094 | 0.039 | 0.037 | 0.964 | 4 / 68 | – |
| Late fusion | 0.206 | 0.217 | 0.021 | 0.964 | 12 / 68 | 0 / 68 |

Table: Table 5: Reliability on clean data. Silent misses count cars in the safety zone.
