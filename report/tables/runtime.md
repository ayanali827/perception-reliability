| Pipeline | Mean (ms) | p50 (ms) | p95 (ms) | Slowest (ms) | FPS | GPU memory (MB) | Parameters (M) |
|:---------------|--------:|--------:|--------:|---------:|--------:|--------:|------------:|
| PointPillars | 32.2 | 31.3 | 39.2 | 48.3 | 31.1 | 292 | 4.8 |
| YOLOv8s | 10.1 | 10.0 | 11.3 | 14.9 | 99.5 | 217 | 11.2 |
| Full pipeline | 46.6 | 45.0 | 62.7 | 70.6 | 21.4 | 360 | 16.0 |

Table: Table 6: Latency and peak allocated GPU memory, 200 frames, batch size 1.
