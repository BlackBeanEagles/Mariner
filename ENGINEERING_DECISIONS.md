# Engineering decisions

| Decision | Reason | Cost and check |
|---|---|---|
| Rectified MODD2 left camera | The revised brief permits MODD2. Match by sequence and frame. | 18 images per clip weight short clips heavily. Inspect the [coverage audit](reports/dataset_report.md). |
| 640 square YOLOv8n | Retain COCO initialization and keep training short. | A small target loses half its linear size. Track recall by [area](reports/split_b/size.csv). |
| Report whole-sequence B | Near neighbors in A share water and skyline. | Four held-out clips give a noisy transfer estimate. See [per-clip AP](reports/split_b/sequence.csv). |
| FP32 CPU ONNX | 30.11 ms mean versus 69.46 ms paired PyTorch. | Fixed batch and shape require the same letterboxing and NMS as evaluation. |
| Nginx plus one worker | One origin, bounded concurrency and simple temporary links. | Simultaneous uploads receive HTTP 429. Horizontal scaling needs routing or shared storage. |
| Silent H.264 output | Easy browser playback, bounded frame buffering. | Audio is dropped. Output uses the reported average frame rate. |

