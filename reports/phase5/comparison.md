# Split B CPU comparison

**ONNX Runtime reduced mean latency by 56.65% with no measured AP loss.** On this Intel Core i7-13700HX, the paired benchmark processed the same 72 held-out MODD2 frames 2.31 times as fast on average. This result covers the local inference pipeline, excluding image decode, drawing, network and service overhead.

| Metric | PyTorch 2.5.1 | ONNX Runtime 1.25.1 |
|---|---:|---:|
| mAP50 | 44.62% | 44.62% |
| mAP50–95 | 22.93% | 22.93% |
| Precision / recall | 64.79% / 38.02% | 64.79% / 38.02% |
| F1 | 47.92% | 47.92% |
| TP / FP / FN | 46 / 25 / 75 | 46 / 25 / 75 |
| Mean time per frame | 69.46 ms | 30.11 ms |
| Median | 67.19 ms | 29.56 ms |
| 95th percentile | 87.67 ms | 33.73 ms |
| Mean preprocessing | 4.16 ms | 4.06 ms |
| Mean model execution | 64.30 ms | 24.88 ms |
| Mean postprocessing | 1.00 ms | 1.16 ms |
| Frames/s from mean time | 14.40 | 33.22 |

### Accuracy and agreement

All 72 input hashes and their order matched the [Split B manifest](../../manifests/split_b_test.csv). There were 121 ground-truth objects across four unseen sequences. Accuracy uses one prediction set per runtime. Repeated runs returned identical detections within each runtime. Both sets independently matched pycocotools for AP50 and AP50–95 and reproduced [Phase 4 metrics](../results.csv).

At confidence 0.25, one-to-one maximum-IoU assignment paired all 71 output detections. Minimum pair IoU was 0.999965. The largest coordinate difference was 0.000123 native pixels or less, and the largest confidence difference was under 0.000005. Even at the 0.001 AP floor all 883 detections paired. Raw FP32 tensors differed slightly, with a maximum absolute coordinate difference of 0.00626 input pixels before suppression. This establishes parity on the measured sample only. The model still missed 75 obstacles at the operating point.

### Timing method

The paired test uses batch one and eight intra-op threads per runtime, with one inter-op thread and OpenCV set to one thread. ONNX used only CPUExecutionProvider, sequential execution and disabled intra-op spinning. The PyTorch network was fused and evaluated in inference mode. Both used identical preprocessing and shared PyTorch/torchvision postprocessing. A standalone service using a different NMS implementation needs a separate comparison.

Four passes per runtime, each with five warm-ups then 72 timed images, alternate the order PT/ORT, ORT/PT, PT/ORT, ORT/PT. Total measured frames per runtime were 288. Mean pass times in ms were 70.21, 74.61, 64.95, 68.05 for PyTorch and 31.19, 29.89, 29.08, 30.26 for ONNX. ONNX was faster in every pass.

The earlier 56.91 ms PyTorch result was a single Ultralytics predict pass. Phase 5 directly benchmarks both engines with a common wrapper, repeated passes and different machine load conditions. The timing difference between sessions cannot be attributed to one specific cause. Only the fresh paired timings enter the speedup calculation.

### Graph contract

The [export record](export.json) pins SHA-256 hashes for the selected checkpoint and graph. The local file is `runs/split_b/weights/best.onnx` (12,238,414 bytes). ONNX full validation passed. Opset 17, FP32, fixed batch one, no graph simplification or embedded NMS.

- **Input** `images` has shape [1, 3, 640, 640]. Center-letterbox the BGR image to a square with padding 114, convert to RGB, transpose to NCHW and divide by 255.
- **Output** `output0` has shape [1, 5, 8400]. Channels are center x, center y, width, height and the class 0 obstacle score. Coordinates are in letterboxed pixels. There is no separate objectness channel.
- Filter at 0.001 for AP, use NMS IoU 0.70, keep at most 100 detections and restore native xyxy coordinates. For the fixed operating point use confidence ≥ 0.25. Match to ground truth at IoU ≥ 0.50.

[Results](results.csv) · [Frame timings](timings.csv) · [Output agreement](summary.json) · [Settings](settings.json) · [Reproduction](../../REPRODUCE.md)

