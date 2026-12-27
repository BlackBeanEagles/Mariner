# MARINER AI • Marine obstacle detection

## Run with Docker

Extract MARINER-Docker.zip and run **start-docker.cmd** on Windows, or use the commands below in the extracted directory. A source checkout needs the verified model at `runs/split_b/weights/best.onnx`.

```sh
docker compose up --build -d --wait
docker compose exec -T mariner python smoke.py
```

Open [Mariner AI](http://127.0.0.1:8000/). Stop it with `docker compose down`. See [deployment and verification](DEPLOYMENT.md) for port configuration, private server access and rollback. Recreate the private build ZIP with `python package_docker.py`.

## Local detection workspace

Run **start-service.cmd** on Windows, or install requirements-service.txt and run `python -m service`. Open [Mariner AI](http://127.0.0.1:8000/) to upload an image or video, adjust confidence, compare previews and download annotated media and JSON. The [API docs](http://127.0.0.1:8000/docs) remain available. The model runs on CPU without Torch. [Service guide](SERVICE.md) · [HTTP verification](reports/phase6/verification.json)

```powershell
curl.exe http://127.0.0.1:8000/health
curl.exe -i -F "file=@photo.jpg" "http://127.0.0.1:8000/detect?confidence=0.25"
curl.exe -F "file=@clip.mp4" http://127.0.0.1:8000/detect/video
```

The image response is a list of boxes with a temporary JPEG link in X-Annotated-URL. The video response includes every frame's boxes and an annotated MP4 link. Clips can run up to 20 seconds. Temporary URLs expire after 15 minutes. See SERVICE.md for first-run model placement.

## Experiment results

 We used [MODD2](https://data.vicos.si/borja/viamaro/index.html) from ViCoS under the updated RSKD CV-1 instructions. The experiment uses 504 rectified left-camera frames from all 28 sequences. Class 0 covers every labeled obstacle.

| Model | Split | mAP50 | CPU ms/frame |
|---|---|---:|---:|
| YOLOv8n · PyTorch | **B · unseen sequences** | **44.62%** | **69.46** |
| YOLOv8n · ONNX Runtime | B · unseen sequences | 44.62% | 30.11 |
| YOLOv8n | A · random frames | 60.35% | 59.61 |
| COCO boat only | B · unseen sequences | 13.14% | 63.76 |

Measured on an Intel Core i7-13700HX. The paired Phase 5 benchmark shows a **2.31× speedup** with ONNX Runtime. A and COCO timings are from Phase 4, where the single-pass PyTorch B timing was 56.91 ms. See the [comparison and graph contract](reports/phase5/comparison.md) for timing differences. Split B is the estimate to report for new clips. With a confidence cutoff of 0.25, it found only 46 of 121 test obstacles. Treat it as an experimental detector. The main risk is missing small objects near the horizon.

[Evaluation](reports/evaluation_report.md) · [Local visual review](reports/review.html) · [Reproduction commands](REPRODUCE.md) · [Manifests](manifests) · [Progress](IMPLEMENTATION_PROGRESS.md)

The selected local checkpoint is `runs/split_b/weights/best.pt`. Both 18-epoch runs used the same YOLOv8n initialization and settings. Training took under four minutes per run on an RTX 4060 Laptop GPU. CPU timing covers a decoded image through output boxes. The exported FP32 model is `runs/split_b/weights/best.onnx`. Application and deployment work remain separate.

## Five Split B failures

These examples use original sequence and frame identifiers. Full-resolution images are excluded from Git. The local review includes the annotated scenes and detail crops.

1. **kope67-00-00004500-00005050, frame 4819L · FN** — The 8.3 × 8.4 px target is a dark speck. A 0.55 prediction surrounds it too loosely, reaching only 0.442 IoU. At 640 input width the target spans roughly four pixels. Test overlapping horizon crops and compare localization at fixed precision.

2. **kope71-01-00017650-00017825, frame 17815L · FN** — The foreground buoy is detected at 0.82. The 6 × 10 px target behind it sits against a bright waterline. A matching candidate scored 0.158, below 0.25. Add backlit examples and measure the false-positive cost of a lower cutoff on validation only.

3. **kope75-00-00021500-00022160, frame 21667L · FN** — The 54 × 21 px box touches the left edge. Its low profile merges with the distant shoreline. No retained prediction overlaps it. Train with partially visible examples and audit the border subset separately.

4. **kope81-00-00004330-00004850, frame 4372L · FP** — A 0.66 prediction covers a reddish mark at the waterline in an empty-labeled frame. It counts as a false positive. The crop alone cannot establish whether the mark is a real obstacle. Review adjacent frames before treating it as a hard negative.

5. **kope81-00-00004330-00004850, frame 4550L · FN** — The large green marker is detected at 0.93. The smaller bright spot immediately to its left has no separate match. Its proximity and size may make it blend into the marker. Inspect the pre-NMS candidates and test higher-resolution crops before changing suppression.

## Reuse and attribution

The data and annotation conventions come from Bovcon, Mandeljc, Perš and Kristan, *Stereo obstacle detection for unmanned surface vehicles by IMU-assisted semantic segmentation*, Robotics and Autonomous Systems (2018). See the [lab’s MATLAB implementation](https://github.com/bborja/modd) and [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8/). Codex implemented the scripts, ran the experiments and generated the analysis. The verification record includes visual overlays, round-trip checks, sequence checks and a separate pycocotools comparison.
