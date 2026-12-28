# Mariner · Obstacle detection from an unmanned boat

In frame 17815, a buoy stands out against the water. Just behind it, a second obstacle occupies six pixels by ten. Mariner scored it at 15.8%. With the confidence slider at 25%, that obstacle disappears from the display.

How often does that happen on a new trip? **Mariner scored 44.62% mAP50 on four held-out MODD2 sequences.** At 25% confidence it found 46 of 121 obstacles, missed 75 and raised 25 false alarms.

## Try it on a laptop

From a fresh clone, run Docker Compose with Linux containers. The trained graph ships with the repository. The first build downloads dependencies. No host GPU or dataset is needed.

```sh
docker compose up --build
```

Open [Mariner](http://127.0.0.1:8000/). Upload the synthetic [image](samples/marker.jpg) or [clip](samples/marker.mp4) and move the confidence slider. The single marker can produce two boxes. These samples exercise the interface and are excluded from scoring.

```sh
curl -i -F "file=@samples/marker.jpg" "http://127.0.0.1:8000/detect?confidence=0.25"
```

The response contains pixel coordinates and scores. Follow `X-Annotated-URL` for the JPEG. Check readiness at `GET /health` and stop with `docker compose down`.

## Architecture

```mermaid
flowchart LR
  A[Browser] <-->|HTTP · localhost 8000| B[Nginx]
  B -->|Static files| C[HTML · CSS · JavaScript]
  B <-->|API| D[FastAPI worker]
  D --> E[Decode and letterbox]
  E --> F[YOLOv8n · ONNX Runtime CPU]
  F --> G[Filter boxes and restore coordinates]
  G -->|JSON| D
  G --> H[Annotated JPEG or MP4]
  H -->|Temporary link| D
```

The [browser](service/web/app.js) sends a file and threshold through [Nginx](gateway.conf). The [worker](service/app.py) runs the [detector](service/detector.py) once for an image or once per frame for `POST /detect/video`. Clips can run up to 20 seconds. [Annotated downloads](service/media.py) expire after 15 minutes. [API guide](SERVICE.md) · [Deployment](DEPLOYMENT.md)

## Why the score changed on a new trip

The [MODD2 audit](reports/dataset_report.md) found 28 annotation entries without a matching left image. After excluding them, the experiment sampled 504 frames across 28 sequences. Both runs used one obstacle class, 360/72/72 train/validation/test frames, COCO initialization, 18 epochs, seed 42 and validation-based checkpoint selection on an RTX 4060 Laptop GPU.

| Model | Split | mAP50 | ms per frame (CPU) |
|---|---|---:|---:|
| YOLOv8n, PyTorch | B (whole sequences) | **44.62%** | 69.46 |
| YOLOv8n, ONNX Runtime | B (whole sequences) | **44.62%** | 30.11 |
| YOLOv8n, PyTorch | A (random frames) | 60.35% | 59.61 |
| COCO baseline, boat only, no training | B (whole sequences) | 13.14% | 63.76 |

In Split A, 56 of 72 test frames had a training neighbor within three frames. The detector could recognize familiar scenery. **Split B is the better estimate for a new trip** because it holds out entire clips. Locations may still recur, and the test scenes differ, so the 15.72-point gap from unrounded scores cannot all be attributed to leakage.

On an Intel Core i7-13700HX with eight threads and batch size one, [paired measurements](reports/phase5/comparison.md) showed a 2.31× CPU speedup at unchanged mAP50. Timing covers decoded pixels through final boxes, excluding drawing and HTTP. A and COCO use [single-pass timings](reports/results.csv).

## Five failures on held-out water

Left camera, confidence ≥ 0.25, matching IoU ≥ 0.50. The walkthrough shows the frames. The proposed fixes remain untested.

| Sequence and frame | Observation and next test |
|---|---|
| `kope67-00-00004500-00005050` · 4819L | Miss. A 0.55 box surrounds an 8 × 8 px speck too loosely (0.442 IoU). Test overlapping horizon crops. |
| `kope71-01-00017650-00017825` · 17815L | Miss. Glare obscures a 6 × 10 px target behind the buoy. Its 0.158 score falls below threshold. Add backlit examples and tune on validation. |
| `kope75-00-00021500-00022160` · 21667L | Miss. A clipped 54 × 21 px silhouette merges with the left shoreline. Train on partial views and track border recall. |
| `kope81-00-00004330-00004850` · 4372L | False alarm. A red mark scores 0.66 in an empty-labeled frame. Check adjacent frames for a missing label before using it as a negative. |
| `kope81-00-00004330-00004850` · 4550L | Miss. The 0.93 marker dominates the nearby bright spot. Inspect candidates before suppression and test larger crops. |

## AI assistance and sources

OpenAI Codex helped write the data pipeline, split checks, training and evaluation scripts, export, API, frontend, Docker configuration, tests, documentation, scaling estimates and demo script. It ran commands and inspected outputs. Sound generated the demo narration, which was edited for pitch and timing. Training produced the weights.

Checks included label round trips, visual overlays, frame hashes, sequence separation, independent pycocotools scoring, paired CPU benchmarks, browser uploads and [container checks](reports/phase8/README.md). The gateway returned matching boxes and scores on all 72 test frames at two thresholds.

[MODD2](https://data.vicos.si/borja/viamaro/index.html) and the [authors’ filtering code](https://github.com/bborja/modd/blob/master/filter_obstacles.m) informed label conversion. [Ultralytics](https://docs.ultralytics.com/models/yolov8/) supplied the COCO weights and training/export APIs. Scoring follows [COCO conventions](https://cocodataset.org/dataset/detection-eval.htm).

[Split files](manifests) · [Training logs](reports/split_b/results.csv) · [Protocol](reports/protocol.md) · [Reproduce](REPRODUCE.md) · [Scaling answers](SCALING.md)

## Back to the buoy

At 640 pixels wide, an eight-pixel target shrinks to four. That choice kept CPU inference fast, but Mariner found only **23 of 90 small obstacles**. The next test would compare overlapping horizon crops at fixed precision and measure the extra latency. Until then, an empty display cannot tell the operator that the water ahead is clear.
