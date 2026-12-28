# Mariner AI · Marine obstacle detection

**44.62% mAP50 on four unseen MODD2 sequences.** At 25% confidence the deployed detector found 46 of 121 obstacles, missed 75 and produced 25 false alarms. It found only 23 of 90 small targets. Use this prototype for review. It cannot establish that the path ahead is clear.

## Start from a fresh clone

In the repository root with Docker Compose and Linux containers, run

```sh
docker compose up --build
```

Open [the workspace](http://127.0.0.1:8000/). Nginx serves the page and proxies the API to a single FastAPI worker. The 12.2 MB Split B graph is included. Initial setup downloads images and packages. No GPU, Python installation or dataset is needed on the host. Try [marker.jpg](samples/marker.jpg) or [marker.mp4](samples/marker.mp4), original synthetic fixtures released for reuse. The example shows one marker and may produce two boxes. It tests the interface only.

```sh
curl -i -F "file=@samples/marker.jpg" "http://127.0.0.1:8000/detect?confidence=0.25"
```

The JSON list uses input-pixel coordinates and scores. Fetch the JPEG via `X-Annotated-URL`. Use `POST /detect/video` for clips up to 20 seconds, per-frame JSON and an annotated MP4 link. Links expire in 15 minutes. Check `GET /health`, run `docker compose exec mariner python smoke.py` or stop with `docker compose down`. [API guide](SERVICE.md) · [Deployment](DEPLOYMENT.md)

## What transfers to another trip?

| Model | Split | mAP50 | ms per frame (CPU) |
|---|---|---:|---:|
| YOLOv8n, PyTorch | B (whole sequences) | **44.62%** | 69.46 |
| YOLOv8n, ONNX Runtime | B (whole sequences) | **44.62%** | 30.11 |
| YOLOv8n, PyTorch | A (random frames) | 60.35% | 59.61 |
| COCO boat only, no training | B (whole sequences) | 13.14% | 63.76 |

Intel Core i7-13700HX, eight threads, batch one, decoded image through boxes. The [paired B benchmark](reports/phase5/comparison.md) measured a 2.31× speedup with no measured AP loss. A and COCO use [single-pass timings](reports/results.csv), where B took 56.91 ms. These exclude decoding, drawing and HTTP. COCO has no dedicated buoy or floating-debris class.

[MODD2](https://data.vicos.si/borja/viamaro/index.html) supplied 504 left-camera frames across 28 sequences. One class covers every annotated obstacle. The [label audit](reports/dataset_report.md) found 28 annotation entries without matching frames. Both runs used the same COCO initialization, 640 px input, 18 epochs, seed 42 and validation checkpoint selection on an RTX 4060 Laptop GPU. Each used 360/72/72 train/validation/test frames.

**Report B to a customer.** In A, 56 of 72 test frames have a training neighbor within three frames. Recognizing familiar shorelines can inflate A. The 15.72-point gap uses unrounded scores and also reflects different test scenes. B holds out clips, though geography may recur. At width 640 an eight-pixel object shrinks to four pixels. That choice keeps inference fast but risks poor localization.

## Five failures on B

Left frames, confidence ≥ 0.25, match IoU ≥ 0.50. The walkthrough shows the annotated images. Dataset frames are excluded from Git.

| Sequence and frame | Observation and next test |
|---|---|
| `kope67-00-00004500-00005050` · 4819L | Miss. A 0.55 box surrounds an 8 × 8 px speck too loosely (0.442 IoU). Test overlapping horizon crops. |
| `kope71-01-00017650-00017825` · 17815L | Miss. Glare obscures a 6 × 10 px target behind the buoy. Its 0.158 score falls below threshold. Add backlit examples and tune on validation. |
| `kope75-00-00021500-00022160` · 21667L | Miss. A clipped 54 × 21 px silhouette merges with the left shoreline. Train on partial views and track border recall. |
| `kope81-00-00004330-00004850` · 4372L | False alarm. A red mark scores 0.66 in an empty-labeled frame. Check adjacent frames for a missing label before using it as a negative. |
| `kope81-00-00004330-00004850` · 4550L | Miss. The 0.93 marker dominates the nearby bright spot. Inspect candidates before suppression and test larger crops. |

[Split files](manifests) · [Training logs](reports/split_b/results.csv) · [Protocol](reports/protocol.md) · [Reproduce](REPRODUCE.md) · [Scaling answers](SCALING.md) · [AI assistance and credits](AI_ASSISTANCE.md)
