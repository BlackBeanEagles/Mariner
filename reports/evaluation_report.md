# How well does the detector transfer to new marine video?

**Use 44.62% mAP50 as the estimate for unseen MODD2 clips.** The sequence model gains 31.49 percentage points over the frozen boat detector on identical frames. At the fixed operating point, it misses 75 of 121 obstacles. This limits its usefulness for independent navigation.

[Open the local visual review](review.html) · [Experiment protocol](protocol.md) · [Data audit](dataset_report.md) · [Detailed results](results.csv)

## Held-out detection

| Experiment | mAP50 | mAP50–95 | Precision | Recall | F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **B · unseen** | **44.62%** | 22.93% | 64.79% | 38.02% | 47.92% | 46 | 25 | 75 |
| A · random | 60.35% | 34.96% | 79.55% | 53.85% | 64.22% | 70 | 18 | 60 |
| COCO on B | 13.14% | 8.87% | 83.33% | 8.26% | 15.04% | 10 | 2 | 111 |

All three sets of raw predictions independently reproduce both AP values with pycocotools 2.0.11. AP integrates across scores. Counts use confidence ≥ 0.25 and match IoU ≥ 0.50. Each test set has 72 images. B has 121 boxes and A has 130.

![Detection comparison](visualizations/comparison.png)

## Why the gap matters

A exceeds B by **15.72 percentage points**, computed before rounding. In A, 56 of 72 test frames have a training neighbor within three frames. Their median mean absolute grayscale difference is 9.64 on a 0–255 scale. The [paired views](visualizations/neighbors.jpg) show recurring shorelines and similar camera tilt. Repetition can help the model recognize scene-specific patterns. B enforces zero same-sequence neighbors.

The gap cannot be attributed entirely to temporal similarity. B has 20 empty images compared with 16 in A. Median test-box area is 202 versus 219 px², and the mean grayscale contrast is 74.92 versus 71.57. The B validation median is 668 px², much larger than the B test median. This difference is consistent with optimistic validation results. The four clips have unequal difficulty and each contains correlated triplets. A different sequence allocation could change the gap. See [distribution measurements](distribution.csv) and [area curves](visualizations/areas.png).

| B sequence | AP50 | Found / labeled | False positives |
|---|---:|---:|---:|
| kope67-00-00004500-00005050 | 28.49% | 14 / 57 | 14 |
| kope71-01-00017650-00017825 | 67.23% | 23 / 36 | 5 |
| kope75-00-00021500-00022160 | 47.03% | 3 / 16 | 1 |
| kope81-00-00004330-00004850 | 50.50% | 6 / 12 | 5 |

The first clip alone accounts for 43 of 75 misses. Many targets in this clip are specks on a hazy horizon. In contrast, the kope71 approach includes a prominent foreground marker.

## Where the models fail

| Run | Recall below 1,024 px² | Recall at or above 1,024 px² |
|---|---:|---:|
| B | 23/90 (25.56%) | 23/31 (74.19%) |
| A | 35/93 (37.63%) | 35/37 (94.59%) |
| COCO | 0/90 (0%) | 10/31 (32.26%) |

Small targets account for 67 of B’s 75 misses. The projected size at the cutoff is about 16 × 16 input pixels for a square. The derived sea-edge groups show recall of 28/99 for crossing boxes and 18/22 below the edge. Size, contrast and position vary together. Box size alone does not measure distance.

COCO boat-only detections miss the prominent buoy in kope71 frame 17809 as well as all small targets at the fixed cutoff. The boat category does not represent all hazards. Its high precision comes from just 12 retained predictions.

B’s median confidence is 0.786 for true positives and 0.433 for false positives. Of 75 misses, 26 had a qualifying overlap at some retained score below the 0.25 cutoff and 19 overlapped a detection at the operating point. These diagnostics can overlap. Lowering the threshold needs a validation study of false alarms. No threshold was changed after scoring.

### Five inspected failures

1. **kope67-00-00004500-00005050, frame 4819L · FN** — The 8.3 × 8.4 px target is a dark speck. A 0.55 prediction surrounds it too loosely, reaching only 0.442 IoU. At 640 input width the target spans roughly four pixels. Test overlapping horizon crops and compare localization at fixed precision.

2. **kope71-01-00017650-00017825, frame 17815L · FN** — The foreground buoy is detected at 0.82. The 6 × 10 px target behind it sits against a bright waterline. A matching candidate scored 0.158, below 0.25. Add backlit examples and measure the false-positive cost of a lower cutoff on validation only.

3. **kope75-00-00021500-00022160, frame 21667L · FN** — The 54 × 21 px box touches the left edge. Its low profile merges with the distant shoreline. No retained prediction overlaps it. Train with partially visible examples and audit the border subset separately.

4. **kope81-00-00004330-00004850, frame 4372L · FP** — A 0.66 prediction covers a reddish mark at the waterline in an empty-labeled frame. It counts as a false positive. The crop alone cannot establish whether the mark is a real obstacle. Review adjacent frames before treating it as a hard negative.

5. **kope81-00-00004330-00004850, frame 4550L · FN** — The large green marker is detected at 0.93. The smaller bright spot immediately to its left has no separate match. Its proximity and size may make it blend into the marker. Inspect the pre-NMS candidates and test higher-resolution crops before changing suppression.

## CPU latency and memory

| Run | Mean ms | Median ms | P95 ms | Pre ms | Model ms | Post ms | Sampled peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| B | 56.91 | 56.75 | 60.16 | 2.75 | 51.78 | 1.95 | 526 |
| A | 59.61 | 57.24 | 78.65 | 2.84 | 54.32 | 2.02 | 526 |
| COCO | 63.76 | 61.96 | 73.69 | 2.83 | 54.78 | 5.67 | 531 |

The Intel Core i7-13700HX ran PyTorch on CPU with eight effective threads, batch one, five warm-ups and 72 timed frames per run. Total latency includes wrapper and conversion overhead. No disk or video decoding is included. The small differences between runs of the same architecture may reflect transient load or NMS cost. No 8 GB memory limit was imposed.

## Training and next experiment

Both models initialized from the same [pretrained hash](experiment_registry.csv). The 18th epoch had the best validation mAP50–95 in both runs. B reached 44.61% on validation by Ultralytics scoring and A reached 41.03%. These are selection metrics. The first table exclusively reports independently scored CPU test predictions. [B logs](split_b/results.csv) · [A logs](split_a/results.csv) · [Checkpoint hashes](checkpoint_hashes.json).

Next, compare a higher input resolution against 640 on validation with the same seed, recording small-target recall and CPU latency. Confirm any improvement on newly held-out clips to avoid repeatedly optimizing against the reviewed failures. Exports and application work are outside this phase.
