# Tools, checks and attribution

OpenAI Codex helped implement the data pipeline, split checks, training scripts, evaluation, export, inference service, web UI, Docker setup and tests. It ran commands, inspected visual outputs and drafted documentation, scaling estimates and walkthrough material. The model weights came from actual training. The synthetic marker samples were generated separately and have no role in scoring.

Verification includes seeded box overlays, label round trips, frame hashes and sequence separation, independent pycocotools scoring, paired CPU runs, API comparisons, decoded downloads and browser tests. See [protocol](reports/protocol.md), [export](reports/phase5/comparison.md) and [container checks](reports/phase8/README.md). The five explanations are hypotheses based on visible crops and matching data. Proposed fixes have not been measured.

- Bovcon, Mandeljc, Perš and Kristan, *Stereo obstacle detection for unmanned surface vehicles by IMU-assisted semantic segmentation* (2018). [MODD2](https://data.vicos.si/borja/viamaro/index.html) and the [authors’ filtering code](https://github.com/bborja/modd/blob/master/filter_obstacles.m) informed the annotation conversion.
- [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8/) supplied the pretrained COCO initialization, training and export APIs. [COCO evaluation](https://cocodataset.org/dataset/detection-eval.htm) supplied the reference scoring conventions.
- FastAPI, Uvicorn, NumPy, OpenCV, Pillow, ONNX Runtime, FFmpeg via imageio-ffmpeg and Nginx power the service. See the pinned dependency files. Third-party code and model components retain their respective terms.

