# Reproduce the controlled experiments

Run commands at the project root on Windows with Python 3.12. Use a fresh clone or a new workspace. Training refuses to overwrite an existing run. The local output directory already has the trained weights. Use the evaluation-only steps to keep them.

## Environment

Create a virtual environment, then select it as the active Python. Install the CUDA wheels before the other requirements.

```powershell
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
curl.exe -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt -o yolov8n.pt
Get-FileHash yolov8n.pt
python -m src.runtime
```

Expected pretrained SHA-256 is f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36. The machine used OpenCV 4.12.0.88 with NumPy 1.26.4. The requirements use 4.11.0.86 for fresh installs due to dependency constraints. The training environment was pre-existing. Version and GPU variations can change results.

## Collect and review

```powershell
python -m src.fetch
python -m src.sample
python -m src.audit
```

inspect.cmd runs this stage. The [official MODD2 release](https://data.vicos.si/borja/viamaro/index.html) supplies rectified annotations and a rectified ZIP of stereo frames. Only the central directory and selected JPEG members of the latter are fetched. The local video ZIP tail is an index, not an extractable archive. Fetch checks established byte ranges and fails if the publisher changes file size. See reports/dataset_report.md. Review the yellow annotation grids, corrections.csv and unmatched rows in annotation_index.csv before conversion. Use src.audit for real MODD2 data. Earlier v1 and synthetic format tools do not implement the rectified layout.

## Prepare and train

```powershell
python -m src.prepare
python -m src.check
python -m unittest discover -s tests -v
python -m src.benchmark coco_baseline
python -m src.train pilot
python -m src.train split_b
python -m src.train split_a
```

The first command regenerates paths for this computer. Inspect reports/yolo.jpg after the loader check. The baseline and both test runs use frozen inference settings. The pilot uses B training and validation only, for three epochs. Check decreasing losses and runtime before launching full training. Each fresh training process uses the same original COCO weights and configs/training.yaml. Validation fitness selects best.pt. Epoch logs and arguments are retained under runs. Ignore absolute paths in archived arguments when moving machines.

## Evaluate existing weights

```powershell
python -m src.benchmark split_b
python -m src.benchmark split_a
python -m src.evaluate
python -m src.crosscheck
python -m src.gallery split_b
python -m src.gallery coco_baseline
python -m src.evidence
python -m src.diagnostics
python -m src.review
```

The benchmark writes new timings and detections. To audit the saved predictions without rerunning inference use only src.evaluate and src.crosscheck. Gallery rendering requires processed JPEGs. The written captions apply to the saved runs, and should be reviewed if retraining changes the errors.

The three experiments share FP32 PyTorch inference with square letterboxing to 640, BGR to RGB conversion and division by 255. The prediction output uses native xyxy pixels. CPU timings include Python call overhead and converting detections into lists, excluding decoding, visualization and disk I/O. For future ONNX comparison reuse manifests/split_b_test.csv in order, reports/split_b/inference.json, and the exact best checkpoint fingerprint in reports/checkpoint_hashes.json.

The repository includes the verified Split B ONNX graph and original synthetic examples. Training checkpoints, dataset frames and diagnostic overlays stay local. The notebooks are optional viewers. All measured results originate from scripts.

## Phase 5 · Split B ONNX export and paired CPU comparison

Use the pinned dependencies in requirements.txt and the same trained best.pt. Source and test image hashes must match the recorded evidence. Back up any existing graph and Phase 5 evidence before rerunning if you need the previous timings. Run from the project root.

```powershell
python -m src.export_b
python -m src.compare_b
python -m src.compare_metrics
python -m unittest discover -s tests -v
```

The first command exports and validates the selected model. The second runs CPU-only measurements and writes predictions. The third rescores saved predictions and cross-checks pycocotools. With a source-only clone, run the third step alone to audit saved outputs. The [report](reports/phase5/comparison.md) describes the original measurement. Timing is machine dependent. Export metadata can change the graph hash on re-export.
