# MARINER AI • CV-1 implementation record

26 December 2026. Active copy is in the Codex outputs folder. Older Desktop copy remains unchanged.

| Task | Status | Execution and evidence |
|---|---|---|
| Runtime | COMPLETED | python -m src.runtime confirmed CUDA 12.1, PyTorch 2.5.1 and RTX 4060 Laptop GPU. Created .yolo/Ultralytics inside the project after the default fallback denied writes. |
| Acquisition | COMPLETED | Original MODD timed out. RSKD permitted MODD2. Earlier network restrictions were lifted for this run. The raw video transfer was too slow and stopped. python -m src.fetch retrieved matching rectified annotations and central directory. Expanded the ZIP tail after the first 2.2 MB missed part of the directory. python -m src.sample downloaded selected left JPEGs by range and validated CRC. Cached replay matched 504 SHA-256 values. |
| Audit | COMPLETED | python -m src.audit indexed 11,703 label files, matched 11,675 image IDs and decoded 504 selected images. Reviewed both grids. See reports/dataset_report.md. The real release stores XYWH, so the previous provisional raw-data parser was superseded. |
| Preparation | COMPLETED | python -m src.prepare and python -m src.check validated 816 boxes and six Ultralytics loaders. Verified YOLO preview and manifests. python -m unittest discover -s tests -v passed 14 tests after adding an exact-threshold test. |
| Baseline | COMPLETED | python -m src.benchmark coco_baseline plus src.evaluate.analyse measured 72 CPU predictions. Frozen class 8 matched 10 boxes at confidence 0.25. |
| Pilot | COMPLETED | python -m src.train pilot took 42.49 s. Box loss 1.83 to 1.42 in three epochs. No OOM. Estimated four minutes per full run. |
| Full training | COMPLETED | python -m src.train split_b then split_a. Separate processes, identical base weights. B took 214.75 s and A took 216.18 s. Epoch 18 selected for both. |
| Evaluation | COMPLETED | python -m src.benchmark split_b and split_a, then src.evaluate and src.crosscheck. B 44.62%, A 60.35%, baseline 13.14% mAP50. Both AP metrics matched pycocotools on every run. |

Additional checks completed with python -m src.evidence, src.diagnostics, src.gallery split_b and src.review. Compared saved configurations, weights, prediction IDs, and SHA-256 values. Verified five captioned examples in the local review. All four notebooks passed nbformat validation. The optional COCO package was installed under the scratch workspace for this independent check.

All training console logs remain in data/*.log locally. Versioned training CSVs and configuration snapshots are collected by src.evidence. No deployment work or public uploads.

## Phase 5 · COMPLETED

Verified the Phase 4 source hash. ONNX Runtime 1.25.1 was installed. ONNX 1.17.0 was added to the scratch Python path alongside pycocotools. Ran python -m src.export_b, src.compare_b and src.compare_metrics. The fixed FP32 opset 17 graph passed full ONNX checks. Four alternating passes gave mean latencies of 69.46 ms PyTorch and 30.11 ms ONNX Runtime. Both outputs matched COCO scoring at 44.62% AP50 and 22.93% AP50–95. All 71 operating-point detections paired. The 17-test suite and Ruff checks passed. See reports/phase5 for predictions, per-frame times, settings, hashes and the comparison. No API, UI or Docker changes.

## Phase 6 · COMPLETED

Implemented GET /health, POST /detect, POST /detect/video and expiring GET /artifacts/{name} in service/. The local launcher runs a single CPU worker. The annotated MP4 uses bundled FFmpeg and constant-rate output without audio. No UI or deployment stack changes.

Ran a live Uvicorn HTTP comparison on loopback, using the same session for server and client after separate sandbox processes could not connect. The 72 checked image hashes and both score thresholds yielded exact agreement with Phase 5 on 71 and 883 detections respectively. Decoded all six frames of a real test clip and matched all ten detections to independent frame requests. See reports/phase6/verification.json and image_parity.csv.

Fresh PyPI installation stalled. The PyAV attempt was replaced with imageio-ffmpeg. Isolated local testing discovered a Windows OpenCV DLL mismatch. Matched the decoder to the actual loaded OpenCV 5.0.0 and added startup readiness checks. Extracted MARINER-CPU-Service.zip and ran its 9 tests under Python -S with just service and test libraries available, confirming torch was undiscoverable. All passed, including exact 20-second acceptance, 21-second rejection, bad graph, invalid uploads, busy response and temporary media expiry. Ruff checks passed. A separate clean installation with the pinned OpenCV 4.11 headless wheel remains unverified.

## Phase 7 — Local web workspace

FastAPI serves the interface at / and the bundled assets at /ui. The workspace supports uploads, confidence adjustment, original and annotated media, frame inspection, box and JSON views and local downloads. Run start-service.cmd and open http://127.0.0.1:8000/.

All 27 project tests passed. Chrome with the live CPU service passed the image and video flow in tests/browser_flow.py, including threshold changes, preview switching, video seeking, downloads, invalid files and mobile width. Ruff and Node syntax checks passed.

Verified the Split B ONNX SHA-256 and the MARINER-Web.zip archive integrity. All 10 service tests passed from the extracted archive using Python -S and isolated local libraries without PyTorch. The Phase 6 caveat about fresh PyPI installation still applies. Dataset frames and browser test captures stay out of the distribution.

## Phase 8 — Docker packaging

Created the Linux AMD64 Dockerfile, restricted build context, CPU-only Compose service, Windows launcher, HTTP smoke test, private packaging script and deployment guide. The service binds to host loopback by default. The ZIP contains the verified ONNX model and no dataset frames. SHA-256 of MARINER-Docker.zip is c9bd4dfeb040cd2ef7f3b0365d93b20e482153aea14a1bfe8d81840e013bfad0.

Compose rendered the default and alternate port configurations. Pip resolved 22 packages in a binary-only Python 3.12 Linux x86-64 dry run. The versions are recorded in constraints-linux.txt. Ruff and 27 project tests passed. The extracted ZIP passed 10 service tests and smoke.py against a live local Uvicorn worker with isolated Windows dependencies.

Container verification remains pending. Docker Desktop started, but docker compose build was denied access to the Linux engine named pipe in this sandbox. No image build, Linux runtime test, push or public deployment was completed. The launcher builds, waits for readiness and runs smoke.py in the container on a Docker-enabled host.

### Phase 8 verification completed on 28 December 2026

The updated launcher ran in the Windows desktop session with Docker access. The container built and passed its readiness and smoke checks. Host Chrome and API verification ran against the published port. See [Docker verification](reports/phase8/README.md). Direct sandbox pipe access remains restricted. The verified build package MARINER-Docker.zip now includes the verification evidence and has SHA-256 7eea03c3010e23e2467c939964111211b909ad71ff984afdd28a46d0cb1f65d8.

## Phase 9 — Submission review

The revised CV-1 brief permits MODD2. The public tree includes only synthetic input media, two metric plots, the CPU graph, source and experiment records. The five held-out errors are cited by original sequence and frame. Their annotated images belong in the private walkthrough.

Added a dedicated Nginx gateway, a checked-in graph, shareable synthetic examples, scaling answers, credits and clean-checkout tests. Run `python -m unittest discover -s tests -p test_release.py` with only Python to audit the splits, failure citations and runtime files. The Phase 8 report covers the original single-container service. To verify the two-service release from a new checkout, run `docker compose up --build -d --wait`, check for X-Mariner-Gateway on /health, run smoke.py and exercise both samples through the published port.
