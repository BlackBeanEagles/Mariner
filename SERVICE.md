# MARINER AI • CPU inference service

For a containerized installation, follow [DEPLOYMENT.md](DEPLOYMENT.md) if included with your distribution. For native Python, use **start-service.cmd** on Windows with Python 3.12. If dependencies are missing, the launcher installs them into .venv-service on first use. Keep the terminal open and open [the detection workspace](http://127.0.0.1:8000/). Press Ctrl+C to stop. The distribution ZIP includes the verified model and service code. Python and dependencies are installed separately. Extract it before running.

### Using the workspace

Browse or drop an image or a video up to 20 seconds long. Wait for Model ready, choose a confidence threshold and select **Run detection**. Lower thresholds include weaker predictions. Run again after changing the slider.

Switch between Original and Annotated. For video, pause and scrub through frames to inspect each frame's boxes. Use the JSON tab for the raw response. Download the annotated JPEG or silent MP4 and save the JSON before clearing the file or closing the tab. The artifact URLs inside responses expire after 15 minutes. Files are processed locally with the default launcher. The interface uses bundled assets. Open [API docs](http://127.0.0.1:8000/docs) for direct endpoint testing.

### Manual setup

From the extracted directory or project root, with Python 3.12 in a clean environment, run

```powershell
python -m pip install -r requirements-service.txt
python -m service
```

The default bind address is 127.0.0.1. To use a different port run `python -m service --port 8080`. Use one worker. Each process holds its own CPU session, busy status and temporary artifacts. The model is `runs/split_b/weights/best.onnx` and its expected hash is in `reports/phase5/export.json`. A source-only clone needs those files in place. The runtime uses NumPy, OpenCV, ONNX Runtime CPU and the FFmpeg executable packaged by imageio-ffmpeg. It does not load PyTorch or CUDA.

### Endpoints

| Method and path | Request | Response |
|---|---|---|
| GET /health | No body | Model name, service version, readiness, provider and graph SHA-256. A missing, mismatched or unusable graph returns HTTP 503 and ready=false. |
| POST /detect | Multipart field `file` with a JPEG, PNG or WebP | JSON array of boxes. Empty array for no detections. Response header `X-Annotated-URL` links to a JPEG. |
| POST /detect/video | Multipart field `file` with a clip up to 20 seconds | JSON with `annotated_video_url`, width, height, fps, duration_seconds, frame_count and frames. Each entry has zero-based frame, timestamp_ms and boxes. |
| GET /artifacts/{name} | Use the exact returned path | Annotated JPEG or H.264 MP4. Random paths expire after 15 minutes or on service restart. |

Each box contains x1, y1, x2, y2 and score as numbers. Coordinates are in decoded input pixels from the upper left. All detections are obstacles. Both POST routes accept an optional `confidence` query value from 0.001 through 1, default 0.25. Scores must exceed the model floor of 0.001. The service uses square 640-pixel letterboxing and class-independent NMS at IoU 0.70, capped at 100 detections.

### Try it in PowerShell

Replace the file paths with your own media. The returned links are relative to the service.

```powershell
$base = "http://127.0.0.1:8000"
Invoke-RestMethod "$base/health"

curl.exe -sS -D headers.txt -F "file=@photo.jpg" "$base/detect?confidence=0.25" -o boxes.json
$imagePath = ((Get-Content headers.txt | Where-Object { $_ -match '^X-Annotated-URL:' }) -split ': ',2)[1]
curl.exe -sS "$base$imagePath" -o annotated.jpg

curl.exe -sS -F "file=@clip.mp4" "$base/detect/video" -o frames.json
$clip = Get-Content -Raw frames.json | ConvertFrom-Json
curl.exe -sS "$base$($clip.annotated_video_url)" -o annotated.mp4
```

### Limits and behavior

Images are limited to 16 MiB and 16 megapixels, with at most 16,384 pixels on either side. Clips are limited to 100 MiB, 20 seconds and 4096 × 2160 pixels or the portrait equivalent. MP4, MOV, AVI, MKV and WebM support depends on OpenCV's FFmpeg decoder. Use a constant-frame-rate H.264 MP4 for predictable timing. The annotated output has no audio and uses the reported frame rate. Variable-rate inputs are normalized and may have different timing. Odd dimensions receive one padding pixel for H.264 when needed. Video responses are synchronous and cover every decoded frame. For long clips allow enough time for CPU inference and encoding.

Invalid requests return a JSON detail. HTTP 413 indicates a size or duration violation, 415 unsupported content, 422 missing or invalid data, and 429 another inference in progress. Health and artifact retrieval remain available while processing. HTTP 404 indicates an unknown or expired artifact. Temporary media is stored locally. Anyone with the URL and access to this server can retrieve it until expiry. Keep the service on loopback.

### Verification

Install `httpx==0.28.1` for testing. Run `python -m unittest discover -s tests -p test_service.py -v` for the service tests. In the full project, with the labeled images and Phase 5 predictions present, run `python -m service.verify` against the running service. See reports/phase6/verification.json for the recorded comparison.

For browser integration checks in the full project, install Playwright for Python and Chrome. With the Phase 5 inputs present, run `python -m tests.browser_flow` from the project root if tests is importable, or set `$env:PYTHONPATH="$PWD"` in PowerShell and run `python tests/browser_flow.py`. Keep the resulting screenshots under reports/phase7 private because they contain dataset frames.

The model remains experimental. Its held-out recall was 38.02% at the default threshold. Missed small targets are common.

### Environment note

The verified laptop had multiple installed OpenCV distributions and loaded OpenCV 5.0.0. The service dependency file selects one headless OpenCV wheel (4.11.0.86) for new installations. The fresh PyPI installation could not be verified because downloads stalled. The extracted bundle was checked using local libraries in isolation. A 503 during startup can indicate a missing FFmpeg decoder or encoder executable. On Windows, avoid mixing several OpenCV wheels in one environment.
