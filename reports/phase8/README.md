# Docker verification on 28 December 2026

The Windows launcher used Docker Engine 29.5.3 in the desktop session. No engine ACL or system security settings were changed. The sandbox still cannot open the Docker named pipe. The host-side tests connected to the published port and did not launch a replacement server.

- Linux AMD64 image `mariner-ai:1.0.0`, container `mariner-ai-mariner-1` healthy on 127.0.0.1:8000.
- Image manifest SHA-256 `fad2f560a381aae19e96a98f054a7657922e19af8740963eaed85ab759f3e152`.
- In-container smoke test passed CPU readiness, model integrity, static assets, JPEG and video inference and decoded output checks.
- Chrome passed real uploads, confidence changes, empty predictions, original and annotated previews, JSON and media downloads, video frame navigation, mobile width, invalid input and overlength rejection.
- 72 held-out images at two thresholds matched Phase 5 exactly. The six-frame H.264 clip yielded 10 boxes matching the individual frame requests. See [summary](verification.json) and [per-image evidence](image_parity.csv).
- All 27 project tests and Ruff checks passed.

To repeat the host tests in the full project with the original local inputs and test dependencies, run these commands in PowerShell after the launcher succeeds.

```powershell
$env:PYTHONPATH = "$PWD"
python tests/browser_flow.py --port 8000
python -m service.verify --port 8000 --output reports/phase8
```
