"""Compare a running local CPU service with Phase 5 evidence, including real video."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import cv2
import httpx
import numpy as np
from .media import encoder


def compare(boxes, expected):
    if len(boxes) != len(expected):
        raise ValueError(f"Count mismatch: {len(boxes)} vs {len(expected)}")
    if not boxes:
        return 0.0, 0.0
    delta = np.abs(
        np.asarray([[b[k] for k in ["x1", "y1", "x2", "y2", "score"]] for b in boxes])
        - np.asarray(expected)[:, :5]
    )
    corners, scores = float(delta[:, :4].max()), float(delta[:, 4].max())
    if corners > 0.01 or scores > 1e-5:
        raise ValueError(f"Mismatch: {corners} px and {scores} confidence")
    return corners, scores


def verify(client, out=Path("reports/phase6")):
    out.mkdir(exist_ok=True)
    health = client.get("/health").raise_for_status().json()
    meta = json.loads(Path("reports/phase5/export.json").read_text())
    assert health["ready"] and health["sha256"] == meta["onnx_sha256"]
    assert health["provider"] == "CPUExecutionProvider"
    preds = json.loads(Path("reports/phase5/onnx/predictions.json").read_text())
    with open("manifests/split_b_test.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 72 and [row["id"] for row in rows] == list(preds)
    evidence = []
    video_frames = []
    for row in rows:
        key = row["id"]
        data = (Path("data/processed/images") / (key + ".jpg")).read_bytes()
        assert hashlib.sha256(data).hexdigest() == row["sha256"]
        for cutoff in [0.25, 0.001]:
            response = client.post(
                "/detect",
                params={"confidence": cutoff},
                files={"file": ("frame.jpg", data, "image/jpeg")},
            ).raise_for_status()
            expected = [p for p in preds[key] if p[4] >= cutoff]
            boxes = response.json()
            pixels, score = compare(boxes, expected)
            evidence.append(
                dict(
                    id=key,
                    confidence=cutoff,
                    boxes=len(boxes),
                    pixel_error=pixels,
                    score_error=score,
                )
            )
            if cutoff == 0.25 and boxes and len(video_frames) < 6:
                annotated = client.get(
                    response.headers["X-Annotated-URL"]
                ).raise_for_status()
                im = cv2.imdecode(np.frombuffer(annotated.content, np.uint8), 1)
                assert im.shape == (958, 1278, 3)
                video_frames.append(cv2.imdecode(np.frombuffer(data, np.uint8), 1))
    summary = {"health": health, "test_frames": len(rows), "thresholds": {}}
    for cutoff in [0.25, 0.001]:
        group = [r for r in evidence if r["confidence"] == cutoff]
        summary["thresholds"][str(cutoff)] = {
            "boxes": sum(r["boxes"] for r in group),
            "max_coordinate_error": max(r["pixel_error"] for r in group),
            "max_score_error": max(r["score_error"] for r in group),
        }
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "source.mp4"
        with encoder(src, 1278, 958, 6) as writer:
            for image in video_frames:
                writer.write(image.tobytes())
        clip = (
            client.post(
                "/detect/video",
                files={"file": ("sample.mp4", src.read_bytes(), "video/mp4")},
            )
            .raise_for_status()
            .json()
        )
        assert clip["frame_count"] == len(video_frames) == len(clip["frames"]) == 6
        result = client.get(clip["annotated_video_url"]).raise_for_status()
        path = Path(tmp) / "annotated.mp4"
        path.write_bytes(result.content)
        before = cv2.VideoCapture(str(src))
        after = cv2.VideoCapture(str(path))
        count = 0
        try:
            for i, frame in enumerate(clip["frames"]):
                ok, original = before.read()
                good, marked = after.read()
                assert (
                    ok
                    and good
                    and original.shape == marked.shape
                    and frame["frame"] == i
                )
                png = cv2.imencode(".png", original)[1].tobytes()
                image_boxes = (
                    client.post("/detect", files={"file": ("frame.png", png)})
                    .raise_for_status()
                    .json()
                )
                assert frame["boxes"] == image_boxes
                count += len(image_boxes)
            assert not after.read()[0] and count > 0
        finally:
            before.release()
            after.release()
        summary["video"] = {
            "decoded_frames": len(video_frames),
            "image_video_boxes_matched": count,
            "codec": "H.264",
            "fps": clip["fps"],
        }
    with (out / "image_parity.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=evidence[0].keys())
        writer.writeheader()
        writer.writerows(evidence)
    (out / "verification.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--output", type=Path, default=Path("reports/phase6"))
    args = parser.parse_args()
    with httpx.Client(
        base_url=f"http://127.0.0.1:{args.port}",
        timeout=90,
        trust_env=False,
    ) as client:
        verify(client, args.output)
