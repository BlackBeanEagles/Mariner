"""Probe a running Mariner container from inside it or a local service from the host."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def check(base, health_only=False):
    def fetch(path, data=None, headers=None):
        request = Request(base + path, data=data, headers=headers or {})
        with urlopen(request, timeout=3 if health_only else 60) as response:
            return response.read(), response.headers

    health = json.loads(fetch("/health")[0])
    digest = json.loads(
        (Path(__file__).parent / "reports/phase5/export.json").read_text()
    )["onnx_sha256"]
    require(
        health["ready"]
        and health["provider"] == "CPUExecutionProvider"
        and health["sha256"] == digest,
        "Unexpected CPU model",
    )
    if health_only:
        return

    import cv2
    import numpy as np
    from service.media import encoder

    require(b"Run detection" in fetch("/")[0], "Missing workspace")
    for asset in ("app.js", "style.css", "harbor.svg"):
        require(fetch("/ui/" + asset)[0], "Missing " + asset)

    def upload(route, name, mime, content):
        boundary = "MarinerTestBoundary"
        body = (
            (
                f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n'
                f"Content-Type: {mime}\r\n\r\n"
            ).encode()
            + content
            + f"\r\n--{boundary}--\r\n".encode()
        )
        raw, headers = fetch(
            route, body, {"Content-Type": "multipart/form-data; boundary=" + boundary}
        )
        return json.loads(raw), headers

    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    frame[120:] = (140, 80, 20)
    boxes, headers = upload(
        "/detect", "scene.jpg", "image/jpeg", cv2.imencode(".jpg", frame)[1].tobytes()
    )
    jpeg = fetch(headers["X-Annotated-URL"])[0]
    require(
        isinstance(boxes, list)
        and cv2.imdecode(np.frombuffer(jpeg, np.uint8), 1).shape == frame.shape,
        "Bad image result",
    )
    with TemporaryDirectory() as directory:
        path = Path(directory) / "clip.mp4"
        with encoder(path, 320, 240, 2) as stream:
            for _ in range(3):
                stream.write(frame.tobytes())
        result, _ = upload("/detect/video", "clip.mp4", "video/mp4", path.read_bytes())
        require(
            result["frame_count"] == len(result["frames"]) == 3,
            "Missing frame predictions",
        )
        path.write_bytes(fetch(result["annotated_video_url"])[0])
        capture = cv2.VideoCapture(str(path))
        try:
            for _ in range(3):
                require(capture.read()[0], "Invalid annotated MP4")
        finally:
            capture.release()
    print(
        "PASS: Split B CPU health, web UI, image and video inference, JPEG and MP4 downloads."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--health", action="store_true")
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    check(args.base.rstrip("/"), args.health)
