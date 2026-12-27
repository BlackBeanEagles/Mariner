"""CPU service integration checks. Media is generated in temporary storage."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
import cv2
import numpy as np
from fastapi.testclient import TestClient
from service.app import app, create_app
from service.detector import MODEL, decode, prepare
from service.media import encoder


def clip(count):
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "source.mp4"
        with encoder(path, 320, 240, 1) as writer:
            for i in range(count):
                frame = np.full((240, 320, 3), 140, np.uint8)
                cv2.putText(frame, str(i), (50, 120), 0, 2, (0, 0, 0), 3)
                writer.write(frame.tobytes())
        return path.read_bytes()


class Contract(unittest.TestCase):
    def test_letterbox(self):
        image = np.full((300, 600, 3), [20, 60, 170], np.uint8)
        inp = prepare(image)
        self.assertEqual(inp.shape, (1, 3, 640, 640))
        np.testing.assert_allclose(inp[0, :, 300, 300], [170 / 255, 60 / 255, 20 / 255])
        np.testing.assert_allclose(inp[0, :, 10, 10], 114 / 255)

    def test_nms(self):
        result = np.array(
            [
                [
                    [320, 320, 128, 64, 0.9],
                    [320, 320, 128, 64, 0.7],
                    [60, 200, 20, 20, 0.1],
                ]
            ],
            np.float32,
        ).transpose(0, 2, 1)
        boxes = decode(result, (320, 640, 3), 0.25)
        self.assertEqual(len(boxes), 1)
        self.assertEqual(list(boxes[0].values())[:4], [256, 128, 384, 192])

    def test_bad_graph(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "wrong.onnx"
            p.write_bytes(b"not the verified graph")
            with (
                self.assertLogs("uvicorn.error", level="ERROR"),
                TestClient(create_app(p)) as client,
            ):
                response = client.get("/health")
                self.assertEqual(response.status_code, 503)
                self.assertFalse(response.json()["ready"])
                self.assertEqual(
                    client.post("/detect", files={"file": ("x", b"x")}).status_code, 503
                )


@unittest.skipUnless(MODEL.exists(), "Export Split B first")
class Service(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.client.__enter__()
        cls.addClassCleanup(cls.client.__exit__, None, None, None)

    def test_workspace(self):
        index = self.client.get("/")
        self.assertEqual(index.status_code, 200)
        self.assertIn("Run detection", index.text)
        for asset in ("app.js", "style.css", "harbor.svg"):
            response = self.client.get("/ui/" + asset)
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.content)
        self.assertEqual(self.client.get("/ui/app.py").status_code, 404)

    def test_health(self):
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["provider"], "CPUExecutionProvider")
        self.assertTrue(res.json()["ready"])

    def test_empty_and_expiry(self):
        img = cv2.imencode(".png", np.zeros((240, 320, 3), np.uint8))[1].tobytes()
        res = self.client.post(
            "/detect?confidence=1", files={"file": ("test.png", img)}
        )
        self.assertEqual(res.json(), [])
        url = res.headers["X-Annotated-URL"]
        r = self.client.get(url)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(
            cv2.imdecode(np.frombuffer(r.content, np.uint8), 1).shape, (240, 320, 3)
        )
        old = time.time() - 1000
        os.utime(app.state.folder / Path(url).name, (old, old))
        self.assertEqual(self.client.get(url).status_code, 404)

    def test_bad_uploads(self):
        for endpoint in ("/detect", "/detect/video"):
            self.assertEqual(self.client.post(endpoint).status_code, 422)
            for content, status in [(b"", 422), (b"bad", 415)]:
                res = self.client.post(endpoint, files={"file": ("fake.mp4", content)})
                self.assertEqual(res.status_code, status, res.text)
        self.assertEqual(
            self.client.post(
                "/detect?confidence=1.1", files={"file": ("bad", b"x")}
            ).status_code,
            422,
        )
        self.assertEqual(self.client.get("/artifacts/guess.jpg").status_code, 404)

    def test_busy(self):
        from unittest.mock import patch
        import threading
        from concurrent.futures import ThreadPoolExecutor

        ready = threading.Event()
        release = threading.Event()

        def hold(image, confidence):
            ready.set()
            if not release.wait(10):
                raise RuntimeError("Timed out")
            return []

        payload = cv2.imencode(".png", np.zeros((80, 80, 3), np.uint8))[1].tobytes()

        def request():
            return self.client.post("/detect", files={"file": ("photo.png", payload)})

        with (
            patch.object(app.state.detector, "predict", side_effect=hold),
            ThreadPoolExecutor(1) as pool,
        ):
            pending = pool.submit(request)
            try:
                self.assertTrue(ready.wait(5))
                self.assertEqual(request().status_code, 429)
                self.assertTrue(self.client.get("/health").json()["ready"])
            finally:
                release.set()
            self.assertEqual(pending.result().status_code, 200)

    def test_twenty_seconds(self):
        response = self.client.post(
            "/detect/video", files={"file": ("short.mp4", clip(20))}
        )
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["duration_seconds"], 20)
        self.assertEqual([r["frame"] for r in result["frames"]], list(range(20)))
        self.assertEqual(result["frames"][-1]["timestamp_ms"], 19000)
        video = self.client.get(result["annotated_video_url"])
        self.assertEqual(video.headers["content-type"], "video/mp4")
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "annotated.mp4"
            p.write_bytes(video.content)
            capture = cv2.VideoCapture(str(p))
            try:
                self.assertEqual(capture.get(cv2.CAP_PROP_FPS), 1)
                self.assertEqual(sum(capture.read()[0] for _ in range(21)), 20)
            finally:
                capture.release()

    def test_limit(self):
        response = self.client.post(
            "/detect/video", files={"file": ("long.mp4", clip(21))}
        )
        self.assertEqual(response.status_code, 413, response.text)
        self.assertIn("20 seconds", response.text)
