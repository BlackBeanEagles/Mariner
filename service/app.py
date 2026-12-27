"""Single-worker CPU service with temporary, non-public annotated media."""

import asyncio
import logging
import tempfile
import time
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from uuid import uuid4

import cv2
import imageio_ffmpeg
from fastapi import FastAPI, File, HTTPException, Query, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .detector import Detector, MODEL, FLOOR
from .media import BadMedia, image_request, video_request, MAX_IMAGE, MAX_VIDEO

TTL = 900
VERSION = "1.0.0"
NAME = "mariner-yolov8n-split-b"
log = logging.getLogger("uvicorn.error")


class Box(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    score: float


class Frame(BaseModel):
    frame: int
    timestamp_ms: float
    boxes: list[Box]


class Clip(BaseModel):
    annotated_video_url: str
    width: int
    height: int
    frame_count: int
    fps: float
    duration_seconds: float
    frames: list[Frame]


class UploadLimit:
    """Reject oversized bodies, including chunked requests before multipart spooling."""

    def __init__(self, app):
        self.app = app
        self.busy = False

    async def __call__(self, scope, receive, send):
        path = scope.get("path")
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or path not in ("/detect", "/detect/video")
        ):
            return await self.app(scope, receive, send)
        limit = (MAX_VIDEO if path.endswith("video") else MAX_IMAGE) + 65536
        if int(dict(scope["headers"]).get(b"content-length", 0)) > limit:
            return await JSONResponse({"detail": "Upload too large."}, 413)(
                scope, receive, send
            )
        if self.busy:
            return await JSONResponse(
                {"detail": "Detector busy. Retry shortly."},
                429,
                headers={"Retry-After": "2"},
            )(scope, receive, send)
        self.busy = True
        size = 0

        async def limited():
            nonlocal size
            msg = await receive()
            size += len(msg.get("body", b""))
            if size > limit:
                raise HTTPException(413, "Upload too large.")
            return msg

        try:
            await self.app(scope, limited, send)
        finally:
            self.busy = False


def expired(path):
    return time.time() - path.stat().st_mtime >= TTL


async def janitor(folder):
    while True:
        await asyncio.sleep(60)
        for p in folder.iterdir():
            try:
                if expired(p):
                    p.unlink()
            except OSError:
                continue


def create_app(model_path=MODEL):
    @asynccontextmanager
    async def lifespan(app):
        cv2.setNumThreads(1)
        app.state.detector = None
        try:
            if not cv2.videoio_registry.hasBackend(cv2.CAP_FFMPEG):
                raise RuntimeError("OpenCV FFmpeg video decoder unavailable")
            imageio_ffmpeg.get_ffmpeg_exe()
            app.state.detector = Detector(model_path)
        except Exception:
            log.exception("Split B initialization failed")
        with tempfile.TemporaryDirectory(prefix="mariner-") as tmp:
            app.state.folder = Path(tmp)
            job = asyncio.create_task(janitor(app.state.folder))
            try:
                yield
            finally:
                job.cancel()
                with suppress(asyncio.CancelledError):
                    await job
                app.state.detector = None

    app = FastAPI(title="MARINER AI", version=VERSION, lifespan=lifespan)
    app.add_middleware(UploadLimit)

    web = Path(__file__).resolve().parent / "web"
    app.mount("/ui", StaticFiles(directory=web), name="ui")

    @app.get("/", include_in_schema=False)
    def workspace():
        return FileResponse(web / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/health")
    def health(response: Response):
        detector = app.state.detector
        response.headers["Cache-Control"] = "no-store"
        if detector is None:
            response.status_code = 503
        return dict(
            model=NAME,
            version=VERSION,
            ready=detector is not None,
            provider="CPUExecutionProvider",
            sha256=detector.digest if detector else None,
        )

    def process(file, response, confidence, video):
        if app.state.detector is None:
            raise HTTPException(
                503, "Detector unavailable. Check the model and startup log."
            )
        limit = MAX_VIDEO if video else MAX_IMAGE
        if not file.size:
            raise HTTPException(422, "The uploaded file is empty.")
        if file.size > limit:
            raise HTTPException(413, f"File exceeds {limit // 2**20} MiB.")
        name = uuid4().hex + (".mp4" if video else ".jpg")
        path = app.state.folder / name
        handler = video_request if video else image_request
        try:
            result = handler(file.file, path, app.state.detector, confidence)
        except BadMedia as exc:
            path.unlink(missing_ok=True)
            raise HTTPException(exc.status, str(exc)) from exc
        except Exception as exc:
            path.unlink(missing_ok=True)
            log.exception("Processing failed")
            raise HTTPException(500, "Media processing failed.") from exc
        url = f"/artifacts/{name}"
        response.headers["X-Annotated-URL"] = url
        response.headers["Cache-Control"] = "no-store"
        return dict(annotated_video_url=url, **result) if video else result

    @app.post(
        "/detect",
        response_model=list[Box],
        responses={
            200: {
                "headers": {
                    "X-Annotated-URL": {
                        "description": "Annotated JPEG path, valid for 15 minutes",
                        "schema": {"type": "string"},
                    }
                }
            }
        },
    )
    def detect(
        response: Response,
        file: UploadFile = File(...),
        confidence: float = Query(0.25, ge=FLOOR, le=1),
    ):
        """Return obstacle boxes in source pixels and a JPEG link in X-Annotated-URL."""
        return process(file, response, confidence, False)

    @app.post("/detect/video", response_model=Clip)
    def detect_video(
        response: Response,
        file: UploadFile = File(...),
        confidence: float = Query(0.25, ge=FLOOR, le=1),
    ):
        """Return all frame detections plus a temporary annotated MP4 link for a clip up to 20 s."""
        return process(file, response, confidence, True)

    @app.get("/artifacts/{name}")
    def artifact(name: str):
        import re

        if not re.fullmatch(r"[a-f0-9]{32}\.(jpg|mp4)", name):
            raise HTTPException(404, "Artifact not found.")
        path = app.state.folder / name
        if not path.is_file() or expired(path):
            raise HTTPException(404, "Artifact missing or expired.")
        return FileResponse(
            path,
            media_type="video/mp4" if name.endswith(".mp4") else "image/jpeg",
            headers={"Cache-Control": "private, no-store"},
        )

    return app


app = create_app()
