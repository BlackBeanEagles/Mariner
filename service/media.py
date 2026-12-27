"""Decode uploads locally. Encode annotated video incrementally at the source frame rate."""

import shutil
import subprocess
from contextlib import contextmanager
import tempfile
import imageio_ffmpeg
import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
from .detector import annotate

MAX_SECONDS = 20
MAX_IMAGE = 16 * 1024**2
MAX_VIDEO = 100 * 1024**2


class BadMedia(Exception):
    def __init__(self, message, status=422):
        super().__init__(message)
        self.status = status


def image_request(file, path, detector, confidence):
    try:
        with Image.open(file, formats=["JPEG", "PNG", "WEBP"]) as img:
            if img.width * img.height > 16000000 or max(img.size) > 16384:
                raise BadMedia(
                    "Image exceeds 16 megapixels or 16384 pixels per side.", 413
                )
            if getattr(img, "is_animated", False):
                raise BadMedia("Upload a still image or use /detect/video.")
            img.verify()
        file.seek(0)
        image = cv2.imdecode(
            np.frombuffer(file.read(), dtype=np.uint8), cv2.IMREAD_COLOR
        )
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        SyntaxError,
        cv2.error,
        Image.DecompressionBombError,
    ):
        raise BadMedia("Upload a readable JPEG, PNG or WebP image.", 415) from None
    if image is None:
        raise BadMedia("Cannot decode image.")
    boxes = detector.predict(image, confidence)
    if not cv2.imwrite(
        str(path), annotate(image, boxes), [cv2.IMWRITE_JPEG_QUALITY, 94]
    ):
        raise RuntimeError("Image encoding failed")
    return boxes


def check_dimensions(w, h):
    if min(w, h) < 2 or max(w, h) > 4096 or w * h > 4096 * 2160:
        raise BadMedia(
            "Video frame dimensions must fit within 4096 x 2160 pixels or portrait equivalent.",
            413,
        )


@contextmanager
def encoder(path, w, h, fps):
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-nostdin",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{w}x{h}",
        "-framerate",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-preset",
        "veryfast",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as process:
        try:
            yield process.stdin
            process.stdin.close()
            if process.wait(timeout=60) != 0:
                raise RuntimeError("H.264 encoder failed")
        finally:
            if process.poll() is None:
                process.kill()


def video_request(file, path, detector, confidence):
    magic = file.read(16)
    file.seek(0)
    if magic[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free"):
        suffix = ".mp4"
    elif magic.startswith(b"RIFF") and magic[8:12] == b"AVI ":
        suffix = ".avi"
    elif magic.startswith(bytes.fromhex("1a45dfa3")):
        suffix = ".mkv"
    else:
        raise BadMedia("Upload a readable MP4, MOV, AVI, MKV or WebM clip.", 415)
    # OpenCV on Windows needs a closed, named file. Never use client filenames.
    with tempfile.TemporaryDirectory(prefix="mariner-in-") as tmp:
        with tempfile.NamedTemporaryFile(dir=tmp, suffix=suffix, delete=False) as src:
            shutil.copyfileobj(file, src)
        cap = cv2.VideoCapture(src.name, cv2.CAP_FFMPEG)
        try:
            if not cap.isOpened():
                raise BadMedia(
                    "Cannot open the video. Check its codec and file integrity."
                )
            return process_frames(cap, path, detector, confidence)
        finally:
            cap.release()


def process_frames(cap, path, detector, confidence):
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not np.isfinite(fps) or fps <= 0:
        raise BadMedia("Missing or invalid frame rate.")
    if count > 0 and count / fps > MAX_SECONDS + 1e-6:
        raise BadMedia("Video must be at most 20 seconds.", 413)
    w, h = (
        int(cap.get(key))
        for key in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)
    )
    check_dimensions(w, h)
    frames = []
    first = None
    with encoder(path, w, h, fps) as writer:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            if image.shape[:2] != (h, w):
                raise BadMedia("Variable-resolution video is unsupported.")
            i = len(frames)
            pts = cap.get(cv2.CAP_PROP_POS_MSEC)
            if first is None:
                first = pts
            if (i + 1) / fps > MAX_SECONDS + 1e-6 or pts - first >= MAX_SECONDS * 1000:
                raise BadMedia("Video must be at most 20 seconds.", 413)
            boxes = detector.predict(image, confidence)
            frames.append(
                dict(frame=i, timestamp_ms=round(1000 * i / fps, 3), boxes=boxes)
            )
            writer.write(annotate(image, boxes).tobytes())
        if not frames or (count > 0 and len(frames) != count):
            raise BadMedia("The clip is empty or incomplete.")
    return dict(
        width=w,
        height=h,
        frame_count=len(frames),
        fps=fps,
        duration_seconds=len(frames) / fps,
        frames=frames,
    )
