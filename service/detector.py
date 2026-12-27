"""Split B FP32 inference and single-class NMS. No training dependencies."""

import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "runs/split_b/weights/best.onnx"
META = ROOT / "reports/phase5/export.json"
SIZE = 640
FLOOR = 0.001


def prepare(image):
    h, w = image.shape[:2]
    gain = SIZE / max(h, w)
    rw, rh = max(1, round(w * gain)), max(1, round(h * gain))
    x, y = (SIZE - rw) // 2, (SIZE - rh) // 2
    padded = np.full((SIZE, SIZE, 3), 114, np.uint8)
    padded[y : y + rh, x : x + rw] = cv2.resize(
        image, (rw, rh), interpolation=cv2.INTER_LINEAR
    )
    return (
        np.ascontiguousarray(
            padded[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32
        )
        / 255.0
    )


def suppress(boxes, scores):
    order = np.argsort(-scores, kind="stable")
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep = []
    while order.size and len(keep) < 100:
        i = order[0]
        keep.append(i)
        other = order[1:]
        low = np.maximum(boxes[i, :2], boxes[other, :2])
        high = np.minimum(boxes[i, 2:], boxes[other, 2:])
        intersection = np.maximum(high - low, 0).prod(axis=1)
        union = areas[i] + areas[other] - intersection
        order = other[intersection <= 0.7 * union]
    return keep


def decode(output, shape, confidence):
    h, w = shape[:2]
    rows = output[0].T
    rows = rows[(rows[:, 4] > FLOOR) & (rows[:, 4] >= confidence)]
    if not len(rows):
        return []
    half = rows[:, 2:4] / 2
    boxes = np.column_stack((rows[:, :2] - half, rows[:, :2] + half))
    keep = suppress(boxes, rows[:, 4])
    boxes = boxes[keep]
    # Match the scale_boxes convention in the Phase 5 evaluation.
    gain = SIZE / max(h, w)
    boxes[:, ::2] -= round((SIZE - w * gain) / 2 - 0.1)
    boxes[:, 1::2] -= round((SIZE - h * gain) / 2 - 0.1)
    boxes /= gain
    boxes[:, ::2] = np.clip(boxes[:, ::2], 0, w)
    boxes[:, 1::2] = np.clip(boxes[:, 1::2], 0, h)
    return [
        dict(
            x1=float(x), y1=float(y), x2=float(r), y2=float(b), score=float(rows[i, 4])
        )
        for i, (x, y, r, b) in zip(keep, boxes)
        if r > x and b > y
    ]


class Detector:
    def __init__(self, path=MODEL):
        meta = json.loads(META.read_text())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != meta["onnx_sha256"]:
            raise ValueError("Split B ONNX hash mismatch")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 8
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            str(path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        if self.session.get_providers() != ["CPUExecutionProvider"]:
            raise RuntimeError("Unexpected execution provider")
        self.digest = digest
        self.predict(np.zeros((480, 640, 3), np.uint8), 0.25)

    def predict(self, image, confidence):
        out = self.session.run(["output0"], {"images": prepare(image)})[0]
        if out.shape != (1, 5, 8400) or not np.isfinite(out).all():
            raise RuntimeError("Invalid model output")
        return decode(out, image.shape, confidence)


def annotate(image, boxes):
    for box in boxes:
        x, y, r, b = [round(box[k]) for k in ("x1", "y1", "x2", "y2")]
        cv2.rectangle(image, (x, y), (r, b), (0, 215, 255), 2)
        label = f"obstacle {box['score']:.2f}"
        p = (max(0, min(x, image.shape[1] - 120)), max(17, y - 5))
        for color, thickness in [((0, 0, 0), 3), ((0, 215, 255), 1)]:
            cv2.putText(
                image,
                label,
                p,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                thickness,
                cv2.LINE_AA,
            )
    return image
