"""Paired CPU evaluation of the unchanged Split B model and its ONNX graph."""

import json
import time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import onnxruntime as ort
from .export_b import PT, GRAPH, OUT, check_source
from .runtime import YOLO, torch
from .evidence import checksum
from ultralytics.data.augment import LetterBox
from ultralytics.utils import nms, ops
import torchvision  # noqa: F401  # same torchvision NMS path for both

MANIFEST = Path("manifests/split_b_test.csv")
LETTERBOX = LetterBox(new_shape=(640, 640), auto=False, stride=32)
CLOCK = time.perf_counter_ns


def load_inputs():
    check_source()
    meta = json.loads((OUT / "export.json").read_text())
    if checksum(GRAPH) != meta["onnx_sha256"]:
        raise ValueError("Unexpected graph")
    inputs = {}
    for row in pd.read_csv(MANIFEST).itertuples():
        path = Path("data/processed/images") / (row.id + ".jpg")
        if checksum(path) != row.sha256:
            raise ValueError(row.id)
        inputs[row.id] = cv2.imread(str(path))
    old = json.loads(Path("reports/split_b/predictions.json").read_text())
    if len(inputs) != 72 or list(inputs) != list(old):
        raise ValueError("Test IDs/order changed")
    return inputs


def preprocess(image):
    bgr = LETTERBOX(image=image)
    return (
        np.ascontiguousarray(bgr[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
        / 255.0
    )


def postprocess(output, shape):
    # Clone because NMS converts xywh to corners in place.
    det = nms.non_max_suppression(
        torch.from_numpy(output.copy()), 0.001, 0.70, [0], max_det=100
    )[0]
    det[:, :4] = ops.scale_boxes((640, 640), det[:, :4], shape)
    return det.tolist()


@torch.inference_mode()
def run():
    inputs = load_inputs()
    settings = json.loads(Path("reports/split_b/inference.json").read_text())
    threads = settings["threads"]
    cv2.setNumThreads(1)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    pt = YOLO(PT).model.float().cpu().eval().fuse(verbose=False)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = threads
    opt.inter_op_num_threads = 1
    opt.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(
        str(GRAPH), sess_options=opt, providers=["CPUExecutionProvider"]
    )
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise RuntimeError(session.get_providers())
    engines = {
        "pytorch": lambda x: pt(torch.from_numpy(x))[0].numpy(),
        "onnx": lambda x: session.run(["output0"], {"images": x})[0],
    }
    timings = []
    order = list(engines)
    raw = {}
    diffs = []
    for trial in range(4):
        for name in order if trial % 2 == 0 else order[::-1]:
            infer = engines[name]
            for _ in range(settings["warmup"]):
                first = next(iter(inputs.values()))
                postprocess(infer(preprocess(first)), first.shape)
            predictions = {}
            for key, image in inputs.items():
                t0 = CLOCK()
                x = preprocess(image)
                t1 = CLOCK()
                y = infer(x)
                t2 = CLOCK()
                detections = postprocess(y, image.shape)
                t3 = CLOCK()
                if y.shape != (1, 5, 8400) or not np.isfinite(y).all():
                    raise ValueError((name, key))
                timings.append(
                    dict(
                        runtime=name,
                        trial=trial + 1,
                        id=key,
                        pre_ms=(t1 - t0) / 1e6,
                        forward_ms=(t2 - t1) / 1e6,
                        post_ms=(t3 - t2) / 1e6,
                        total_ms=(t3 - t0) / 1e6,
                    )
                )
                predictions[key] = detections
                if trial == 0:
                    if name == "pytorch":
                        raw[key] = y.copy()
                    else:
                        delta = np.abs(raw.pop(key) - y)
                        diffs.append(
                            dict(
                                id=key,
                                max_xywh_px=delta[:, :4].max(),
                                max_score=delta[:, 4].max(),
                            )
                        )
            folder = OUT / name
            folder.mkdir(exist_ok=True)
            dest = folder / "predictions.json"
            if trial == 0:
                dest.write_text(json.dumps(predictions))
            elif json.loads(dest.read_text()) != predictions:
                raise ValueError(f"Non-repeatable predictions for {name}")
            print(
                trial + 1,
                name,
                np.mean([t["total_ms"] for t in timings[-72:]]),
                flush=True,
            )
    pd.DataFrame(timings).to_csv(OUT / "timings.csv", index=False)
    pd.DataFrame(diffs).to_csv(OUT / "raw_deltas.csv", index=False)
    settings.update(
        onnxruntime=ort.__version__,
        provider=session.get_providers(),
        repeats=4,
        interop=1,
        manifest_sha256=checksum(MANIFEST),
        ort_intra_op_spinning=False,
    )
    (OUT / "settings.json").write_text(json.dumps(settings, indent=2))


if __name__ == "__main__":
    run()
