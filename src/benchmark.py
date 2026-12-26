"""Batch-one CPU inference. Preserve predictions and all timings for reanalysis."""

import argparse
import json
import time
import platform
import psutil
import cv2
import pandas as pd
from .runtime import YOLO, WEIGHTS, torch, root

OPTIONS = dict(
    imgsz=640,
    rect=False,
    device="cpu",
    conf=0.001,
    iou=0.7,
    max_det=100,
    verbose=False,
    half=False,
)


def run(name):
    torch.set_num_threads(
        4
    )  # Ultralytics selects 8 during warm-up here. Record actual value below.
    cv2.setNumThreads(1)
    baseline = name == "coco_baseline"
    split = "a" if name == "split_a" else "b"
    folder = root / "runs" / name
    folder.mkdir(exist_ok=True, parents=True)
    weights = WEIGHTS if baseline else folder / "weights/best.pt"
    model = YOLO(weights)
    cls = 8 if baseline else 0
    assert model.names[cls] == ("boat" if baseline else "obstacle")
    ids = pd.read_csv(f"manifests/split_{split}_test.csv").id.tolist()
    process = psutil.Process()

    def load(k):
        return cv2.imread(f"data/processed/images/{k}.jpg")

    def predict(image):
        return model.predict(image, classes=[cls], **OPTIONS)[0]

    for _ in range(5):
        predict(load(ids[0]))
    timings = []
    predictions = {}
    for key in ids:
        image = load(key)
        start = time.perf_counter()
        result = predict(image)
        predictions[key] = result.boxes.data.cpu().tolist()
        ms = (time.perf_counter() - start) * 1000
        timings.append(
            dict(
                id=key,
                **result.speed,
                total=ms,
                rss_mb=process.memory_info().rss / 2**20,
            )
        )
    out = root / "reports" / name
    out.mkdir(exist_ok=True)
    (out / "predictions.json").write_text(json.dumps(predictions))
    hardware = dict(
        cpu=platform.processor(),
        threads=torch.get_num_threads(),
        warmup=5,
        batch=1,
        torch=torch.__version__,
        classes=[cls],
        **OPTIONS,
    )
    if platform.system() == "Windows":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as reg:
            hardware["cpu"] = winreg.QueryValueEx(reg, "ProcessorNameString")[0]
    (out / "inference.json").write_text(json.dumps(hardware, indent=2))
    df = pd.DataFrame(timings)
    df.to_csv(out / "timings.csv", index=False)
    print(name, hardware, df.total.describe())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=["split_a", "split_b", "coco_baseline"])
    run(parser.parse_args().name)
