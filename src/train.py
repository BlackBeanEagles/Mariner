"""Fresh COCO initialization per experiment. No test images passed to training."""

import argparse
import hashlib
import time
import yaml
import pandas as pd
from .runtime import torch, YOLO, root, WEIGHTS


def train(name):
    cfg = yaml.safe_load((root / "configs/training.yaml").read_text())
    if name == "pilot":
        cfg.update(epochs=3, plots=False)
    s = "a" if name == "split_a" else "b"
    path = root / "runs" / name
    if path.exists():
        raise FileExistsError(path)
    if not (root / "reports/coco_baseline/predictions.json").exists():
        raise RuntimeError("Run baseline first")
    digest = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    model = YOLO(WEIGHTS)
    start = time.perf_counter()
    model.train(
        data=str(root / f"data/processed/{s}.yaml"),
        project=str(root / "runs"),
        name=name,
        **cfg,
    )
    seconds = time.perf_counter() - start
    df = pd.read_csv(path / "results.csv")
    best = df.loc[df["metrics/mAP50-95(B)"].idxmax()]
    registry = root / "reports/experiment_registry.csv"
    row = dict(
        name=name,
        architecture="YOLOv8n",
        weights=WEIGHTS.name,
        sha256=digest,
        split=s,
        seconds=seconds,
        gpu=torch.cuda.get_device_name(0),
        peak_vram_mb=torch.cuda.max_memory_allocated() / 2**20,
        best_epoch=best.epoch,
        best_val=best["metrics/mAP50-95(B)"],
        **cfg,
    )
    pd.DataFrame([row]).to_csv(
        registry, index=False, mode="a", header=not registry.exists()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=["pilot", "split_a", "split_b"])
    train(parser.parse_args().name)
