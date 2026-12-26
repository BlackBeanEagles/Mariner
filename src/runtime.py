"""Run with project-local Ultralytics settings on Windows."""

import os
from pathlib import Path

root = Path.cwd()
(root / ".yolo" / "Ultralytics").mkdir(parents=True, exist_ok=True)
os.environ["YOLO_CONFIG_DIR"] = str(root / ".yolo")
os.environ["YOLO_OFFLINE"] = "true"
os.environ["MPLBACKEND"] = "Agg"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402

WEIGHTS = root / "yolov8n.pt"

if __name__ == "__main__":
    import numpy as np

    model = YOLO(WEIGHTS)
    print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.mem_get_info())
    print(
        model.names[8],
        model.predict(
            np.zeros((480, 640, 3), dtype=np.uint8),
            device=0,
            classes=[8],
            verbose=False,
        )[0].boxes.shape,
    )
