"""Read each image list through Ultralytics and draw YOLO round-trip examples."""

from . import runtime  # noqa: F401  # configure project-local settings before importing YOLO
from .prepare import DATA, MAN, OUT, PARTS, H, W
from ultralytics.data.utils import check_det_dataset
from ultralytics.data.dataset import YOLODataset
from pathlib import Path
import pandas as pd
import cv2
import numpy as np


def main():
    thumbs = []
    for s in "ab":
        d = check_det_dataset(str(DATA / f"{s}.yaml"))
        for part in PARTS:
            ds = YOLODataset(img_path=d[part], data=d, augment=False, imgsz=640)
            manifest = pd.read_csv(MAN / f"split_{s}_{part}.csv")
            assert set(manifest.id) == {Path(p).stem for p in ds.im_files}
            assert sum(len(o["cls"]) for o in ds.labels) == manifest.obstacles.sum()
            print(s, part, len(ds), ds[0]["img"].shape)
            row = max(ds.labels, key=lambda r: len(r["cls"]))
            im = cv2.imread(row["im_file"])
            for x, y, w, h in row["bboxes"]:
                cv2.rectangle(
                    im,
                    (round((x - w / 2) * W), round((y - h / 2) * H)),
                    (round((x + w / 2) * W), round((y + h / 2) * H)),
                    (0, 255, 0),
                    3,
                )
            thumbs.append(cv2.resize(im, (400, 300)))
    cv2.imwrite(
        str(OUT / "yolo.jpg"), np.vstack([np.hstack(thumbs[:3]), np.hstack(thumbs[3:])])
    )


if __name__ == "__main__":
    main()
