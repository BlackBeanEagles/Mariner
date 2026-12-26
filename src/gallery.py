"""Render evidence from a particular target or detection. All frames stay local."""

import json
import argparse
import numpy as np
import pandas as pd
import cv2
from .prepare import OUT, DATA

GT = {r["id"]: r["objects"] for r in json.loads((OUT / "sample.json").read_text())}
GREEN = (110, 245, 75)
RED = (30, 115, 255)
YELLOW = (0, 230, 255)


def draw(key, pred, kind, index):
    im = cv2.imread(str(DATA / "images" / (key + ".jpg")))
    boxes = GT[key]
    target = boxes[index]["box"] if kind == "FN" else pred[index][:4]
    x, y, r, b = target
    cx, cy = round((x + r) / 2), round((y + b) / 2)
    h, w = im.shape[:2]
    radius = int(max(60, (max(r - x, b - y) * 0.75)))
    crop = (
        slice(max(0, cy - radius), min(h, cy + radius)),
        slice(max(0, cx - radius), min(w, cx + radius)),
    )
    raw = im[crop].copy()
    for i, obj in enumerate(boxes):
        a, b, c, d = map(round, obj["box"])
        cv2.rectangle(
            im, (a, b), (c, d), YELLOW if kind == "FN" and index == i else GREEN, 2
        )
    for j, p in enumerate(pred):
        if p[4] < 0.25:
            continue
        a, b, c, d = map(round, p[:4])
        cv2.rectangle(im, (a, b), (c, d), RED, 2)
        cv2.putText(
            im, f"{p[4]:.2f}", (a, max(16, b - 5)), 0, 0.47, RED, 1, cv2.LINE_AA
        )

    def zoom(tile):
        scale = min(394 / tile.shape[1], 296 / tile.shape[0])
        tile = cv2.resize(tile, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        canvas = np.full((300, 400, 3), 27, np.uint8)
        y, x = (300 - tile.shape[0]) // 2, (400 - tile.shape[1]) // 2
        canvas[y : y + tile.shape[0], x : x + tile.shape[1]] = tile
        return canvas

    panel = np.hstack(
        [cv2.resize(im, (800, 600)), np.vstack([zoom(raw), zoom(im[crop])])]
    )
    cv2.drawMarker(
        panel,
        (round(cx * 800 / w), round(cy * 600 / h)),
        (255, 255, 255),
        cv2.MARKER_DIAMOND,
        32,
        1,
    )
    header = np.full((64, 1200, 3), 24, np.uint8)
    cv2.putText(
        header,
        f"{kind}  {key}   |   {target[2] - target[0]:.1f} x {target[3] - target[1]:.1f} px",
        (14, 25),
        0,
        0.66,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        header,
        "Green: ground truth     Yellow: selected miss     Orange: predictions >= 0.25     Right: raw and marked detail",
        (14, 51),
        0,
        0.52,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([header, panel])


def build(name):
    folder = OUT / name
    dest = folder / "failure_analysis"
    dest.mkdir(exist_ok=True)
    targets = pd.read_csv(folder / "targets.csv")
    det = pd.read_csv(folder / "detections.csv")
    pred = json.loads((folder / "predictions.json").read_text())
    index = []
    for kind, errors in [
        ("FN", targets[targets.hit == 0]),
        ("FP", det[det.status == "FP"]),
    ]:
        for record in errors.to_dict("records"):
            key = record["id"]
            filename = f"{kind}_{key}_{record['index']}.jpg"
            marked = draw(key, pred[key], kind, record["index"])
            cv2.imwrite(str(dest / filename), marked, [cv2.IMWRITE_JPEG_QUALITY, 95])
            index.append(dict(image=filename, kind=kind, **record))
    pd.DataFrame(index).to_csv(folder / "errors.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=["split_b", "split_a", "coco_baseline"])
    build(parser.parse_args().name)
