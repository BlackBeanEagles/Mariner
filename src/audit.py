"""Profile every left annotation and produce review images for the selected frames."""

import io
import json
import hashlib
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from scipy.io import loadmat
from .fetch import DIR, GT, VIDEO, ZipFile
from .sample import members
from .dataset_statistics import metrics

OUT = Path("reports")
W, H = 1278, 958


def clean(xywh, width=W, height=H):
    """One-based continuous top-left and extents to clipped half-open image coordinates."""
    x, y, w, h = map(float, xywh)
    a = np.array([x - 1, y - 1, x - 1 + w, y - 1 + h])
    if not np.isfinite(a).all() or w <= 0 or h <= 0:
        return None, "invalid"
    b = np.clip(a, 0, [width, height, width, height])
    if b[0] >= b[2] or b[1] >= b[3]:
        return None, "outside"
    return b.tolist(), "clipped" if (a != b).any() else ""


def parse(mat, key, changes):
    d = loadmat(io.BytesIO(mat), simplify_cells=True)["annotations"]
    edge = np.asarray(d["sea_edge"]).reshape(-1, 2)
    objects = []
    seen = set()
    for source in np.asarray(d["obstacles"]).reshape(-1, 4):
        box, flag = clean(source)
        if box and tuple(box) in seen:
            flag, box = "duplicate", None
        if flag:
            changes.append([key, flag, *source, str(box)])
        if box:
            seen.add(tuple(box))
            x, y, r, b = box
            # Estimate sea-edge intersection using available polyline vertices and endpoints.
            cols = np.r_[
                x + 1, r + 1, edge[(edge[:, 0] > x + 1) & (edge[:, 0] < r + 1), 0]
            ]
            order = edge[:, 0].argsort()
            above = np.interp(cols, edge[order, 0], edge[order, 1]).max() >= y + 1
            objects.append(dict(box=box, edge="crossing" if above else "below"))
    return objects


def profile():
    OUT.mkdir(exist_ok=True)
    selected = {
        Path(m.filename).parts[1] + "_" + Path(m.filename).stem for m in members()
    }
    with ZipFile(DIR / VIDEO) as v:
        images = {
            Path(p).parts[1] + "_" + Path(p).stem
            for p in v.namelist()
            if p.endswith("L.jpg")
        }
    records, changes, frames = [], [], []
    with ZipFile(DIR / GT) as z:
        for path in sorted(z.namelist()):
            if not path.endswith("L.mat"):
                continue
            seq = path.split("/")[1]
            stem = Path(path).stem
            key = seq + "_" + stem
            obs = parse(z.read(path), key, changes)
            records.append(
                dict(
                    sequence=seq,
                    frame=int(stem[:-1]),
                    id=key,
                    available=key in images,
                    sampled=key in selected,
                    count=len(obs),
                    empty=not obs,
                )
            )
            if key in selected:
                frames.append(
                    dict(id=key, sequence=seq, frame=int(stem[:-1]), objects=obs)
                )
    if len(frames) != 504:
        raise ValueError(len(frames))
    df = pd.DataFrame(records)
    df.to_csv(OUT / "annotation_index.csv", index=False)
    print(df.groupby("sequence")[["available", "sampled", "count", "empty"]].sum())
    corrections = pd.DataFrame(
        changes, columns="id action x y width height corrected".split()
    )
    corrections["sampled"] = corrections.id.isin(selected)
    corrections.to_csv(OUT / "corrections.csv", index=False)
    print(corrections.groupby(["sampled", "action"]).size())
    (OUT / "sample.json").write_text(json.dumps(frames, indent=1))


def source(row):
    return DIR / row["sequence"] / f"{row['frame']:08d}L.jpg"


def review():
    samples = OUT / "annotation_samples"
    samples.mkdir(exist_ok=True)
    rows = json.loads((OUT / "sample.json").read_text())
    rng = np.random.default_rng(42)
    choices = set(rng.choice(len(rows), 20, replace=False))
    choices.update(
        rng.choice([i for i, r in enumerate(rows) if r["objects"]], 20, replace=False)
    )
    tiles, stats, boxes = [], [], []
    prev = {}
    for i, row in enumerate(rows):
        file = source(row)
        im = cv2.imread(str(file))
        if im is None or im.shape[:2] != (H, W):
            raise ValueError(file)
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        seq = row["sequence"]
        frame = row["frame"]
        gap = frame - prev[seq][0] if seq in prev else None
        mad = cv2.absdiff(gray, prev[seq][1]).mean() if gap else None
        prev[seq] = (frame, gray)
        obs = row["objects"]
        stats.append(
            dict(
                id=row["id"],
                sequence=seq,
                frame=frame,
                sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                gap=gap,
                mad=mad,
                obstacles=len(obs),
                empty=not obs,
                **metrics(gray),
            )
        )
        for obj in obs:
            x, y, r, b = obj["box"]
            w, h = r - x, b - y
            boxes.append(
                dict(
                    id=row["id"],
                    sequence=seq,
                    width=w,
                    height=h,
                    area=w * h,
                    aspect=w / h,
                    edge=obj["edge"],
                    tiny=w * h < 1024,
                )
            )
            if i in choices:
                cv2.rectangle(
                    im, (round(x), round(y)), (round(r), round(b)), (0, 215, 255), 3
                )
        if i in choices:
            cv2.imwrite(str(samples / (row["id"] + ".png")), im)
            tile = cv2.resize(im, (320, 240), interpolation=cv2.INTER_AREA)
            cv2.putText(
                tile,
                f"{seq[:6]} {frame} ({len(obs)})",
                (5, 22),
                0,
                0.52,
                (20, 20, 20),
                2,
            )
            tiles.append(tile)
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    for k in range(0, len(tiles), 20):
        cv2.imwrite(
            str(samples / f"grid{k}.jpg"),
            np.vstack(
                [
                    np.hstack(tiles[j : j + 4])
                    for j in range(k, min(k + 20, len(tiles)), 4)
                ]
            ),
        )
    df = pd.DataFrame(stats)
    if df.sha256.duplicated().any():
        raise ValueError("Duplicate frame content")
    df.to_csv(OUT / "frames.csv", index=False)
    ob = pd.DataFrame(boxes)
    ob.to_csv(OUT / "objects.csv", index=False)
    summary = df.groupby("sequence").agg(
        frames=("frame", "size"),
        empty=("empty", "sum"),
        objects=("obstacles", "sum"),
        per_frame=("obstacles", "mean"),
        brightness=("brightness", "mean"),
        contrast=("contrast", "mean"),
        blur_proxy=("laplacian_variance", "mean"),
    )
    summary["positive"] = summary.frames - summary["empty"]
    summary.join(
        ob.groupby("sequence")[["width", "height", "aspect", "tiny"]].mean()
    ).join(ob.groupby("sequence").area.describe().add_prefix("area_")).join(
        pd.crosstab(ob.sequence, ob.edge)
    ).to_csv(OUT / "dataset_inventory.csv")
    print(summary.round(1).to_string())
    print(
        df["empty"].sum(),
        len(ob),
        ob.tiny.mean(),
        ob.edge.value_counts(),
        df.groupby(df.gap == 3).mad.mean(),
    )


if __name__ == "__main__":
    profile()
    review()
