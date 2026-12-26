"""Legacy synthetic fixture reader. Real rectified data uses src.audit."""

import io
import json
import random
import re
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd
from scipy.io import loadmat

from .annotation_inspection import describe
from .dataset_statistics import metrics
from .modd2 import FILES
from .temporal_analysis import History


def index(z, folder, suffix):
    result = {}
    for name in z.namelist():
        p = PurePosixPath(name)
        if "__MACOSX" in p.parts or p.parent.name != folder:
            continue
        if not re.fullmatch(r"[0-9]{8}L\." + suffix, p.name):
            continue
        key = (p.parent.parent.name, int(p.stem[:-1]))
        if key in result:
            raise ValueError(f"Repeated sequence/frame {key}")
        result[key] = name
    if not result:
        raise ValueError(f"No {folder} entries in {z.filename}. Inspect inventory.")
    return result


def boxes(raw):
    mat = loadmat(io.BytesIO(raw), struct_as_record=False, squeeze_me=False)
    record = mat["annotations"].item()
    for group in ("largeobjects", "smallobjects"):
        arr = np.asarray(getattr(record, group))
        if not arr.size:
            continue
        if arr.ndim != 2 or arr.shape[1] != 4:
            raise ValueError(f"{group} shape {arr.shape}")
        for box in arr:
            yield group, tuple(map(float, box))


def audit(folder: Path, out: Path, seed=42):
    out.mkdir(exist_ok=True, parents=True)
    samples = out / "annotation_samples"
    samples.mkdir(exist_ok=True)
    frames, objects, issues, schema = [], [], [], {}
    with ZipFile(folder / FILES[0]) as gt, ZipFile(folder / FILES[1]) as images:
        labels = index(gt, "ground_truth", "mat")
        photos = index(images, "frames", "jpg")
        common = sorted(labels.keys() & photos.keys())
        for key in sorted(labels.keys() ^ photos.keys()):
            issues.append(
                (*key, "missing image" if key in labels else "missing annotation")
            )
        picks = set(random.Random(seed).sample(common, min(20, len(common))))
        previous = None
        for seq, frame in common:
            key = seq, frame
            if seq != previous:
                history = History()
                previous = seq
                ordinal = 0
            row = dict(
                sequence=seq,
                frame=frame,
                image=photos[key],
                mat=labels[key],
                ordinal=ordinal,
                stride3=ordinal % 3 == 0,
            )
            ordinal += 1
            try:
                im = cv2.imdecode(
                    np.frombuffer(images.read(photos[key]), np.uint8), cv2.IMREAD_COLOR
                )
                gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
                h, w = gray.shape
                raw = gt.read(labels[key])
                if seq not in schema:
                    schema[seq] = {
                        k: describe(v)
                        for k, v in loadmat(io.BytesIO(raw)).items()
                        if not k.startswith("__")
                    }
                annotations = list(boxes(raw))
            except Exception as exc:
                issues.append((*key, str(exc)))
                history = History()
                continue
            row.update(
                width=w,
                height=h,
                obstacles=len(annotations),
                **metrics(gray),
                **history.measure(gray),
            )
            frames.append(row)
            seen = set()
            for group, box in annotations:
                x, y, r, b = box
                bw, bh = r - x, b - y
                if box in seen or not (0 <= x < r <= w and 0 <= y < b <= h):
                    issues.append((*key, f"duplicate or invalid: {group} {box}"))
                seen.add(box)
                objects.append(
                    (
                        seq,
                        frame,
                        group,
                        x,
                        y,
                        r,
                        b,
                        bw,
                        bh,
                        bw * bh,
                        bw / bh if bh > 0 else None,
                    )
                )
                if key in picks and np.isfinite(box).all() and max(map(abs, box)) < 1e6:
                    color = (255, 255, 0) if group == "largeobjects" else (0, 180, 255)
                    cv2.rectangle(
                        im, (round(x), round(y)), (round(r), round(b)), color, 2
                    )
            if key in picks:
                if not cv2.imwrite(str(samples / f"{seq}_{frame:08d}L.png"), im):
                    raise IOError("Unable to save preview")
    (out / "schema.json").write_text(json.dumps(schema, indent=2))
    pd.DataFrame(issues, columns=["sequence", "frame", "issue"]).to_csv(
        out / "issues.csv", index=False
    )
    df = pd.DataFrame(frames)
    df.to_csv(out / "frames.csv", index=False)
    obj = pd.DataFrame(
        objects,
        columns="sequence frame group x1 y1 x2 y2 width height area aspect".split(),
    )
    obj.to_csv(out / "objects.csv", index=False)
    if df.empty:
        raise ValueError("No readable image/annotation pairs. Inspect issues.csv")
    stats = df.groupby("sequence").obstacles.agg(["size", "sum", "mean"])
    stats.columns = ["frames", "obstacles", "mean_obstacles"]
    stats["empty"] = df.obstacles.eq(0).groupby(df.sequence).sum()
    stats["positive"] = stats.frames - stats["empty"]
    for col in ("brightness", "contrast", "laplacian_variance", "mad_1", "mad_3"):
        if col in df:
            stats[col] = df.groupby("sequence")[col].mean()
    if not obj.empty:
        stats = stats.join(
            obj.groupby("sequence")[["width", "height", "aspect"]].mean()
        )
        stats = stats.join(
            obj.groupby(["sequence", "group"]).size().unstack(fill_value=0)
        )
        obj.groupby("sequence").area.describe().to_csv(out / "area.csv")
    for col in ("smallobjects", "largeobjects"):
        stats[col] = stats[col].fillna(0).astype(int) if col in stats else 0
    stats.to_csv(out / "dataset_inventory.csv")
    return len(stats), len(frames), len(objects), len(issues)


if __name__ == "__main__":
    raise SystemExit("Use python -m src.audit for the released rectified data.")
