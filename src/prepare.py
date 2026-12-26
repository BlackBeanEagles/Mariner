"""Generate both experiments from the same inspected sample and verify round trips."""

import hashlib
import json
import shutil
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from .audit import OUT, W, H, source

DATA = Path("data/processed")
MAN = Path("manifests")
PARTS = ["train", "val", "test"]
# Fixed using label coverage, before model scoring. Numbers refer to source start IDs.
HOLD = {
    "val": {"kope67-74432", "kope71-11520", "kope75-13780", "kope81-6800"},
    "test": {"kope67-4500", "kope71-17650", "kope75-21500", "kope81-4330"},
}


def yolo(box):
    x, y, r, b = box
    if not (0 <= x < r <= W and 0 <= y < b <= H):
        raise ValueError(box)
    return [(x + r) / (2 * W), (y + b) / (2 * H), (r - x) / W, (b - y) / H]


def verify(path, objects):
    lines = path.read_text().splitlines()
    if len(lines) != len(objects) or len(lines) != len(set(lines)):
        raise ValueError(path)
    for line, obj in zip(lines, objects):
        c, x, y, w, h = map(float, line.split())
        if c != 0 or not (0 < x < 1 and 0 < y < 1 and 0 < w <= 1 and 0 < h <= 1):
            raise ValueError(line)
        np.testing.assert_allclose(
            [(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H],
            obj["box"],
            rtol=0,
            atol=1e-5,
        )


def split(df):
    df = df.copy()
    rng = np.random.default_rng(42)
    df["a"] = "train"
    df["b"] = "train"
    for seq, g in df.groupby("sequence"):
        if len(g) != 18:
            raise ValueError(seq)
        order = rng.permutation(g.index)
        df.loc[order[:3], "a"] = "val"
        df.loc[order[3:6], "a"] = "test"
        name, _, start, _ = seq.split("-")
        for part, ids in HOLD.items():
            if f"{name}-{int(start)}" in ids:
                df.loc[g.index, "b"] = part
    # Move 12 randomly chosen validation/test rows into training to match B counts.
    for part in PARTS[1:]:
        seqs = rng.choice(df.sequence.unique(), 12, replace=False)
        for seq in seqs:
            ix = df[(df.sequence == seq) & (df.a == part)].index
            df.loc[rng.choice(ix), "a"] = "train"
    check(df)
    return df


def check(df):
    if df.id.duplicated().any() or df.sha256.duplicated().any():
        raise ValueError("Frame collision")
    if df.groupby("sequence").b.nunique().max() != 1:
        raise ValueError("Sequence leakage")
    for s in "ab":
        if df[s].value_counts().to_dict() != {"train": 360, "val": 72, "test": 72}:
            raise ValueError("Invalid allocation")


def main():
    for p in (DATA / "images", DATA / "labels", MAN):
        p.mkdir(parents=True, exist_ok=True)
    df = split(pd.read_csv(OUT / "frames.csv"))
    rows = {r["id"]: r for r in json.loads((OUT / "sample.json").read_text())}
    for rec in df.itertuples():
        row = rows[rec.id]
        img = DATA / "images" / (rec.id + ".jpg")
        shutil.copyfile(source(row), img)
        if hashlib.sha256(img.read_bytes()).hexdigest() != rec.sha256:
            raise ValueError(img)
        path = DATA / "labels" / (rec.id + ".txt")
        path.write_text(
            "".join(
                "0 " + " ".join(f"{v:.10f}" for v in yolo(o["box"])) + "\n"
                for o in row["objects"]
            )
        )
        verify(path, row["objects"])
    for s in "ab":
        cfg = dict(path=str(DATA.resolve()), nc=1, names=["obstacle"])
        for part in PARTS:
            subset = df[df[s] == part]
            name = f"split_{s}_{part}"
            subset[["id", "sequence", "frame", "sha256", "obstacles"]].to_csv(
                MAN / (name + ".csv"), index=False
            )
            subset[["sequence"]].drop_duplicates().to_csv(
                MAN / (name + "_sequences.csv"), index=False
            )
            cfg[part] = name + ".txt"
            (DATA / cfg[part]).write_text(
                "".join(f"./images/{k}.jpg\n" for k in subset.id)
            )
        (DATA / f"{s}.yaml").write_text(yaml.safe_dump(cfg))
    summary = "\n".join(
        str(
            df.groupby(s).agg(
                {
                    "id": "size",
                    "sequence": "nunique",
                    "obstacles": "sum",
                    "empty": "sum",
                }
            )
        )
        for s in "ab"
    )
    print(summary)
    (OUT / "validation.txt").write_text(
        "All hashes, class IDs, row counts, box round trips and partitions passed.\n"
        + summary
    )


if __name__ == "__main__":
    main()
