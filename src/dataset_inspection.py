"""Discover sequence pairs and audit all images before interpreting boxes."""

import argparse
import json
from pathlib import Path
import re
import cv2
import pandas as pd

from .acquire import RAW, ROOT
from .annotation_inspection import inspect_mat
from .dataset_statistics import metrics
from .temporal_analysis import History


def natural(path):
    return [
        int(t) if t.isdigit() else t.lower()
        for t in re.split(r"(\d+)", path.as_posix())
    ]


def audit(base: Path, out: Path):
    if not base.is_dir():
        raise FileNotFoundError(base)
    pairs = {}
    for p in base.rglob("*"):
        if "__MACOSX" in p.parts:
            continue
        if (p.name.lower() == "gt.mat" and p.is_file()) or (
            p.name.lower() == "images" and p.is_dir()
        ):
            pairs.setdefault(p.parent, {})[p.name.lower()] = p
    rows, inventory, structures = [], [], {}
    for folder in sorted(pairs, key=natural):
        seq = folder.relative_to(base).as_posix()
        pair = pairs[folder]
        issues = []
        if "gt.mat" in pair:
            try:
                structures[seq] = inspect_mat(pair["gt.mat"])
            except Exception as exc:
                issues.append(f"gt.mat: {exc}")
        else:
            issues.append("missing gt.mat")
        paths = (
            sorted(
                (
                    p
                    for p in pair["images"].rglob("*")
                    if p.is_file()
                    and p.suffix.lower()
                    in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
                    and not p.name.startswith("._")
                ),
                key=natural,
            )
            if "images" in pair
            else []
        )
        if not paths:
            issues.append("no images")
        history = History()
        numbers = []
        for i, p in enumerate(paths):
            gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            row = dict(
                sequence=seq,
                ordinal=i,
                file=p.relative_to(base).as_posix(),
                stride3=i % 3 == 0,
                **history.measure(gray),
            )
            digits = re.findall(r"\d+", p.stem)
            if digits:
                row["filename_index"] = int(digits[-1])
                numbers.append(row["filename_index"])
            if gray is None or gray.shape != (480, 640):
                issues.append(f"unreadable or unexpected size: {p.name}")
            else:
                row.update(metrics(gray))
            rows.append(row)
        if len(numbers) == len(paths) and any(
            y - x != 1 for x, y in zip(numbers, numbers[1:])
        ):
            issues.append("inspect filename index gaps or repeats")
        inventory.append(
            dict(
                sequence=seq,
                images=len(paths),
                mat_readable=seq in structures,
                issues=" | ".join(issues),
            )
        )
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(inventory).to_csv(out / "dataset_inventory.csv", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(out / "frames.csv", index=False)
    for col in ["brightness", "contrast", "laplacian_variance", "mad_1", "mad_3"]:
        if col in df:
            df.groupby("sequence")[col].describe().to_csv(out / f"{col}.csv")
    (out / "mat_structure.json").write_text(
        json.dumps(structures, indent=2), encoding="utf8"
    )
    return len(inventory), len(rows), sum(bool(i["issues"]) for i in inventory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RAW / "modd_v1")
    args = parser.parse_args()
    if not args.root.is_dir():
        raise SystemExit("MODD v1 missing. Run python -m src.acquire first.")
    counts = audit(args.root, ROOT / "reports/dataset_statistics")
    print("Sequences, images, flagged sequences:", counts)
    if counts != (12, 4454, 0):
        raise SystemExit(
            "Inventory differs from expected values. Review before conversion."
        )
