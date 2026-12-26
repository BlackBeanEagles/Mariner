"""Collect portable training evidence and audit the two controlled runs."""

import hashlib
import json
import shutil
from pathlib import Path
import pandas as pd
import yaml
from .prepare import DATA, MAN, OUT, check, verify


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def archive():
    plan = yaml.safe_load(Path("configs/training.yaml").read_text())
    registry = pd.read_csv(OUT / "experiment_registry.csv")
    experiments = registry[registry.name.isin(["split_a", "split_b"])]
    assert len(experiments) == 2 and experiments.sha256.nunique() == 1
    assert experiments.sha256.iloc[0] == checksum(Path("yolov8n.pt"))
    both = []
    models = []
    for name in ["pilot", "split_b", "split_a"]:
        source = Path("runs") / name
        dest = OUT / name
        dest.mkdir(exist_ok=True)
        for f in ("args.yaml", "results.csv"):
            shutil.copyfile(source / f, dest / f)
        args = yaml.safe_load((dest / "args.yaml").read_text())
        if name == "pilot":
            continue
        for k, v in plan.items():
            if str(args[k]) != str(v):
                raise ValueError((k, args[k], v))
        both.append(
            {k: v for k, v in args.items() if k not in ["name", "data", "save_dir"]}
        )
        models.append(
            dict(
                name=name,
                **{
                    k: checksum(source / "weights" / (k + ".pt"))
                    for k in ("best", "last")
                },
            )
        )
    assert both[0] == both[1]
    (OUT / "checkpoint_hashes.json").write_text(json.dumps(models, indent=2))


def distributions():
    labels = {
        r["id"]: r["objects"] for r in json.loads((OUT / "sample.json").read_text())
    }
    stats = pd.read_csv(OUT / "frames.csv")
    boxes = pd.read_csv(OUT / "objects.csv")
    for r in stats.itertuples():
        verify(DATA / "labels" / (r.id + ".txt"), labels[r.id])
        assert checksum(DATA / "images" / (r.id + ".jpg")) == r.sha256
    rows = []
    for s in "ab":
        sets = {
            part: pd.read_csv(MAN / f"split_{s}_{part}.csv")
            for part in ["train", "val", "test"]
        }
        all_rows = pd.concat([v.assign(part=k) for k, v in sets.items()])
        assert all_rows.id.is_unique and set(all_rows.id) == set(labels)
        stats = stats.merge(
            all_rows[["id", "part"]].rename(columns={"part": s}),
            on="id",
            validate="one_to_one",
        )
        train = sets["train"]
        for part, m in sets.items():
            images = stats[stats.id.isin(m.id)]
            objects = boxes[boxes.id.isin(m.id)]
            adjacent = sum(
                (
                    (train.sequence == r.sequence)
                    & ((train.frame - r.frame).abs() <= 3)
                    & (train.id != r.id)
                ).any()
                for r in m.itertuples()
            )
            rows.append(
                dict(
                    split=s,
                    part=part,
                    sequences=m.sequence.nunique(),
                    images=len(m),
                    close_train=adjacent,
                    empty=images["empty"].sum(),
                    objects=len(objects),
                    small=objects.tiny.sum(),
                    area_median=objects.area.median(),
                    brightness=images.brightness.mean(),
                    contrast=images.contrast.mean(),
                    laplacian_median=images.laplacian_variance.median(),
                )
            )
    check(stats)
    pd.DataFrame(rows).to_csv(OUT / "distribution.csv", index=False)


if __name__ == "__main__":
    distributions()
    archive()
