"""Evaluate cached CPU predictions independently of the training framework."""

import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .metrics import match, calculate, curve, overlap
from .prepare import MAN, OUT

MODELS = {
    "split_b": "B • whole sequences",
    "split_a": "A • random frames",
    "coco_baseline": "COCO • boat only",
}
COLORS = ["#006963", "#d35221", "#55647c"]


def analyse(name):
    folder = OUT / name
    s = "a" if name == "split_a" else "b"
    df = pd.read_csv(MAN / f"split_{s}_test.csv")
    lookup = {
        r["id"]: r["objects"] for r in json.loads((OUT / "sample.json").read_text())
    }
    pred = json.loads((folder / "predictions.json").read_text())
    gt = {k: lookup[k] for k in df.id}
    times = pd.read_csv(folder / "timings.csv")
    if set(gt) != set(pred) or list(times.id) != list(gt):
        raise ValueError("Test manifest mismatch")
    result = dict(model=name, split=s.upper(), **calculate(gt, pred))
    result.update(
        mean_ms=times.total.mean(),
        median_ms=times.total.median(),
        p95_ms=times.total.quantile(0.95),
        peak_sampled_RSS_MiB=times.rss_mb.max(),
    )
    for field in ["preprocess", "inference", "postprocess"]:
        result[field + "_ms"] = times[field].mean()
    seqs = []
    for seq, g in df.groupby("sequence"):
        seqs.append(
            dict(
                sequence=seq, frames=len(g), **calculate({k: gt[k] for k in g.id}, pred)
            )
        )
    pd.DataFrame(seqs).to_csv(folder / "sequence.csv", index=False)
    rows, hits = match(gt, pred)
    det, objects = [], []
    for score, k, i, j, _ in rows:
        best = max((overlap(pred[k][i], o["box"]) for o in gt[k]), default=0)
        det.append(
            dict(
                id=k,
                index=i,
                score=score,
                assigned=j,
                best_iou=best,
                status="TP" if j >= 0 else "FP",
            )
        )
    for k, items in gt.items():
        for j, o in enumerate(items):
            x, y, r, b = o["box"]
            best = max(
                (overlap(o["box"], p) for p in pred[k] if p[4] >= 0.25), default=0
            )
            score = max(
                (p[4] for p in pred[k] if overlap(o["box"], p) >= 0.5), default=0
            )
            objects.append(
                dict(
                    id=k,
                    index=j,
                    width=r - x,
                    height=b - y,
                    area=(r - x) * (b - y),
                    size="small" if (r - x) * (b - y) < 1024 else "larger",
                    edge=o["edge"],
                    hit=int((k, j) in hits),
                    best_iou=best,
                    best_overlapping_score=score,
                )
            )
    pd.DataFrame(det).to_csv(folder / "detections.csv", index=False)
    obs = pd.DataFrame(objects)
    obs.to_csv(folder / "targets.csv", index=False)
    for field in ["size", "edge"]:
        group = obs.groupby(field).hit.agg(["size", "sum", "mean"])
        group.columns = ["targets", "found", "recall"]
        group.to_csv(folder / f"{field}.csv")
    _, rec, prec = curve(gt, pred, 0.5)
    pd.DataFrame(dict(recall=rec, precision=prec)).to_csv(
        folder / "pr.csv", index=False
    )
    return result


def plots():
    figures = OUT / "visualizations"
    figures.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    for i, (name, display) in enumerate(MODELS.items()):
        folder = OUT / name
        d = pd.read_csv(folder / "pr.csv")
        axes[0].step(
            d.recall, d.precision, where="post", label=display, color=COLORS[i]
        )
        det = pd.read_csv(folder / "detections.csv")
        axes[1].hist(
            det.score,
            bins=np.linspace(0.25, 1, 16),
            histtype="step",
            linewidth=2,
            color=COLORS[i],
        )
        size = pd.read_csv(folder / "size.csv").set_index("size")
        axes[2].bar(
            np.arange(2) + (i - 1) * 0.25,
            size.loc[["small", "larger"], "recall"],
            width=0.24,
            color=COLORS[i],
        )
    axes[0].set(
        xlabel="Recall",
        ylabel="Precision",
        title="IoU ≥ 0.50",
        xlim=(0, 1),
        ylim=(0, 1.03),
    )
    axes[0].legend(fontsize=8)
    axes[1].set(
        xlabel="Score", ylabel="Detections", title="Confidence at operating point"
    )
    axes[2].set(
        xticks=[0, 1],
        xticklabels=["< 1,024 px²", "≥ 1,024 px²"],
        ylabel="Recall",
        title="Native box area",
        ylim=(0, 1),
    )
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    fig.savefig(figures / "comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    rows = [analyse(n) for n in MODELS]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "results.csv", index=False)
    summary = dict(results=rows, gap=rows[1]["mAP50"] - rows[0]["mAP50"])
    (OUT / "results_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False)
    )
    print(df.round(4).to_string(index=False))
    plots()
