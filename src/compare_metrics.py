"""Check agreement and compare latency on saved paired CPU runs."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from .metrics import calculate, overlap
from .crosscheck import verify

OUT = Path("reports/phase5")


def agreement(a, b, cutoff):
    pairs = []
    unmatched = 0
    if list(a) != list(b):
        raise ValueError("IDs differ")
    for key in a:
        left = [p for p in a[key] if p[4] >= cutoff]
        right = [p for p in b[key] if p[4] >= cutoff]
        unmatched += abs(len(left) - len(right))
        if not left or not right:
            continue
        matrix = np.array([[overlap(x, y) for y in right] for x in left])
        rows, cols = linear_sum_assignment(matrix, maximize=True)
        for i, j in zip(rows, cols):
            diff = np.abs(np.subtract(left[i], right[j]))
            pairs.append((matrix[i, j], max(diff[:4]), diff[4]))
    return dict(
        matched=len(pairs),
        unpaired=unmatched,
        min_iou=min(p[0] for p in pairs),
        max_corner_px=float(max(p[1] for p in pairs)),
        max_score=float(max(p[2] for p in pairs)),
    )


def main():
    times = pd.read_csv(OUT / "timings.csv")
    manifest = pd.read_csv("manifests/split_b_test.csv")
    truth = {
        r["id"]: r["objects"]
        for r in json.loads(Path("reports/sample.json").read_text())
    }
    gt = {k: truth[k] for k in manifest.id}
    results = []
    pred = {}
    for name in ["pytorch", "onnx"]:
        subset = times[times.runtime == name]
        if len(subset) != 4 * len(gt) or list(subset.id) != list(gt) * 4:
            raise ValueError("Unexpected timing rows")
        pred[name] = json.loads((OUT / name / "predictions.json").read_text())
        if list(pred[name]) != list(gt):
            raise ValueError("Prediction IDs differ")
        verify("phase5/" + name)
        results.append(
            dict(
                runtime=name,
                **calculate(gt, pred[name]),
                mean_ms=subset.total_ms.mean(),
                median_ms=subset.total_ms.median(),
                p95_ms=subset.total_ms.quantile(0.95),
                preprocess_ms=subset.pre_ms.mean(),
                inference_ms=subset.forward_ms.mean(),
                postprocess_ms=subset.post_ms.mean(),
                fps=1000 / subset.total_ms.mean(),
            )
        )
    a, b = results
    prior = json.loads(Path("reports/split_b/predictions.json").read_text())
    raw = pd.read_csv(OUT / "raw_deltas.csv")
    summary = dict(
        results=results,
        speedup=a["mean_ms"] / b["mean_ms"],
        latency_reduction_pct=100 * (1 - b["mean_ms"] / a["mean_ms"]),
        delta_ap50_points=100 * (b["mAP50"] - a["mAP50"]),
        phase4_metrics=calculate(gt, prior),
        vs_phase4=agreement(prior, pred["pytorch"], 0.25),
        operating_point=agreement(pred["pytorch"], pred["onnx"], 0.25),
        all_scores=agreement(pred["pytorch"], pred["onnx"], 0.001),
        max_raw_xywh=float(raw.max_xywh_px.max()),
        max_raw_score=float(raw.max_score.max()),
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    pd.DataFrame(results).to_csv(OUT / "results.csv", index=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
