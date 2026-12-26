"""One-class COCO-style interpolated AP, plus fixed-threshold error matching."""

import numpy as np


def overlap(a, b):
    x, y = max(a[0], b[0]), max(a[1], b[1])
    r, s = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, r - x) * max(0, s - y)

    def area(box):
        return (box[2] - box[0]) * (box[3] - box[1])

    return intersection / (max(area(a) + area(b) - intersection, 1e-12))


def match(gt, pred, threshold=0.5, confidence=0.25):
    """Descending score assignment to the best unmatched GT in the same frame."""
    ranked = sorted(
        (
            (p[4], key, i, p)
            for key in gt
            for i, p in enumerate(pred[key])
            if p[4] >= confidence
        ),
        key=lambda x: -x[0],
    )
    found = set()
    results = []
    for score, key, i, p in ranked:
        iou, j = max(
            (
                (overlap(p, g["box"]), j)
                for j, g in enumerate(gt[key])
                if (key, j) not in found
            ),
            default=(0, -1),
        )
        hit = iou >= threshold
        if hit:
            found.add((key, j))
        results.append((score, key, i, j if hit else -1, iou))
    return results, found


def curve(gt, pred, threshold):
    rows, _ = match(gt, pred, threshold, 0)
    n = sum(map(len, gt.values()))
    if not n:
        return None, [], []
    hits = np.cumsum([j >= 0 for _, _, _, j, _ in rows])
    p = hits / np.arange(1, len(rows) + 1)
    r = hits / n
    env = np.maximum.accumulate(p[::-1])[::-1]
    indices = np.searchsorted(r, np.linspace(0, 1, 101))
    return float(np.r_[env, 0][indices].mean()), r, p


def calculate(gt, pred):
    ap = [curve(gt, pred, t / 100)[0] for t in range(50, 96, 5)]
    rows, found = match(gt, pred)
    tp = len(found)
    fp = len(rows) - tp
    fn = sum(map(len, gt.values())) - tp
    return dict(
        mAP50=ap[0],
        mAP50_95=np.mean(ap).item() if ap[0] is not None else None,
        TP=tp,
        FP=fp,
        FN=fn,
        precision=tp / max(1, tp + fp),
        recall=tp / max(1, tp + fn),
        F1=2 * tp / max(1, 2 * tp + fp + fn),
    )
