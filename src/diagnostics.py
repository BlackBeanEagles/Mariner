"""Show evidence for the temporal redundancy comparison, without model scores."""

import cv2
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .prepare import MAN, OUT, DATA


def nearest(train, test):
    rows = []
    for r in test.itertuples():
        same = train.loc[train.sequence == r.sequence]
        if same.empty:
            continue
        t = same.loc[(same.frame - r.frame).abs().idxmin()]
        a, b = [
            cv2.imread(str(DATA / "images" / (k + ".jpg")), 0) for k in (r.id, t.id)
        ]
        rows.append(
            dict(
                test=r.id,
                train=t.id,
                gap=abs(t.frame - r.frame),
                gray_mae=cv2.absdiff(a, b).mean(),
            )
        )
    return pd.DataFrame(rows)


def main():
    dest = OUT / "visualizations"
    dest.mkdir(exist_ok=True)
    pairs = nearest(
        pd.read_csv(MAN / "split_a_train.csv"), pd.read_csv(MAN / "split_a_test.csv")
    )
    pairs.to_csv(OUT / "neighbors.csv", index=False)
    assert nearest(
        pd.read_csv(MAN / "split_b_train.csv"), pd.read_csv(MAN / "split_b_test.csv")
    ).empty
    triplets = pairs[pairs.gap <= 3].sort_values("gray_mae")
    print(triplets.gray_mae.describe())
    fig, axes = plt.subplots(3, 2, figsize=(10, 11), layout="constrained")
    fig.suptitle("Split A   /   Nearest same-sequence training frames", fontsize=17)
    for axrow, q in zip(axes, [0.25, 0.5, 0.75]):
        pair = triplets.iloc[round(q * (len(triplets) - 1))]
        for ax, part in zip(axrow, ["train", "test"]):
            key = pair[part]
            im = cv2.imread(str(DATA / "images" / (key + ".jpg")))
            ax.imshow(im[:, :, ::-1])
            ax.set_title(f"{part.upper()}    {key}", fontsize=10, loc="left")
            ax.axis("off")
    fig.savefig(dest / "neighbors.jpg", dpi=110)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    ob = pd.read_csv(OUT / "objects.csv")
    for s, color in [("b", "#006963"), ("a", "#d35221")]:
        ids = pd.read_csv(MAN / f"split_{s}_test.csv").id
        area = ob.loc[ob.id.isin(ids), "area"].sort_values()
        ax.step(
            area,
            np.arange(1, len(area) + 1) / len(area),
            label=f"Split {s.upper()}   ({len(area)} boxes)",
            lw=2,
            color=color,
        )
    ax.axvline(1024, ls=":", color="#55647c", label="Small-object cutoff")
    ax.set(
        xscale="log",
        xlabel="Box area in native square pixels",
        ylabel="Cumulative fraction",
        title="Test-set obstacle sizes",
        ylim=(0, 1.03),
    )
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    fig.savefig(dest / "areas.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    main()
