"""Build a local evidence viewer. No dataset images are embedded in the tracked code."""

import json
import shutil
from html import escape
import pandas as pd
from .prepare import OUT


def main():
    folder = OUT / "failure_analysis"
    folder.mkdir(exist_ok=True)
    rows = json.loads((OUT / "failures.json").read_text())
    errors = pd.read_csv(OUT / "split_b/errors.csv")
    results = pd.read_csv(OUT / "results.csv")
    if len(rows) != 5 or len({r["file"] for r in rows}) != 5:
        raise ValueError("Expected five distinct reviews")
    cards = []
    for i, row in enumerate(rows, 1):
        name = row["file"]
        if name not in set(errors.image):
            raise ValueError("Captions no longer correspond to this run")
        shutil.copyfile(OUT / "split_b/failure_analysis" / name, folder / name)
        cards.append(f"""<article><small>{i:02} / 05 &nbsp; · &nbsp; {row["kind"]} &nbsp; · &nbsp;
        {row["sequence"]} / {row["frame"]}L</small><h2>{escape(row["title"])}</h2>
        <img src="failure_analysis/{name}" alt="{escape(row["title"])}"><p>{escape(row["caption"])}</p></article>""")
    stats = []
    for r in results.itertuples():
        stats.append(
            f"<tr><td>{r.model}</td><td>{r.mAP50:.2%}</td><td>{r.precision:.2%}</td>"
            f"<td>{r.recall:.2%}</td><td>{r.FN}</td><td>{r.mean_ms:.2f}</td></tr>"
        )
    html = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Mariner AI | MODD2 evaluation</title><style>
    body{margin:0;background:#eff4f4;color:#102c36;font:17px/1.55 system-ui}
    main{max-width:980px;margin:auto;padding:5vw 3vw}article,section{background:white;margin:24px 0;padding:3.4%;break-inside:avoid}
    h1,h2{line-height:1.1;letter-spacing:-.035em}h1{font-size:clamp(34px,5vw,58px);margin:.3em 0}
    small{color:#007066;font:600 14px/1.5 monospace}img,table{width:100%}table{border-collapse:collapse}
    th,td{padding:.65em;text-align:right;border-bottom:1px solid #cedadb}td:first-child,th:first-child{text-align:left}
    tr:nth-child(2){background:#e5f7f1}p{max-width:78ch}div{overflow:auto}
    </style><main><small>MARINER AI &nbsp; / &nbsp; CV-1 &nbsp; / &nbsp; MODD2</small>
    <h1>Detection on unseen sequences</h1>
    <p>Four held-out clips, 72 frames and 121 labeled obstacles. At confidence 0.25 the sequence model missed 75 targets, including 67 smaller than 1,024 square pixels.</p>
    <section><div><table><tr><th>Run</th><th>mAP50</th><th>Precision</th><th>Recall</th><th>Misses</th><th>CPU ms</th></tr>"""
    html += (
        "".join(stats)
        + """</table></div><p>COCO uses the same B test images. Split A uses its own random-frame test set. Times are batch-one means on the i7-13700HX.</p>
    <img src="visualizations/comparison.png" alt="Precision recall, confidence distributions and recall by object size"></section>
    <h2>Five errors from Split B</h2><p>Each image shows the scene at left and the unmarked and annotated crops at right. Causes are hypotheses. No test labels or thresholds were changed.</p>"""
    )
    html += (
        "".join(cards)
        + """<section><h2>Why the random split differs</h2><p>56 of 72 random test frames are within three frames of training data. The three pairs below represent the lower quartile, median and upper quartile of grayscale differences among close pairs.</p><img src="visualizations/neighbors.jpg" alt="Three near-neighbor pairs">
    <img src="visualizations/areas.png" alt="Test object size comparison"></section></main></html>"""
    )
    (OUT / "review.html").write_text(html, encoding="utf8")


if __name__ == "__main__":
    main()
