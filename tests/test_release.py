"""Offline checks for the artifacts a reviewer receives in a clean checkout."""

import csv
import hashlib
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class Submission(unittest.TestCase):
    def test_splits(self):
        total = None
        for split in "ab":
            groups = []
            hashes = set()
            for part, count in (("train", 360), ("val", 72), ("test", 72)):
                stem = f"manifests/split_{split}_{part}"
                items = rows(stem + ".csv")
                self.assertEqual(len(items), count)
                hashes.update(i["sha256"] for i in items)
                seqs = {i["sequence"] for i in items}
                self.assertEqual(
                    seqs, {i["sequence"] for i in rows(stem + "_sequences.csv")}
                )
                groups.append(seqs)
            self.assertEqual(len(hashes), 504)
            if split == "a":
                self.assertEqual(len(set.intersection(*groups)), 28)
                total = hashes
            else:
                self.assertEqual(total, hashes)
                self.assertEqual([len(s) for s in groups], [20, 4, 4])
                self.assertEqual(len(set.union(*groups)), 28)

    def test_failure_citations(self):
        frames = {r["id"] for r in rows("manifests/split_b_test.csv")}
        errors = {r["image"]: r for r in rows("reports/split_b/errors.csv")}
        failures = json.loads(
            (ROOT / "reports/failures.json").read_text(encoding="utf8")
        )
        readme = (ROOT / "README.md").read_text(encoding="utf8")
        self.assertEqual(len(failures), 5)
        self.assertEqual(len({f["file"] for f in failures}), 5)
        for f in failures:
            record = errors[f["file"]]
            self.assertEqual(record["kind"], f["kind"])
            self.assertIn(record["id"], frames)
            self.assertEqual(record["id"], f"{f['sequence']}_{f['frame']:08d}L")
            self.assertIn(f"`{f['sequence']}` · {f['frame']}L", readme)

    def test_runtime_inputs(self):
        meta = json.loads((ROOT / "reports/phase5/export.json").read_bytes())
        graph = (ROOT / "runs/split_b/weights/best.onnx").read_bytes()
        self.assertEqual(hashlib.sha256(graph).hexdigest(), meta["onnx_sha256"])
        for name in (
            "samples/marker.jpg",
            "samples/marker.mp4",
            "gateway.conf",
            "service/web/index.html",
        ):
            self.assertGreater((ROOT / name).stat().st_size, 0)
