"""Regression checks on exported evidence without rerunning the benchmark."""

import json
import unittest
from pathlib import Path
import pandas as pd
from src.evidence import checksum

OUT = Path("reports/phase5")


class ExportTests(unittest.TestCase):
    def test_operating_point(self):
        results = json.loads((OUT / "summary.json").read_text())
        pair = results["operating_point"]
        self.assertEqual(pair["unpaired"], 0)
        self.assertEqual(pair["matched"], 71)
        self.assertGreater(pair["min_iou"], 0.999)
        self.assertLess(pair["max_score"], 1e-4)
        self.assertLess(pair["max_corner_px"], 0.01)
        for row in results["results"]:
            for metric, value in results["phase4_metrics"].items():
                self.assertAlmostEqual(row[metric], value, places=8)

    def test_protocol(self):
        path = Path("manifests/split_b_test.csv")
        settings = json.loads((OUT / "settings.json").read_text())
        self.assertEqual(settings["manifest_sha256"], checksum(path))
        self.assertEqual(settings["provider"], ["CPUExecutionProvider"])
        ids = pd.read_csv(path).id.tolist()
        timing = pd.read_csv(OUT / "timings.csv")
        self.assertEqual(len(timing), 2 * 4 * len(ids))
        for name in ["pytorch", "onnx"]:
            for trial in range(1, 5):
                rows = timing[(timing.runtime == name) & (timing.trial == trial)]
                self.assertEqual(list(rows.id), ids)
                self.assertTrue((rows.total_ms > 0).all())

    @unittest.skipUnless(
        Path("runs/split_b/weights/best.onnx").exists(), "local graph unavailable"
    )
    def test_graph(self):
        record = json.loads((OUT / "export.json").read_text())
        self.assertEqual(
            checksum(Path("runs/split_b/weights/best.onnx")), record["onnx_sha256"]
        )
        self.assertEqual(record["inputs"][0]["shape"], [1, 3, 640, 640])
        self.assertEqual(record["outputs"][0]["shape"], [1, 5, 8400])
