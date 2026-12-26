import unittest
import pandas as pd
import tempfile
from pathlib import Path
from src.prepare import yolo, verify, check, split
from src.metrics import calculate


class Experiments(unittest.TestCase):
    def test_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.txt"
            box = [0, 1, 22.5, 33]
            p.write_text("0 " + " ".join(map(str, yolo(box))))
            verify(p, [dict(box=box)])
            p.write_text("1 0 0 0 0")
            with self.assertRaises(ValueError):
                verify(p, [dict(box=box)])
            p.write_text("")
            verify(p, [])

    def test_split(self):
        a = split(pd.read_csv("reports/frames.csv"))
        self.assertTrue(a.equals(split(pd.read_csv("reports/frames.csv"))))
        a.loc[0, "b"] = "train"
        with self.assertRaises(ValueError):
            check(a)

    def test_ap(self):
        gt = {"a": [dict(box=[0, 0, 10, 10])], "b": []}
        det = [0, 0, 10, 10, 0.9]
        self.assertEqual(calculate(gt, {"a": [det], "b": []})["mAP50"], 1)
        r = calculate(gt, {"a": [det, det], "b": [[0, 0, 1, 1, 0.95]]})
        self.assertEqual((r["TP"], r["FP"], r["FN"]), (1, 2, 0))
        self.assertEqual(r["mAP50"], 0.5)
        self.assertEqual(calculate(gt, {"a": [], "b": []})["FN"], 1)

    def test_threshold_inclusive(self):
        result = calculate(
            {"a": [dict(box=[0, 0, 10, 10])]}, {"a": [[0, 0, 5, 10, 0.25]]}
        )
        self.assertEqual(result["TP"], 1)

    def test_empty_ground_truth(self):
        self.assertIsNone(calculate({"a": []}, {"a": []})["mAP50"])
