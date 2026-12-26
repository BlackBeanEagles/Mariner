"""Generated fixtures exercise code only. They are not part of any experiment."""

import io
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile, BadZipFile
import cv2
import numpy as np
import pandas as pd
from scipy.io import savemat
from requests import Response

from src.inspect_modd2 import audit, boxes
from src.modd2 import FILES, download, inventory


def matlab(points):
    data = io.BytesIO()
    savemat(
        data,
        dict(
            annotations=dict(
                largeobjects=np.array(points), smallobjects=np.empty((0, 4))
            )
        ),
    )
    return data.getvalue()


class Inspection(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.out = self.base / "out"

    def make(self, bad=False):
        with (
            ZipFile(self.base / FILES[0], "w") as gt,
            ZipFile(self.base / FILES[1], "w") as images,
        ):
            for i in range(24):
                name = f"seq{i // 6}/{i % 6:08d}L"
                seq, stem = name.split("/")
                points = [[4, 6, 20, 22]] if i % 2 else []
                if bad and i == 2:
                    points = [[0, 0, 44, 22]]
                gt.writestr(
                    f"annotationsV2/{seq}/ground_truth/{stem}.mat", matlab(points)
                )
                if bad and i == 3:
                    continue
                im = np.full((32, 32, 3), i, dtype=np.uint8)
                images.writestr(
                    f"video_data/{seq}/frames/{stem}.jpg",
                    cv2.imencode(".jpg", im)[1].tobytes(),
                )

    def test_audit(self):
        self.make()
        self.assertEqual(audit(self.base, self.out), (4, 24, 12, 0))
        self.assertEqual(len(list((self.out / "annotation_samples").glob("*.png"))), 20)
        df = pd.read_csv(self.out / "frames.csv")
        self.assertEqual(df.stride3.sum(), 8)
        self.assertEqual(df.mad_3.dropna().mean(), 3)
        self.assertEqual(inventory(self.base / FILES[0], self.out), 24)

    def test_flags(self):
        self.make(True)
        self.assertEqual(audit(self.base, self.out), (4, 23, 12, 2))

    def test_malformed_box(self):
        with self.assertRaises(ValueError):
            list(boxes(matlab([[2, 3, 4]])))

    def test_resume(self):
        self.make()
        target = self.base / "test.zip"
        data = (self.base / FILES[0]).read_bytes()
        target.with_suffix(".zip.part").write_bytes(data[:32])
        target.with_suffix(".zip.etag").write_text('"abc"')

        def mock(url, headers, **kwargs):
            self.assertEqual(headers["Range"], "bytes=32-")
            r = Response()
            r.status_code = 206
            r.headers["Content-Range"] = f"bytes 32-{len(data) - 1}/{len(data)}"
            r.raw = io.BytesIO(data[32:])
            return r

        download(target, mock)
        self.assertEqual(target.read_bytes(), data)

    def test_html_rejected(self):
        def mock(*args, **kwargs):
            r = Response()
            r.status_code = 200
            r.raw = io.BytesIO(b"<html>Error</html>")
            return r

        with self.assertRaises(BadZipFile):
            download(self.base / "bad.zip", mock)
        self.assertFalse((self.base / "bad.zip").exists())
