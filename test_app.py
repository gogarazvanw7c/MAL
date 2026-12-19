"""Run unittest from the code directory. The CSV comparison requires the Intel test images."""
import csv
from io import BytesIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest
import torch

from predict import (HEAD, LABELS, MAX_BYTES, classify, decode, load_model, model_input,
                     needs_review, read_head, review_threshold)

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("SCENE_DATA", "data"))
CSV = HEAD.parent / "transfer_predictions.csv"
torch.set_num_threads(2)


def fixture(mode="RGB", size=(10, 12)):
    """Generate an in-memory PNG fixture for the input checks."""
    buffer = BytesIO()
    Image.new(mode, size).save(buffer, "PNG")
    return buffer.getvalue()


class InputChecks(unittest.TestCase):
    def test_formats_and_normalization(self):
        for mode in ("L", "RGB", "RGBA"):
            im = decode(fixture(mode))
            self.assertEqual(im.mode, "RGB")
            x = model_input(im)
            self.assertEqual(tuple(x.shape), (1, 3, 96, 96))
            self.assertEqual(x.dtype, torch.float32)
            expected = -np.array([.485, .456, .406]) / [.229, .224, .225]
            np.testing.assert_allclose(x[0, :, 0, 0], expected, atol=1e-6)

    def test_invalid_images(self):
        for raw in (b"", b"not a photograph", b"x" * (MAX_BYTES + 1), fixture("L", (8193, 1))):
            with self.assertRaises(ValueError):
                decode(raw)

    def test_review_rule(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "threshold.json"
            self.assertIsNone(review_threshold(path))
            self.assertFalse(needs_review(.3, None))
            path.write_text('{"threshold": 0.6}', encoding="utf-8")
            cutoff = review_threshold(path)
            self.assertTrue(needs_review(.59, cutoff))
            self.assertFalse(needs_review(.60, cutoff))
            self.assertFalse(needs_review(.61, cutoff))
            for bad in ('{"threshold": 1.1}', '{"threshold": true}', '[]', 'invalid'):
                path.write_text(bad, encoding="utf-8")
                with self.assertRaises(ValueError):
                    review_threshold(path)

    def test_invalid_head(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "head.npz"
            with self.assertRaisesRegex(ValueError, "transfer.npz"):
                read_head(path)
            np.savez(path, mean=np.zeros(512), scale=np.zeros(512), coef=np.zeros((6, 512)),
                     intercept=np.zeros(6), classes=sorted(LABELS))
            with self.assertRaisesRegex(ValueError, "transfer.npz"):
                read_head(path)


class AppChecks(unittest.TestCase):
    def test_streamlit_uploads(self):
        app = AppTest.from_file(str(HERE / "app.py"), default_timeout=120).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.file_uploader), 1)
        app.file_uploader[0].set_value(("bad.jpg", b"invalid", "image/jpeg")).run()
        self.assertFalse(app.exception)
        self.assertIn("readable JPEG or PNG", app.error[0].value)
        app.file_uploader[0].set_value(("ok.png", fixture(), "image/png")).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(len(app.get("progress")), 6)
        self.assertIn("Predicted scene", app.subheader[-1].value)
        with patch("predict.review_threshold", return_value=1.0):
            app.run()
            self.assertIn("Review this photograph", app.warning[0].value)
        with patch("predict.review_threshold", return_value=0.0):
            app.run()
            self.assertFalse(app.warning)
            self.assertTrue(any("meets the validation cutoff" in c.value for c in app.caption))
        with patch("predict.review_threshold", return_value=None):
            app.run()
            self.assertFalse(app.warning)
            self.assertFalse(any("validation cutoff" in c.value for c in app.caption))

    @unittest.skipUnless((DATA / "seg_test").is_dir() and CSV.exists(),
                         "Set SCENE_DATA and generate results/transfer_predictions.csv first")
    def test_transfer_scores(self):
        rows = {}
        with CSV.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                rows.setdefault(row["label"], row)
        self.assertEqual(set(rows), LABELS)
        model = load_model()
        differences = []
        for label, row in rows.items():
            with self.subTest(label=label):
                raw = (DATA / row["file"]).read_bytes()
                scores = classify(decode(raw), model)
                self.assertEqual(set(scores), LABELS)
                self.assertAlmostEqual(sum(scores.values()), 1)
                self.assertEqual(next(iter(scores)), row["prediction"])
                differences.extend(abs(scores[k] - float(row[k])) for k in LABELS)
        print(f"Maximum absolute difference across 36 class scores = {max(differences):.3g}")
        self.assertLess(max(differences), 1e-4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
