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

from predict import (HEAD, LABELS, MAX_BYTES, MODELS, available_models, blend_weight, classify_with, decode, load_classifier,
                     model_input, needs_review, read_head, review_threshold, validation_threshold)

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("SCENE_DATA", "data"))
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

    def test_available_models(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(available_models(root), [])
            for item in ("cnn.pt", "vit.pt", "tuned224.pt"):
                (root / item).touch()
            self.assertEqual(available_models(root), ["cnn", "vit"])
            (root / "frozen224.npz").touch()
            self.assertIn("tuned224", available_models(root))
            self.assertNotIn("blend", available_models(root))

    def test_orientation(self):
        photo = Image.new("RGB", (20, 10))
        info = photo.getexif()
        info[274] = 6
        buf = BytesIO()
        photo.save(buf, "JPEG", exif=info)
        self.assertEqual(decode(buf.getvalue()).size, (10, 20))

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

    def test_validation_threshold(self):
        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            self.assertIsNone(validation_threshold("frozen224", folder))
            with self.assertRaises(ValueError):
                validation_threshold("unknown", folder)
            path = folder / "frozen224_val.csv"
            header = ",".join(sorted(LABELS))
            row = ".6,.2,.1,.05,.04,.01"
            path.write_text(header + "\n" + (row + "\n") * 2802, encoding="utf-8")
            self.assertAlmostEqual(validation_threshold("frozen224", folder), .6)
            self.assertIsNone(validation_threshold("tuned224", folder))
            for invalid in ("", header, header + "\n" + ("1,1,1,1,1,1\n" * 2802)):
                path.write_text(invalid, encoding="utf-8")
                with self.assertRaises(ValueError):
                    validation_threshold("frozen224", folder)

    def test_blend_weight(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "blend_history.csv"
            header = "dino_weight,macro_f1\n"
            path.write_text(header + ".1,.9\n.2,.95\n.3,.95\n", encoding="utf-8")
            self.assertEqual(blend_weight(path), .2)
            for bad in (".1,NaN", "1.1,.9", ".3,-1", ""):
                path.write_text(header + bad, encoding="utf-8")
                with self.assertRaises(ValueError):
                    blend_weight(path)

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
    def test_empty_install(self):
        with patch("predict.available_models", return_value=[]):
            app = AppTest.from_file(str(HERE / "app.py"), default_timeout=120).run()
            self.assertFalse(app.exception)
            self.assertIn("No trained", app.info[0].value)

    def test_streamlit_uploads(self):
        if "transfer" not in available_models():
            self.skipTest("Run the base experiment first")
        app = AppTest.from_file(str(HERE / "app.py"), default_timeout=120).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.file_uploader), 1)
        self.assertEqual(app.selectbox[0].value, MODELS["transfer"])
        self.assertEqual(app.selectbox[0].options, [MODELS[k] for k in available_models()])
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

    def test_example(self):
        if not (HERE / "examples" / "10024.jpg").exists() or "transfer" not in available_models():
            self.skipTest("The optional validation example and transfer model are required")
        app = AppTest.from_file(str(HERE / "app.py"), default_timeout=120).run()
        app.checkbox[0].check().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(len(app.get("progress")), 6)
        self.assertIn("Predicted scene", app.subheader[-1].value)

    def test_compare_three(self):
        if not {"transfer", "cnn", "vit"}.issubset(available_models()):
            self.skipTest("Run the base experiment first")
        app = AppTest.from_file(str(HERE / "app.py"), default_timeout=120).run()
        example = HERE / "examples" / "10024.jpg"
        image = example.read_bytes() if example.exists() else fixture()
        app.file_uploader[0].set_value(("input.jpg", image, "image/jpeg")).run()
        for key in ["cnn", "vit", "transfer"]:
            app.selectbox[0].select(MODELS[key]).run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertEqual(len(app.get("progress")), 6)
        app.checkbox[-1].check().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.table[0].value), 3)

    def test_cnn_scores(self):
        self.check_model("cnn")

    def test_vit_scores(self):
        self.check_model("vit")

    def test_transfer_scores(self):
        self.check_model("transfer")

    def test_frozen224_scores(self):
        self.check_model("frozen224")

    def test_tuned224_scores(self):
        self.check_model("tuned224")

    def test_dino_scores(self):
        self.check_model("dino")

    def test_blend_scores(self):
        self.check_model("blend")

    def check_model(self, name):
        path = HEAD.parent / f"{name}_predictions.csv"
        if not (DATA / "seg_test").is_dir() or not path.exists():
            self.skipTest(f"Set SCENE_DATA and generate {path.name} first")
        rows = {}
        with path.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                rows.setdefault(row["label"], row)
        self.assertEqual(set(rows), LABELS)
        model = load_classifier(name)
        differences = []
        for label, row in rows.items():
            with self.subTest(label=label):
                raw = (DATA / row["file"]).read_bytes()
                scores = classify_with(name, decode(raw), model)
                self.assertEqual(set(scores), LABELS)
                self.assertAlmostEqual(sum(scores.values()), 1, places=5)
                self.assertEqual(next(iter(scores)), row["prediction"])
                differences.extend(abs(scores[k] - float(row[k])) for k in LABELS)
        self.assertEqual(len(differences), 36)
        print(f"{name} maximum absolute difference across 36 class scores = {max(differences):.3g}")
        # Reduced-precision attention can round differently with batch size one.
        self.assertLess(max(differences), .02 if name in ("dino", "blend") else 1e-4)


if __name__ == "__main__":
    unittest.main(verbosity=2)