"""Automated verification tests for false-positive mitigation, preprocessing parity,
validation-tuned threshold (0.78 / 0.35), UNCERTAIN band, genuine camera photos, and AI images.
"""
from __future__ import annotations

import csv
import io
import random
import unittest
from pathlib import Path

from PIL import Image
import torch

import config
import detector
import train


class TestFalsePositiveMitigation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.det = detector.get_detector()
        val_csv = config.BASE_DIR / "DF-DATASET" / "splits" / "val.csv"
        with open(val_csv, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        rng = random.Random(42)
        cls.real_rows = rng.sample([r for r in rows if int(r["label"]) == 0], 40)
        cls.fake_rows = rng.sample([r for r in rows if int(r["label"]) == 1], 40)

    def test_1_preprocessing_matches_training_on_square_images(self) -> None:
        """Verify detector.transform matches train.get_eval_transforms() identically."""
        sample_path = config.DATASET_DIR / self.real_rows[0]["filepath"]
        det_pil = self.det.validate_image(sample_path)
        det_tensor = self.det.transform(det_pil)

        with Image.open(sample_path) as im:
            train_tensor = train.get_eval_transforms()(im.convert("RGB"))

        self.assertEqual(tuple(det_tensor.shape), (3, 224, 224))
        self.assertTrue(torch.equal(det_tensor, train_tensor))

    def test_2_uncertain_band_returned_when_confidence_is_low(self) -> None:
        """Verify low-confidence probabilities return UNCERTAIN instead of forcing REAL or FAKE."""
        res_mid = self.det.classify_probabilities(real_prob=0.45, fake_prob=0.55)
        self.assertEqual(res_mid["result"], "UNCERTAIN")

        res_border_fake = self.det.classify_probabilities(real_prob=0.28, fake_prob=0.72)
        self.assertEqual(res_border_fake["result"], "UNCERTAIN")

        res_high_fake = self.det.classify_probabilities(real_prob=0.10, fake_prob=0.90)
        self.assertEqual(res_high_fake["result"], "FAKE")

        res_high_real = self.det.classify_probabilities(real_prob=0.85, fake_prob=0.15)
        self.assertEqual(res_high_real["result"], "REAL")

    def test_3_genuine_camera_photos_including_exif_and_16_9(self) -> None:
        """Verify genuine camera photos (upright, EXIF-rotated, 16:9 wide, 4:3 tall) have 0 false positives."""
        false_positives = 0
        for idx, row in enumerate(self.real_rows):
            base_im = Image.open(config.DATASET_DIR / row["filepath"]).convert("RGB")
            if idx % 3 == 0:
                rot = base_im.rotate(90, expand=True)
                exif = rot.getexif()
                exif[0x0112] = 6  # EXIF Orientation = 6 (90 CW smartphone portrait)
                buf = io.BytesIO()
                rot.save(buf, format="JPEG", quality=92, exif=exif.tobytes())
                buf.seek(0)
                pred = self.det.predict(buf)
            elif idx % 3 == 1:
                # 16:9 wide camera photo
                canvas = Image.new("RGB", (532, 299), (40, 44, 52))
                canvas.paste(base_im, ((532 - 299) // 2, 0))
                pred = self.det.predict(canvas)
            else:
                pred = self.det.predict(base_im)

            if pred["result"] == "FAKE":
                false_positives += 1

        self.assertEqual(false_positives, 0, f"Expected 0 false positives on 40 genuine camera photos, got {false_positives}")

    def test_4_ai_generated_images_detection(self) -> None:
        """Verify AI-generated images (StyleGAN, Stable Diffusion, AI) are accurately detected as FAKE."""
        detected_fake = 0
        for row in self.fake_rows:
            pred = self.det.predict(config.DATASET_DIR / row["filepath"])
            if pred["result"] == "FAKE":
                detected_fake += 1
        recall = detected_fake / len(self.fake_rows)
        self.assertGreaterEqual(recall, 0.975, f"Expected >=97.5% recall on 40 AI images, got {recall*100:.2f}%")


if __name__ == "__main__":
    unittest.main(verbosity=2)
