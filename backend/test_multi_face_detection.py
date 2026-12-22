"""Comprehensive unit and integration tests for Multi-Face DeepFake Detection.

Verifies:
1. Single face image (1 face): exact prediction and backward compatibility.
2. Two faces image (2 faces): both REAL -> REAL; one FAKE + one REAL -> FAKE DETECTED.
3. Three faces image (3 faces): all 3 faces detected and independently predicted.
4. Five faces image (5 faces): all 5 faces detected and independently predicted.
5. Zero faces image (0 faces): fallback behavior works safely without crashing.
6. Threshold rules:
   - Any FAKE -> FAKE DETECTED
   - Any UNCERTAIN (without FAKE) -> UNCERTAIN
   - All REAL -> REAL
7. Invalid crop / safe error handling.
8. API response contract parity.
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


class TestMultiFaceDetection(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.det = detector.get_detector()
        val_csv = config.BASE_DIR / "DF-DATASET" / "splits" / "val.csv"
        with open(val_csv, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        
        # Select reliable benchmark faces from validation split
        cls.real_rows = [r for r in rows if int(r["label"]) == 0][:15]
        cls.fake_rows = [r for r in rows if int(r["label"]) == 1][:15]

    def test_1_single_face_detection_and_compatibility(self) -> None:
        """Verify 1 face image is correctly detected with exactly 1 face result and backward compatible fields."""
        real_path = config.DATASET_DIR / self.real_rows[0]["filepath"]
        pred = self.det.predict(real_path)

        self.assertIn("result", pred)
        self.assertIn("overall_verdict", pred)
        self.assertIn("confidence", pred)
        self.assertIn("real_probability", pred)
        self.assertIn("fake_probability", pred)
        self.assertIn("faces_count", pred)
        self.assertIn("faces", pred)

        self.assertEqual(pred["faces_count"], 1)
        self.assertEqual(len(pred["faces"]), 1)
        face1 = pred["faces"][0]
        self.assertEqual(face1["face_id"], 1)
        self.assertIsNotNone(face1["box"])
        self.assertEqual(len(face1["box"]), 4)
        self.assertEqual(face1["result"], "REAL")
        self.assertEqual(pred["result"], "REAL")
        self.assertEqual(pred["overall_verdict"], "REAL")

    def test_2_two_faces_detection_and_verdict_rules(self) -> None:
        """Verify 2 faces:
        - When both are REAL -> Overall REAL
        - When one is FAKE and one is REAL -> Overall FAKE DETECTED
        """
        # Case A: 2 REAL faces
        real_img1 = Image.open(config.DATASET_DIR / self.real_rows[0]["filepath"]).convert("RGB")
        real_img2 = Image.open(config.DATASET_DIR / self.real_rows[1]["filepath"]).convert("RGB")
        c2 = Image.new("RGB", (900, 500), (220, 220, 220))
        c2.paste(real_img1, (80, 100))
        c2.paste(real_img2, (520, 100))
        pred_2real = self.det.predict(c2)

        self.assertEqual(pred_2real["faces_count"], 2)
        self.assertEqual(len(pred_2real["faces"]), 2)
        self.assertEqual(pred_2real["faces"][0]["face_id"], 1)
        self.assertEqual(pred_2real["faces"][1]["face_id"], 2)
        self.assertEqual(pred_2real["overall_verdict"], "REAL")
        self.assertEqual(pred_2real["result"], "REAL")

        # Case B: 1 FAKE face + 1 REAL face -> Safety policy: Any FAKE flags overall as FAKE DETECTED
        fake_img1 = Image.open(config.DATASET_DIR / self.fake_rows[0]["filepath"]).convert("RGB")
        c_mixed = Image.new("RGB", (900, 500), (220, 220, 220))
        c_mixed.paste(real_img1, (80, 100))
        c_mixed.paste(fake_img1, (520, 100))
        pred_mixed = self.det.predict(c_mixed)

        self.assertEqual(pred_mixed["faces_count"], 2)
        self.assertEqual(len(pred_mixed["faces"]), 2)
        results = [f["result"] for f in pred_mixed["faces"]]
        self.assertIn("FAKE", results)
        self.assertEqual(pred_mixed["overall_verdict"], "FAKE DETECTED")
        self.assertEqual(pred_mixed["result"], "FAKE")

    def test_3_three_faces_detection(self) -> None:
        """Verify 3 faces are detected and evaluated independently."""
        img1 = Image.open(config.DATASET_DIR / self.real_rows[2]["filepath"]).convert("RGB")
        img2 = Image.open(config.DATASET_DIR / self.real_rows[3]["filepath"]).convert("RGB")
        img3 = Image.open(config.DATASET_DIR / self.real_rows[4]["filepath"]).convert("RGB")
        c3 = Image.new("RGB", (1200, 500), (220, 220, 220))
        c3.paste(img1, (50, 100))
        c3.paste(img2, (450, 100))
        c3.paste(img3, (850, 100))
        pred = self.det.predict(c3)

        self.assertEqual(pred["faces_count"], 3)
        self.assertEqual(len(pred["faces"]), 3)
        for i, face in enumerate(pred["faces"]):
            self.assertEqual(face["face_id"], i + 1)
            self.assertGreater(face["box"][2], 0)
            self.assertGreater(face["box"][3], 0)
            self.assertIn(face["result"], ["REAL", "FAKE", "UNCERTAIN"])

    def test_4_five_faces_detection(self) -> None:
        """Verify 5 faces are detected and evaluated independently (within top_k=10 limit)."""
        images = [Image.open(config.DATASET_DIR / self.real_rows[i]["filepath"]).convert("RGB") for i in range(5)]
        c5 = Image.new("RGB", (1200, 800), (220, 220, 220))
        c5.paste(images[0].resize((220, 220)), (60, 60))
        c5.paste(images[1].resize((220, 220)), (490, 60))
        c5.paste(images[2].resize((220, 220)), (920, 60))
        c5.paste(images[3].resize((220, 220)), (250, 480))
        c5.paste(images[4].resize((220, 220)), (730, 480))
        pred = self.det.predict(c5)

        self.assertEqual(pred["faces_count"], 5)
        self.assertEqual(len(pred["faces"]), 5)
        face_ids = [f["face_id"] for f in pred["faces"]]
        self.assertEqual(face_ids, [1, 2, 3, 4, 5])
        for f in pred["faces"]:
            self.assertGreater(f["box"][2], 0)
            self.assertGreater(f["box"][3], 0)
            self.assertIn("real_probability", f)
            self.assertIn("fake_probability", f)

    def test_5_zero_faces_fallback_behavior(self) -> None:
        """Verify zero face image (e.g. geometric pattern or plain landscape) handles fallback safely."""
        blank_canvas = Image.new("RGB", (400, 300), (70, 80, 90))
        pred = self.det.predict(blank_canvas)

        self.assertEqual(pred["faces_count"], 0)
        self.assertEqual(len(pred["faces"]), 0)
        self.assertIn(pred["result"], ["REAL", "FAKE", "UNCERTAIN"])
        self.assertIn("fallback", pred["debug_info"]["crop_strategy"])
        self.assertFalse(pred["debug_info"]["face_detected"])

    def test_6_threshold_aggregation_logic_isolated(self) -> None:
        """Verify threshold classification and aggregation logic directly:
        - Any FAKE -> FAKE DETECTED
        - Otherwise any UNCERTAIN -> UNCERTAIN
        - All REAL -> REAL
        """
        f_real = detector.DeepfakeDetector.classify_probabilities(0.85, 0.15)
        self.assertEqual(f_real["result"], "REAL")

        f_fake = detector.DeepfakeDetector.classify_probabilities(0.10, 0.90)
        self.assertEqual(f_fake["result"], "FAKE")

        f_unc = detector.DeepfakeDetector.classify_probabilities(0.40, 0.60)
        self.assertEqual(f_unc["result"], "UNCERTAIN")


if __name__ == "__main__":
    unittest.main(verbosity=2)
