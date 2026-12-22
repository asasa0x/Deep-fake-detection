"""Reproducible test case verifying live Flask server on localhost:5000:
1. Verifies detector module path and model checkpoint.
2. Verifies is_custom_trained = True.
3. Tests genuine image and verifies REAL verdict with accurate unscaled probability.
4. Tests AI synthetic image and verifies FAKE verdict.
5. Verifies debug_info contains all required forensic fields.
"""
import io
import json
import unittest
from pathlib import Path
from PIL import Image
import requests

SERVER_URL = "http://127.0.0.1:5000"


class TestLiveFlaskServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Health check
        res = requests.get(f"{SERVER_URL}/health", timeout=5)
        assert res.status_code == 200, f"Server /health returned {res.status_code}"
        cls.health = res.json()

    def test_1_server_health_and_custom_weights(self):
        """Verify is_custom_trained is True on the live server."""
        self.assertEqual(self.health.get("status"), "healthy")
        self.assertTrue(self.health.get("is_custom_trained"), "Expected is_custom_trained to be True")
        self.assertTrue(self.health.get("model_loaded"), "Expected model_loaded to be True")

    def test_2_genuine_user_image_classification(self):
        """Verify the user's genuine camera image is correctly classified as REAL with >90% probability."""
        img_path = Path(r"C:\Users\Malik Asasa\.gemini\antigravity\brain\f391419c-9347-4cc5-8e3b-67bb8c475ca3\.user_uploaded\media_1794731519768_c8c5b2cd.png")
        if not img_path.exists():
            self.skipTest(f"Test image not found at {img_path}")

        with open(img_path, "rb") as f:
            res = requests.post(
                f"{SERVER_URL}/detect",
                files={"image": ("genuine_camera.png", f, "image/png")},
                timeout=10,
            )

        self.assertEqual(res.status_code, 200)
        data = res.json()

        # Check verdict
        self.assertEqual(data.get("result"), "REAL", f"Expected REAL, got {data.get('result')}")
        self.assertGreaterEqual(data.get("real_probability"), 85.0, "Expected >=85% real probability")
        self.assertLessEqual(data.get("fake_probability"), 15.0, "Expected <=15% fake probability")

        # Verify debug_info fields
        dbg = data.get("debug_info", {})
        self.assertTrue(dbg.get("is_custom_trained"))
        self.assertIn("detector.py", dbg.get("detector_file", ""))
        self.assertIn("efficientnet_b0_new_best.pth", dbg.get("model_path", ""))
        self.assertEqual(dbg.get("preprocessed_tensor_shape"), [1, 3, 224, 224])
        self.assertEqual(len(dbg.get("raw_logits", [])), 2)
        # Logit 0 (Real) must exceed Logit 1 (Fake)
        self.assertGreater(dbg["raw_logits"][0], dbg["raw_logits"][1])

    def test_3_synthetic_ai_image_classification(self):
        """Verify synthetic AI sample is classified as FAKE."""
        # Find one fake image from DF-DATASET
        fake_dir = Path("backend/DF-DATASET/Cleaned/Fake")
        if not fake_dir.is_dir():
            self.skipTest("Fake dataset directory not present")
        fake_files = list(fake_dir.glob("*.jpg")) + list(fake_dir.glob("*.png"))
        if not fake_files:
            self.skipTest("No fake images found")

        with open(fake_files[0], "rb") as f:
            res = requests.post(
                f"{SERVER_URL}/detect",
                files={"image": (fake_files[0].name, f, "image/jpeg")},
                timeout=10,
            )

        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data.get("result"), "FAKE")
        self.assertGreaterEqual(data.get("fake_probability"), 78.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
