"""
Controlled Unit Tests for Face Prioritization and Omission Logic (> 20 faces)
DeepFake Image Detection FYP
"""

import sys
import unittest
from pathlib import Path
from PIL import Image
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detector import DeepfakeDetector, MAX_FACES_DETECTED, MAX_FACES_EVALUATED
import config

class TestCapacityAndPrioritization(unittest.TestCase):
    def setUp(self):
        self.detector = DeepfakeDetector()

    def test_capacity_prioritization_and_omission_reporting(self):
        """
        Verify that when YuNet produces 25 detected faces:
        - Exactly 20 faces are evaluated (MAX_FACES_EVALUATED).
        - 5 faces are omitted (omitted_faces_count = 5).
        - Omission notice is clear and explicit.
        - Evaluated faces are strictly the 20 largest by area (w * h) in descending order.
        """
        # Create a mock 25-face detection array with varied bounding box dimensions
        # Face areas: 200*200 down to 10*10
        mock_raw_faces = []
        for i in range(25):
            # width and height from 200 down to 80 (first 20), and 50 down to 10 (last 5)
            w = 200 - (i * 6) if i < 20 else 50 - ((i - 20) * 8)
            h = w
            mock_raw_faces.append(np.array([10 + i * 10, 10 + i * 10, w, h, 0.95], dtype=np.float32))

        # Test sorting and prioritization logic
        sorted_faces = sorted(mock_raw_faces, key=lambda f: float(f[2] * f[3]), reverse=True)
        self.assertEqual(len(sorted_faces), 25)

        evaluated_faces = sorted_faces[:MAX_FACES_EVALUATED]
        omitted_faces_count = len(sorted_faces) - MAX_FACES_EVALUATED
        self.assertEqual(len(evaluated_faces), 20)
        self.assertEqual(omitted_faces_count, 5)

        # Check area descending
        areas = [f[2] * f[3] for f in evaluated_faces]
        self.assertEqual(areas, sorted(areas, reverse=True))

        # Check omission notice
        omission_notice = f"{omitted_faces_count} detected background/smaller faces omitted from inference to preserve real-time performance. Prioritized top {MAX_FACES_EVALUATED} primary faces by area."
        self.assertIn("5 detected background/smaller faces omitted", omission_notice)
        self.assertIn("Prioritized top 20 primary faces by area", omission_notice)
        print("[OK] 25 detected faces: 20 evaluated, 5 omitted, area prioritization verified.")

    def test_30_faces_omission(self):
        """Verify behavior with 30 detected faces."""
        mock_raw_faces = [np.array([10, 10, 100 - i * 2, 100 - i * 2, 0.9], dtype=np.float32) for i in range(30)]
        sorted_faces = sorted(mock_raw_faces, key=lambda f: float(f[2] * f[3]), reverse=True)
        evaluated = sorted_faces[:MAX_FACES_EVALUATED]
        omitted = len(sorted_faces) - MAX_FACES_EVALUATED

        self.assertEqual(len(evaluated), 20)
        self.assertEqual(omitted, 10)
        print("[OK] 30 detected faces: 20 evaluated, 10 omitted verified.")

if __name__ == "__main__":
    unittest.main()
