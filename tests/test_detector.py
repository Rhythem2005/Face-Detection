"""
Unit tests for FaceDetector inference, bounding boxes, and error handling.
"""

import unittest
import cv2
import numpy as np
from pathlib import Path
from face_detection.model.detector import FaceDetector
from face_detection.config import SAMPLES_DIR


class TestFaceDetector(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.detector = FaceDetector()

    def test_detector_is_loaded(self):
        """Verify detector network initialized successfully."""
        self.assertTrue(self.detector.is_loaded())

    def test_detect_sample_portrait(self):
        """Verify face is correctly detected in sample portrait."""
        portrait_path = SAMPLES_DIR / "sample_portrait.jpg"
        self.assertTrue(portrait_path.exists())

        img = cv2.imread(str(portrait_path))
        self.assertIsNotNone(img)

        result = self.detector.detect(img, confidence_threshold=0.50)
        self.assertGreaterEqual(result.count, 1, "Should detect at least 1 face in portrait")
        self.assertGreater(result.latency_ms, 0.0)
        self.assertGreater(result.boxes[0].confidence, 0.50)

        box = result.boxes[0]
        self.assertGreater(box.width, 50)
        self.assertGreater(box.height, 50)

    def test_empty_frame_handling(self):
        """Verify detector handles None or empty frame without throwing."""
        empty_frame = np.zeros((0, 0, 3), dtype=np.uint8)
        result = self.detector.detect(empty_frame)
        self.assertEqual(result.count, 0)

        none_result = self.detector.detect(None)
        self.assertEqual(none_result.count, 0)

    def test_face_cropping(self):
        """Verify face cropping produces valid sub-images."""
        portrait_path = SAMPLES_DIR / "sample_portrait.jpg"
        img = cv2.imread(str(portrait_path))
        result = self.detector.detect(img, confidence_threshold=0.50)

        crops = self.detector.crop_faces(img, result.boxes)
        self.assertEqual(len(crops), len(result.boxes))
        if crops:
            self.assertGreater(crops[0].shape[0], 0)
            self.assertGreater(crops[0].shape[1], 0)


if __name__ == "__main__":
    unittest.main()
