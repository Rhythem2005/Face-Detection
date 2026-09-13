"""
Unit tests for VideoProcessor reading and exporting frames.
"""

import unittest
from pathlib import Path
from face_detection.model.detector import FaceDetector
from face_detection.core.video_processor import VideoProcessor
from face_detection.config import SAMPLES_DIR, DetectionOptions


class TestVideoProcessor(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.detector = FaceDetector()
        cls.processor = VideoProcessor(cls.detector)

    def test_open_sample_video(self):
        """Verify opening and reading metadata from sample video."""
        sample_vid = SAMPLES_DIR / "sample_faces.mp4"
        self.assertTrue(sample_vid.exists())

        success, msg = self.processor.open_video(sample_vid)
        self.assertTrue(success)
        self.assertGreater(self.processor.total_frames, 0)
        self.assertGreater(self.processor.fps, 0)

        ret, frame, idx = self.processor.read_frame()
        self.assertTrue(ret)
        self.assertIsNotNone(frame)
        self.processor.close_video()

    def test_export_video(self):
        """Test video export with bounding box overlay."""
        sample_vid = SAMPLES_DIR / "sample_faces.mp4"
        out_path = SAMPLES_DIR / "test_out.mp4"

        try:
            exported = self.processor.export_processed_video(
                video_path=sample_vid,
                options=DetectionOptions(confidence_threshold=0.5),
                output_path=out_path,
                render_hud=True,
            )
            self.assertTrue(exported.exists())
            self.assertGreater(exported.stat().st_size, 1000)
        finally:
            if out_path.exists():
                out_path.unlink()


if __name__ == "__main__":
    unittest.main()
