"""
Unit tests for ModelManager and model file integrity checks.
"""

import unittest
from pathlib import Path
from face_detection.model.model_manager import ModelManager
from face_detection.config import (
    MODEL_PRIMARY_PATH,
    CONFIG_PRIMARY_PATH,
)


class TestModelManager(unittest.TestCase):

    def setUp(self):
        self.manager = ModelManager()

    def test_model_availability(self):
        """Verify model weights and prototxt exist on disk."""
        self.assertTrue(self.manager.is_model_available(), "Model files should exist on disk.")

    def test_model_validation(self):
        """Verify model files meet size and integrity criteria."""
        is_valid, message = self.manager.validate_model_files()
        self.assertTrue(is_valid, f"Validation failed: {message}")

    def test_invalid_path_handling(self):
        """Ensure missing paths are gracefully flagged."""
        bad_manager = ModelManager(
            config_path=Path("non_existent_config.prototxt"),
            model_path=Path("non_existent_model.caffemodel"),
        )
        is_valid, message = bad_manager.validate_model_files()
        self.assertFalse(is_valid)
        self.assertIn("Missing configuration file", message)


if __name__ == "__main__":
    unittest.main()
