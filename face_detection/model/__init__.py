"""
Model loading, integrity verification, and OpenCV DNN Face Detector.
"""

from .detector import FaceDetector, DetectionBox
from .model_manager import ModelManager

__all__ = ["FaceDetector", "DetectionBox", "ModelManager"]
