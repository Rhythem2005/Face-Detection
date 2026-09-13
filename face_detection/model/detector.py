"""
Face Detector Engine utilizing OpenCV DNN module with ResNet-10 SSD architecture.
Performs pre-processing, forward pass inference, post-processing, and coordinate mapping.
"""

import time
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple, Optional

import cv2
import numpy as np

from ..config import (
    INFERENCE_SIZE,
    SCALE_FACTOR,
    MEAN_VALUES,
    DEFAULT_CONFIDENCE,
)
from .model_manager import ModelManager

logger = logging.getLogger(__name__)


@dataclass
class DetectionBox:
    """Represents a single detected face bounding box with confidence and spatial attributes."""
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def center(self) -> Tuple[int, int]:
        return (self.x1 + self.width // 2, self.y1 + self.height // 2)

    @property
    def area(self) -> int:
        return self.width * self.height

    def to_tuple(self) -> Tuple[int, int, int, int]:
        return (self.x1, self.y1, self.x2, self.y2)


@dataclass
class DetectionResult:
    """Encapsulates the complete inference output for a single frame."""
    boxes: List[DetectionBox] = field(default_factory=list)
    latency_ms: float = 0.0
    frame_width: int = 0
    frame_height: int = 0

    @property
    def count(self) -> int:
        return len(self.boxes)

    @property
    def average_confidence(self) -> float:
        if not self.boxes:
            return 0.0
        return sum(box.confidence for box in self.boxes) / len(self.boxes)

    @property
    def max_confidence(self) -> float:
        if not self.boxes:
            return 0.0
        return max(box.confidence for box in self.boxes)


class FaceDetector:
    """
    OpenCV DNN Single Shot MultiBox Detector (SSD) Face Engine.
    Uses ResNet-10 backbone pre-trained on WIDER FACE dataset.
    """

    def __init__(
        self,
        config_path: Optional[Path] = None,
        model_path: Optional[Path] = None,
        prefer_opencl: bool = False,
    ):
        self.model_manager = ModelManager(config_path, model_path)
        self.net: Optional[cv2.dnn.Net] = None
        self.prefer_opencl = prefer_opencl
        self._load_network()

    def _load_network(self) -> None:
        """Verify model files and instantiate cv2.dnn network."""
        cfg_path, weights_path = self.model_manager.ensure_model()

        try:
            # Note: OpenCV 4.x supports readNetFromCaffe natively
            if hasattr(cv2.dnn, "readNetFromCaffe"):
                self.net = cv2.dnn.readNetFromCaffe(str(cfg_path), str(weights_path))
            else:
                self.net = cv2.dnn.readNet(str(cfg_path), str(weights_path))

            if self.prefer_opencl:
                self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_OPENCL)
            else:
                self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

            logger.info("OpenCV DNN Face Detector initialized successfully.")
        except Exception as e:
            logger.error("Failed to load DNN network: %s", e)
            raise RuntimeError(
                f"Failed to load Caffe model ({cfg_path.name}, {weights_path.name}). "
                f"Ensure opencv-python version is >=4.8 and <5.0: {e}"
            ) from e

    def is_loaded(self) -> bool:
        """Check if network is active and ready for inference."""
        return self.net is not None

    def detect(
        self,
        frame: np.ndarray,
        confidence_threshold: float = DEFAULT_CONFIDENCE,
    ) -> DetectionResult:
        """
        Detect faces in a given BGR image frame.

        Args:
            frame: Numpy array of shape (H, W, 3) representing BGR image
            confidence_threshold: Float between 0.0 and 1.0

        Returns:
            DetectionResult containing detected bounding boxes, latency, and counts.
        """
        if frame is None or frame.size == 0 or self.net is None:
            return DetectionResult()

        h, w = frame.shape[:2]
        if h <= 0 or w <= 0:
            return DetectionResult()

        # Preprocessing: Construct 300x300 blob with mean subtraction
        start_time = time.perf_counter()

        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, INFERENCE_SIZE),
            SCALE_FACTOR,
            INFERENCE_SIZE,
            MEAN_VALUES,
            swapRB=False,
            crop=False,
        )

        self.net.setInput(blob)
        raw_detections = self.net.forward()
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        boxes: List[DetectionBox] = []

        # Parse detections tensor: shape is (1, 1, N, 7)
        # 7 items per detection: [batch_id, class_id, confidence, x1_norm, y1_norm, x2_norm, y2_norm]
        num_detections = raw_detections.shape[2]
        for i in range(num_detections):
            confidence = float(raw_detections[0, 0, i, 2])

            if confidence >= confidence_threshold:
                # Multiply normalized coordinates by original image dimensions
                x1 = int(raw_detections[0, 0, i, 3] * w)
                y1 = int(raw_detections[0, 0, i, 4] * h)
                x2 = int(raw_detections[0, 0, i, 5] * w)
                y2 = int(raw_detections[0, 0, i, 6] * h)

                # Clamp coordinates to frame boundaries
                x1 = max(0, min(x1, w - 1))
                y1 = max(0, min(y1, h - 1))
                x2 = max(0, min(x2, w - 1))
                y2 = max(0, min(y2, h - 1))

                # Discard inverted or zero-area boxes
                if x2 > x1 and y2 > y1:
                    boxes.append(DetectionBox(x1=x1, y1=y1, x2=x2, y2=y2, confidence=confidence))

        # Sort boxes by confidence descending
        boxes.sort(key=lambda b: b.confidence, reverse=True)

        return DetectionResult(
            boxes=boxes,
            latency_ms=latency_ms,
            frame_width=w,
            frame_height=h,
        )

    def crop_faces(
        self,
        frame: np.ndarray,
        boxes: List[DetectionBox],
        padding_ratio: float = 0.1,
    ) -> List[np.ndarray]:
        """
        Extract cropped face image arrays with optional margin padding.
        """
        crops = []
        h, w = frame.shape[:2]
        for box in boxes:
            pad_w = int(box.width * padding_ratio)
            pad_h = int(box.height * padding_ratio)

            cx1 = max(0, box.x1 - pad_w)
            cy1 = max(0, box.y1 - pad_h)
            cx2 = min(w, box.x2 + pad_w)
            cy2 = min(h, box.y2 + pad_h)

            crop = frame[cy1:cy2, cx1:cx2]
            if crop.size > 0:
                crops.append(crop)
        return crops
