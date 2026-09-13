"""
Image processing pipeline for static image face detection, annotation, and export.
"""

from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Union
import cv2
import numpy as np

from ..config import (
    DETECTIONS_DIR,
    DetectionOptions,
)
from ..model.detector import FaceDetector, DetectionBox, DetectionResult
from ..utils.drawing import VisualRenderer
from ..utils.media_utils import (
    validate_image_path,
    save_image,
    generate_timestamp_filename,
)


@dataclass
class ProcessedImageResult:
    """Encapsulates output of static image detection."""
    source_path: Path
    original_image: np.ndarray
    annotated_image: np.ndarray
    detection_result: DetectionResult
    saved_path: Optional[Path] = None
    face_crops: List[np.ndarray] = field(default_factory=list)


class ImageProcessor:
    """Manages static image face detection workflows."""

    def __init__(self, detector: FaceDetector):
        self.detector = detector
        self.renderer = VisualRenderer()

    def process_file(
        self,
        image_path: Union[str, Path],
        options: DetectionOptions,
    ) -> ProcessedImageResult:
        """
        Load, validate, detect faces, and annotate a static image file.
        """
        path = Path(image_path)
        is_valid, err_msg = validate_image_path(path)
        if not is_valid:
            raise ValueError(f"Invalid image file: {err_msg}")

        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f"Could not decode image at {path}")

        # Update visual options
        self.renderer.update_options(options)

        # Run Face Detection
        detection_result = self.detector.detect(
            frame=frame,
            confidence_threshold=options.confidence_threshold,
        )

        # Generate Annotated Image
        annotated_frame = self.renderer.render(
            frame=frame,
            result=detection_result,
            render_hud=False,
        )

        # Extract face crops
        face_crops = self.detector.crop_faces(frame, detection_result.boxes)

        return ProcessedImageResult(
            source_path=path,
            original_image=frame,
            annotated_image=annotated_frame,
            detection_result=detection_result,
            face_crops=face_crops,
        )

    def save_annotated(
        self,
        result: ProcessedImageResult,
        dest_dir: Optional[Path] = None,
        custom_name: Optional[str] = None,
    ) -> Path:
        """Persist annotated image to output directory."""
        target_dir = dest_dir or DETECTIONS_DIR
        target_dir.mkdir(parents=True, exist_ok=True)

        filename = custom_name or generate_timestamp_filename(
            f"detected_{result.source_path.stem}", extension="jpg"
        )
        dest_path = target_dir / filename

        success, _ = save_image(result.annotated_image, dest_path)
        if not success:
            raise IOError(f"Failed to write image to {dest_path}")

        result.saved_path = dest_path
        return dest_path

    def save_crops(
        self,
        result: ProcessedImageResult,
        dest_dir: Optional[Path] = None,
    ) -> List[Path]:
        """Save all detected face chips as individual image files."""
        crops_dir = (dest_dir or DETECTIONS_DIR) / "crops"
        crops_dir.mkdir(parents=True, exist_ok=True)

        saved_paths = []
        for i, crop in enumerate(result.face_crops, start=1):
            crop_name = generate_timestamp_filename(f"face_{result.source_path.stem}_{i}", "jpg")
            crop_path = crops_dir / crop_name
            success, _ = save_image(crop, crop_path)
            if success:
                saved_paths.append(crop_path)

        return saved_paths
