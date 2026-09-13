"""
Media utility functions for format conversion, scaling, validation, and file persistence.
"""

from datetime import datetime
from pathlib import Path
from typing import Tuple, Union, Optional
import cv2
import numpy as np
from PIL import Image

from ..config import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS


def bgr_to_pil(frame: np.ndarray) -> Image.Image:
    """Convert an OpenCV BGR numpy array to a PIL Image (RGB)."""
    if frame is None or frame.size == 0:
        return Image.new("RGB", (100, 100), color=(20, 20, 25))
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb_frame)


def fit_image_to_bounds(
    image: Image.Image,
    target_w: int,
    target_h: int,
    resample=Image.Resampling.LANCZOS,
) -> Image.Image:
    """
    Scale a PIL image to fit within target bounding box while preserving original aspect ratio.
    """
    if target_w <= 10 or target_h <= 10:
        return image

    orig_w, orig_h = image.size
    if orig_w == 0 or orig_h == 0:
        return image

    scale = min(target_w / orig_w, target_h / orig_h)
    new_w = max(1, int(orig_w * scale))
    new_h = max(1, int(orig_h * scale))

    return image.resize((new_w, new_h), resample=resample)


def generate_timestamp_filename(prefix: str = "capture", extension: str = "jpg") -> str:
    """Generate a clean timestamp-based filename (e.g., snapshot_20260913_234512.jpg)."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    clean_ext = extension.lstrip(".")
    return f"{prefix}_{timestamp}.{clean_ext}"


def validate_image_path(path_str: Union[str, Path]) -> Tuple[bool, str]:
    """
    Validate that a path exists, has a valid image extension, and can be read by OpenCV.
    """
    path = Path(path_str)
    if not path.exists():
        return False, f"File does not exist: {path.name}"

    if path.suffix.lower() not in IMAGE_EXTENSIONS:
        return False, f"Unsupported image extension '{path.suffix}'. Supported: {', '.join(sorted(IMAGE_EXTENSIONS))}"

    # Try reading header to verify it's a non-corrupted image
    test_img = cv2.imread(str(path))
    if test_img is None or test_img.size == 0:
        return False, f"Corrupted or unreadable image file: {path.name}"

    return True, "Valid image"


def validate_video_path(path_str: Union[str, Path]) -> Tuple[bool, str]:
    """
    Validate that a path exists, has a valid video extension, and can be opened by OpenCV VideoCapture.
    """
    path = Path(path_str)
    if not path.exists():
        return False, f"File does not exist: {path.name}"

    if path.suffix.lower() not in VIDEO_EXTENSIONS:
        return False, f"Unsupported video extension '{path.suffix}'. Supported: {', '.join(sorted(VIDEO_EXTENSIONS))}"

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return False, f"Unable to decode video stream from: {path.name}"

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if frame_count <= 0:
        return False, f"Video contains 0 frames: {path.name}"

    return True, "Valid video"


def save_image(frame: np.ndarray, output_path: Union[str, Path]) -> Tuple[bool, str]:
    """Safely persist a BGR numpy image frame to disk."""
    path = Path(output_path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        success = cv2.imwrite(str(path), frame)
        if success:
            return True, str(path)
        return False, f"OpenCV failed to write image to {path}"
    except Exception as e:
        return False, f"Error saving image: {e}"
