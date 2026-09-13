"""
Configuration module for Face Detection System.
Defines constants, path mappings, model hyper-parameters, and UI defaults.
"""

from pathlib import Path
from dataclasses import dataclass
from typing import Tuple, Dict

# Base project directories
BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = BASE_DIR / "outputs"
DETECTIONS_DIR = OUTPUTS_DIR / "detections"
SCREENSHOTS_DIR = OUTPUTS_DIR / "screenshots"
VIDEOS_DIR = OUTPUTS_DIR / "videos"
SAMPLES_DIR = BASE_DIR / "samples"

# Model filenames and locations (check root directory first, then fallback to models/)
MODEL_FILENAME = "res10_300x300_ssd_iter_140000.caffemodel"
CONFIG_FILENAME = "deploy.prototxt"

MODEL_PRIMARY_PATH = BASE_DIR / MODEL_FILENAME
CONFIG_PRIMARY_PATH = BASE_DIR / CONFIG_FILENAME

# Download mirrors for model files
MODEL_URL = "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"
CONFIG_URL = "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"

# Integrity thresholds (bytes)
MODEL_MIN_SIZE_BYTES = 10_000_000   # ~10.6 MB
CONFIG_MIN_SIZE_BYTES = 20_000      # ~28 KB

# ResNet-10 SSD Preprocessing Parameters
INFERENCE_SIZE: Tuple[int, int] = (300, 300)
SCALE_FACTOR: float = 1.0
MEAN_VALUES: Tuple[float, float, float] = (104.0, 177.0, 123.0)  # BGR channel means

# Detection Parameters
DEFAULT_CONFIDENCE: float = 0.60
MIN_CONFIDENCE: float = 0.10
MAX_CONFIDENCE: float = 0.99
CONFIDENCE_STEP: float = 0.05

# Supported media extensions
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

# Visual Box Styles
BOX_STYLE_CYBER = "Corner Brackets"
BOX_STYLE_RECTANGLE = "Classic Box"
BOX_STYLE_BLUR = "Privacy Blur"
ALL_BOX_STYLES = [BOX_STYLE_CYBER, BOX_STYLE_RECTANGLE, BOX_STYLE_BLUR]

# Color Schemes (BGR for OpenCV, Hex for CustomTkinter)
COLOR_PALETTES: Dict[str, Tuple[Tuple[int, int, int], str]] = {
    "Emerald": ((46, 204, 113), "#2ecc71"),
    "Cyan": ((235, 206, 0), "#00ceeb"),
    "Electric Blue": ((246, 130, 59), "#3b82f6"),
    "Amber Gold": ((11, 158, 245), "#f59e0b"),
    "Crimson": ((68, 68, 239), "#ef4444"),
}

DEFAULT_PALETTE = "Emerald"


def ensure_directories() -> None:
    """Ensure that all required output and sample directories exist."""
    for directory in [OUTPUTS_DIR, DETECTIONS_DIR, SCREENSHOTS_DIR, VIDEOS_DIR, SAMPLES_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


@dataclass
class DetectionOptions:
    """User-configurable options for the detection pipeline."""
    confidence_threshold: float = DEFAULT_CONFIDENCE
    box_style: str = BOX_STYLE_CYBER
    color_palette: str = DEFAULT_PALETTE
    show_labels: bool = True
    show_confidence: bool = True
    show_landmarks: bool = False
    blur_faces: bool = False
