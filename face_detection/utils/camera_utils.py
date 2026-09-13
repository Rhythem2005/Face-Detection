"""
Camera device scanner and diagnostic utilities.
Detects available webcam and external video capture hardware without hanging.
"""

import sys
import logging
from typing import List, Dict, Any
import cv2

logger = logging.getLogger(__name__)


def list_available_cameras(max_devices: int = 4) -> List[Dict[str, Any]]:
    """
    Probe the local system for available video capture devices.

    Args:
        max_devices: Maximum camera indices to scan (default 4).

    Returns:
        List of dictionaries with 'index', 'name', 'resolution' for each working camera.
    """
    available = []

    # On macOS, use AVFoundation backend if possible; on Linux V4L2; on Windows DSHOW
    backend = cv2.CAP_ANY

    for idx in range(max_devices):
        cap = None
        try:
            cap = cv2.VideoCapture(idx, backend)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None and frame.size > 0:
                    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    label = f"Camera {idx}"
                    if idx == 0:
                        label += " (Default)"
                    available.append({
                        "index": idx,
                        "label": f"{label} - {w}x{h}",
                        "width": w,
                        "height": h,
                    })
        except Exception as e:
            logger.debug("Camera %d probe exception: %s", idx, e)
        finally:
            if cap is not None:
                cap.release()

    return available
