"""
Multithreaded webcam capture pipeline.
Decouples frame acquisition from UI rendering to guarantee zero interface freezing.
"""

import threading
import time
import logging
from enum import Enum, auto
from typing import Optional, Tuple
import cv2
import numpy as np

logger = logging.getLogger(__name__)


class StreamState(Enum):
    STOPPED = auto()
    STARTING = auto()
    RUNNING = auto()
    PAUSED = auto()
    ERROR = auto()


class CameraStream:
    """
    Dedicated worker thread continuously reading frames from a video capture device.
    Uses lock-synchronized double-buffering for non-blocking UI reads.
    """

    def __init__(self):
        self.camera_index: int = 0
        self.cap: Optional[cv2.VideoCapture] = None
        self.state: StreamState = StreamState.STOPPED
        self.error_message: str = ""

        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._lock = threading.Lock()

        self._latest_frame: Optional[np.ndarray] = None
        self.frame_width: int = 0
        self.frame_height: int = 0
        self.fps: float = 0.0

    def start(self, camera_index: int = 0) -> Tuple[bool, str]:
        """
        Initialize video capture device and spin up reader thread.
        """
        self.stop()  # Clean up any existing stream

        self.state = StreamState.STARTING
        self.error_message = ""
        self.camera_index = camera_index

        try:
            self.cap = cv2.VideoCapture(self.camera_index)
            if not self.cap.isOpened():
                self.state = StreamState.ERROR
                self.error_message = (
                    f"Could not open Camera {self.camera_index}. "
                    "Ensure device is connected and camera permissions are granted."
                )
                logger.warning(self.error_message)
                if self.cap:
                    self.cap.release()
                    self.cap = None
                return False, self.error_message

            # Read a test frame to verify actual image availability
            ret, test_frame = self.cap.read()
            if not ret or test_frame is None or test_frame.size == 0:
                self.state = StreamState.ERROR
                self.error_message = f"Camera {self.camera_index} opened but returned blank frames."
                self.cap.release()
                self.cap = None
                return False, self.error_message

            self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0

            with self._lock:
                self._latest_frame = test_frame.copy()

            self._stop_event.clear()
            self._pause_event.clear()
            self.state = StreamState.RUNNING

            self._thread = threading.Thread(
                target=self._capture_worker,
                name=f"CameraStreamWorker-{self.camera_index}",
                daemon=True,
            )
            self._thread.start()
            logger.info("Camera %d stream started (%dx%d)", self.camera_index, self.frame_width, self.frame_height)
            return True, "Camera connected successfully."

        except Exception as e:
            self.state = StreamState.ERROR
            self.error_message = f"Camera initialization error: {e}"
            logger.exception("Camera init failed")
            if self.cap:
                self.cap.release()
                self.cap = None
            return False, self.error_message

    def pause(self) -> None:
        """Pause frame streaming."""
        if self.state == StreamState.RUNNING:
            self._pause_event.set()
            self.state = StreamState.PAUSED
            logger.info("Camera %d stream paused.", self.camera_index)

    def resume(self) -> None:
        """Resume paused frame streaming."""
        if self.state == StreamState.PAUSED:
            self._pause_event.clear()
            self.state = StreamState.RUNNING
            logger.info("Camera %d stream resumed.", self.camera_index)

    def stop(self) -> None:
        """Gracefully terminate worker thread and release hardware handle."""
        self._stop_event.set()
        self._pause_event.clear()

        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None

        if self.cap is not None:
            try:
                self.cap.release()
            except Exception as e:
                logger.debug("Error releasing VideoCapture: %s", e)
            self.cap = None

        with self._lock:
            self._latest_frame = None

        self.state = StreamState.STOPPED
        logger.info("Camera stream stopped and resources released.")

    def get_latest_frame(self) -> Optional[np.ndarray]:
        """Fetch the most recent frame without blocking the capture thread."""
        with self._lock:
            if self._latest_frame is not None:
                return self._latest_frame.copy()
            return None

    def is_running(self) -> bool:
        return self.state == StreamState.RUNNING

    def is_paused(self) -> bool:
        return self.state == StreamState.PAUSED

    def _capture_worker(self) -> None:
        """Continuous background capture loop."""
        while not self._stop_event.is_set():
            if self._pause_event.is_set():
                time.sleep(0.04)
                continue

            if self.cap is None or not self.cap.isOpened():
                self.state = StreamState.ERROR
                self.error_message = "Camera device disconnected unexpectedly."
                break

            ret, frame = self.cap.read()
            if not ret or frame is None:
                # Slight sleep on dropped frame to avoid spinning CPU
                time.sleep(0.01)
                continue

            with self._lock:
                self._latest_frame = frame
