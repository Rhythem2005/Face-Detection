"""
Video processing pipeline for frame-by-frame live analysis and full video export.
"""

import threading
import time
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Callable, Tuple, Union
import cv2
import numpy as np

from ..config import (
    VIDEOS_DIR,
    DetectionOptions,
)
from ..model.detector import FaceDetector, DetectionResult
from ..utils.drawing import VisualRenderer
from ..utils.media_utils import (
    validate_video_path,
    generate_timestamp_filename,
)

logger = logging.getLogger(__name__)


@dataclass
class VideoProcessingProgress:
    """Carries progress information during batch video export."""
    current_frame: int
    total_frames: int
    percentage: float
    fps: float
    faces_detected_in_frame: int
    estimated_time_remaining_sec: float


class VideoProcessor:
    """Processes video streams, supports live playback feeds and batch annotated video export."""

    def __init__(self, detector: FaceDetector):
        self.detector = detector
        self.renderer = VisualRenderer()

        # Playback state
        self.cap: Optional[cv2.VideoCapture] = None
        self.video_path: Optional[Path] = None
        self.total_frames: int = 0
        self.fps: float = 30.0
        self.frame_width: int = 0
        self.frame_height: int = 0

        self._cancel_export = threading.Event()
        self.is_exporting = False

    def open_video(self, video_path: Union[str, Path]) -> Tuple[bool, str]:
        """Open a video file for inspection or interactive playback."""
        self.close_video()

        path = Path(video_path)
        is_valid, msg = validate_video_path(path)
        if not is_valid:
            return False, msg

        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            return False, f"Failed to open video source: {path.name}"

        self.video_path = path
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        return True, f"Video loaded: {self.frame_width}x{self.frame_height}, {self.total_frames} frames"

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray], int]:
        """Read the next sequential frame from the open video."""
        if self.cap is None or not self.cap.isOpened():
            return False, None, 0

        current_pos = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
        ret, frame = self.cap.read()
        return ret, frame, current_pos

    def seek_frame(self, frame_number: int) -> bool:
        """Jump to specific frame index."""
        if self.cap is None or not self.cap.isOpened():
            return False
        frame_number = max(0, min(frame_number, self.total_frames - 1))
        return bool(self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number))

    def close_video(self) -> None:
        """Release video capture resources."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.video_path = None
        self.total_frames = 0

    def cancel_export(self) -> None:
        """Signal cancellation to background export job."""
        self._cancel_export.set()

    def export_processed_video(
        self,
        video_path: Union[str, Path],
        options: DetectionOptions,
        output_path: Optional[Union[str, Path]] = None,
        progress_callback: Optional[Callable[[VideoProcessingProgress], None]] = None,
        render_hud: bool = True,
    ) -> Path:
        """
        Process entire video frame-by-frame with face detection and write to output file.
        Runs synchronously (call in background thread from UI).
        """
        path = Path(video_path)
        is_valid, msg = validate_video_path(path)
        if not is_valid:
            raise ValueError(f"Invalid input video: {msg}")

        input_cap = cv2.VideoCapture(str(path))
        if not input_cap.isOpened():
            raise IOError(f"Could not open input video: {path.name}")

        total_frames = int(input_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = input_cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(input_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(input_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Setup destination path
        if output_path:
            dest_path = Path(output_path)
        else:
            VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
            filename = generate_timestamp_filename(f"detected_{path.stem}", "mp4")
            dest_path = VIDEOS_DIR / filename

        dest_path.parent.mkdir(parents=True, exist_ok=True)

        # Video Writer codecs (try mp4v, fallback to XVID)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(dest_path), fourcc, fps, (width, height))
        if not writer.isOpened():
            fourcc = cv2.VideoWriter_fourcc(*"XVID")
            dest_path = dest_path.with_suffix(".avi")
            writer = cv2.VideoWriter(str(dest_path), fourcc, fps, (width, height))

        self.renderer.update_options(options)
        self._cancel_export.clear()
        self.is_exporting = True

        start_time = time.perf_counter()
        frame_idx = 0

        try:
            while input_cap.isOpened() and not self._cancel_export.is_set():
                ret, frame = input_cap.read()
                if not ret or frame is None:
                    break

                frame_idx += 1

                # Detect faces
                result = self.detector.detect(frame, options.confidence_threshold)

                # Render annotations
                annotated = self.renderer.render(
                    frame=frame,
                    result=result,
                    render_hud=render_hud,
                    fps=fps,
                )

                writer.write(annotated)

                # Report progress
                if progress_callback and total_frames > 0:
                    elapsed = time.perf_counter() - start_time
                    current_fps = frame_idx / elapsed if elapsed > 0 else fps
                    remaining_frames = max(0, total_frames - frame_idx)
                    eta_sec = remaining_frames / current_fps if current_fps > 0 else 0

                    progress = VideoProcessingProgress(
                        current_frame=frame_idx,
                        total_frames=total_frames,
                        percentage=(frame_idx / total_frames) * 100.0,
                        fps=current_fps,
                        faces_detected_in_frame=result.count,
                        estimated_time_remaining_sec=eta_sec,
                    )
                    progress_callback(progress)

            if self._cancel_export.is_set():
                logger.info("Video export cancelled by user.")
                if dest_path.exists():
                    dest_path.unlink(missing_ok=True)
                raise InterruptedError("Video export was cancelled.")

            return dest_path

        finally:
            self.is_exporting = False
            input_cap.release()
            writer.release()
