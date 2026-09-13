"""
Real-time statistics tracker for FPS, inference latency, face counts, and cumulative metrics.
Uses sliding time windows for smooth, jitter-free metric reporting.
"""

import time
from collections import deque
from dataclasses import dataclass
from typing import Optional


@dataclass
class SnapshotMetrics:
    """Immutable view of real-time detection metrics."""
    fps: float
    latency_ms: float
    current_faces: int
    peak_faces: int
    total_detections: int
    avg_confidence: float


class DetectionStatsTracker:
    """Maintains statistical metrics across frames and detection sessions."""

    def __init__(self, window_size: int = 30):
        self.window_size = window_size
        self._timestamps = deque(maxlen=window_size)
        self._latencies = deque(maxlen=window_size)
        self._confidences = deque(maxlen=100)

        self.current_faces: int = 0
        self.peak_faces: int = 0
        self.total_detections: int = 0
        self.total_frames_processed: int = 0

    def update_frame(self, face_count: int, latency_ms: float, confidences: Optional[list] = None) -> None:
        """Record the processing of a new frame."""
        now = time.perf_counter()
        self._timestamps.append(now)
        self._latencies.append(latency_ms)

        self.current_faces = face_count
        if face_count > self.peak_faces:
            self.peak_faces = face_count

        self.total_detections += face_count
        self.total_frames_processed += 1

        if confidences:
            for c in confidences:
                self._confidences.append(c)

    def get_fps(self) -> float:
        """Calculate smooth rolling FPS over the sliding window."""
        if len(self._timestamps) < 2:
            return 0.0
        duration = self._timestamps[-1] - self._timestamps[0]
        if duration <= 0.0001:
            return 0.0
        return (len(self._timestamps) - 1) / duration

    def get_avg_latency(self) -> float:
        """Calculate average inference latency in milliseconds."""
        if not self._latencies:
            return 0.0
        return sum(self._latencies) / len(self._latencies)

    def get_avg_confidence(self) -> float:
        """Calculate recent average confidence score (0.0 - 1.0)."""
        if not self._confidences:
            return 0.0
        return sum(self._confidences) / len(self._confidences)

    def get_snapshot(self) -> SnapshotMetrics:
        """Produce a complete metrics snapshot."""
        return SnapshotMetrics(
            fps=self.get_fps(),
            latency_ms=self.get_avg_latency(),
            current_faces=self.current_faces,
            peak_faces=self.peak_faces,
            total_detections=self.total_detections,
            avg_confidence=self.get_avg_confidence(),
        )

    def reset(self) -> None:
        """Reset all metrics back to initial state."""
        self._timestamps.clear()
        self._latencies.clear()
        self._confidences.clear()
        self.current_faces = 0
        self.peak_faces = 0
        self.total_detections = 0
        self.total_frames_processed = 0
