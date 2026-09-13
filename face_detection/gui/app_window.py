"""
Master application window for Face Detection System.
Coordinates model inference, multithreaded capture, interactive UI controls, and statistics.
"""

import sys
import time
import logging
import threading
from pathlib import Path
from typing import Optional, List, Dict, Any
import tkinter as tk
from tkinter import filedialog, messagebox
import customtkinter as ctk
import cv2
import numpy as np

from ..config import (
    BASE_DIR,
    SAMPLES_DIR,
    DETECTIONS_DIR,
    SCREENSHOTS_DIR,
    VIDEOS_DIR,
    DEFAULT_CONFIDENCE,
    DetectionOptions,
    ensure_directories,
)
from ..model.detector import FaceDetector, DetectionResult
from ..model.model_manager import ModelManager
from ..core.camera_stream import CameraStream, StreamState
from ..core.tracker import DetectionStatsTracker
from ..core.image_processor import ImageProcessor, ProcessedImageResult
from ..core.video_processor import VideoProcessor, VideoProcessingProgress
from ..utils.drawing import VisualRenderer
from ..utils.camera_utils import list_available_cameras
from ..utils.media_utils import (
    save_image,
    generate_timestamp_filename,
    validate_image_path,
    validate_video_path,
)

from .styles import (
    APPEARANCE_MODE,
    COLOR_THEME,
    BG_DARK,
    SURFACE_DARK,
    BORDER_COLOR,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    TEXT_MUTED,
    ACCENT_PRIMARY,
    SUCCESS_COLOR,
    DANGER_COLOR,
    WARNING_COLOR,
    FONT_HEADING,
    FONT_SUBHEADING,
    FONT_BODY,
    FONT_BODY_BOLD,
    FONT_SMALL,
)
from .components.stats_panel import StatsPanel
from .components.preview_panel import PreviewPanel
from .components.control_panel import ControlPanel
from .components.history_panel import HistoryPanel

logger = logging.getLogger(__name__)


class FaceDetectionApp(ctk.CTk):
    """Main application window for OpenCV DNN Face Detection."""

    def __init__(self, detector: Optional[FaceDetector] = None):
        super().__init__()

        # Appearance configuration
        ctk.set_appearance_mode(APPEARANCE_MODE)
        ctk.set_default_color_theme(COLOR_THEME)

        self.title("FaceID Studio | OpenCV DNN ResNet-10 SSD")
        self.geometry("1280x820")
        self.minsize(1024, 700)
        self.configure(fg_color=BG_DARK)

        # Initialize folders
        ensure_directories()

        # Core Engines
        self.detector = detector or FaceDetector()
        self.renderer = VisualRenderer()
        self.image_processor = ImageProcessor(self.detector)
        self.video_processor = VideoProcessor(self.detector)
        self.camera_stream = CameraStream()
        self.stats_tracker = DetectionStatsTracker(window_size=30)

        # Application State
        self.active_mode: str = "image"  # "image", "video", "webcam"
        self.detection_options = DetectionOptions()

        # Image state
        self.current_image_result: Optional[ProcessedImageResult] = None

        # Video state
        self.is_video_playing: bool = False
        self._video_loop_id: Optional[str] = None

        # Webcam state
        self._webcam_loop_id: Optional[str] = None

        # Build User Interface
        self._build_header()
        self._build_main_layout()

        # Bind Global Keyboard Shortcuts
        self._bind_shortcuts()

        # Setup Clean Shutdown
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        # Initial camera scan in background
        self.after(200, self._scan_cameras_async)

    def _build_header(self) -> None:
        """Top navigation bar with logo, mode switcher, and system status badges."""
        self.header_frame = ctk.CTkFrame(self, fg_color=SURFACE_DARK, height=56, corner_radius=0)
        self.header_frame.pack(fill="x", side="top", padx=0, pady=0)
        self.header_frame.pack_propagate(False)

        # App Brand
        brand_frame = ctk.CTkFrame(self.header_frame, fg_color="transparent")
        brand_frame.pack(side="left", padx=16)

        lbl_logo = ctk.CTkLabel(
            brand_frame, text="⚡ FaceID Studio", font=FONT_HEADING, text_color=TEXT_PRIMARY
        )
        lbl_logo.pack(side="left", padx=(0, 8))

        lbl_arch = ctk.CTkLabel(
            brand_frame, text="ResNet-10 SSD", font=FONT_SMALL, text_color=ACCENT_PRIMARY
        )
        lbl_arch.pack(side="left")

        # Mode Selection Segmented Button
        self.mode_selector = ctk.CTkSegmentedButton(
            self.header_frame,
            values=["📸 Image Mode", "🎥 Video Mode", "📹 Live Webcam"],
            command=self._on_mode_switch,
            font=FONT_BODY_BOLD,
            selected_color=ACCENT_PRIMARY,
            selected_hover_color="#2563eb",
        )
        self.mode_selector.set("📸 Image Mode")
        self.mode_selector.pack(side="left", expand=True)

        # Status Chips (Right side)
        status_frame = ctk.CTkFrame(self.header_frame, fg_color="transparent")
        status_frame.pack(side="right", padx=16)

        self.chip_model = ctk.CTkLabel(
            status_frame,
            text="● Model: Loaded (Caffe)",
            font=FONT_SMALL,
            text_color=SUCCESS_COLOR,
        )
        self.chip_model.pack(side="left", padx=8)

        self.chip_device = ctk.CTkLabel(
            status_frame,
            text="● Device: CPU",
            font=FONT_SMALL,
            text_color=TEXT_MUTED,
        )
        self.chip_device.pack(side="left", padx=4)

    def _build_main_layout(self) -> None:
        """Construct the two-column master layout."""
        self.content_container = ctk.CTkFrame(self, fg_color="transparent")
        self.content_container.pack(fill="both", expand=True, padx=12, pady=10)

        # Left Column: Stats Cards (top) + Preview Canvas (center)
        self.left_col = ctk.CTkFrame(self.content_container, fg_color="transparent")
        self.left_col.pack(side="left", fill="both", expand=True, padx=(0, 8))

        self.stats_panel = StatsPanel(self.left_col)
        self.stats_panel.pack(fill="x", pady=(0, 8))

        self.preview_panel = PreviewPanel(self.left_col)
        self.preview_panel.pack(fill="both", expand=True)

        # Right Column: Tabview with Controls & Session History
        self.right_col = ctk.CTkFrame(self.content_container, fg_color="transparent", width=340)
        self.right_col.pack(side="right", fill="y", padx=(0, 0))
        self.right_col.pack_propagate(False)

        self.right_tabs = ctk.CTkTabview(
            self.right_col,
            fg_color=SURFACE_DARK,
            segmented_button_selected_color=ACCENT_PRIMARY,
        )
        self.right_tabs.pack(fill="both", expand=True)

        self.tab_controls = self.right_tabs.add("⚙️ Controls")
        self.tab_history = self.right_tabs.add("📜 History")

        # Build ControlPanel
        self.control_panel = ControlPanel(
            self.tab_controls,
            on_options_changed=self._on_options_changed,
            on_browse_image=self._browse_image,
            on_sample_image=self._load_sample_image,
            on_save_detection=self._save_image_detection,
            on_save_crops=self._save_image_crops,
            on_browse_video=self._browse_video,
            on_video_play_toggle=self._toggle_video_play,
            on_video_stop=self._stop_video,
            on_video_export=self._export_video,
            on_camera_start=self._start_camera,
            on_camera_pause_toggle=self._toggle_camera_pause,
            on_camera_stop=self._stop_camera,
            on_camera_snapshot=self._take_snapshot,
            on_camera_refresh=self._scan_cameras_async,
        )
        self.control_panel.pack(fill="both", expand=True)

        # Build HistoryPanel
        self.history_panel = HistoryPanel(self.tab_history)
        self.history_panel.pack(fill="both", expand=True)

    def _bind_shortcuts(self) -> None:
        """Bind keyboard shortcuts for efficient operation."""
        self.bind("<space>", lambda e: self._on_shortcut_space())
        self.bind("<s>", lambda e: self._take_snapshot())
        self.bind("<S>", lambda e: self._take_snapshot())
        self.bind("<c>", lambda e: self._take_snapshot())
        self.bind("<C>", lambda e: self._take_snapshot())
        self.bind("<q>", lambda e: self._on_shortcut_stop())
        self.bind("<Q>", lambda e: self._on_shortcut_stop())
        self.bind("<Escape>", lambda e: self._on_shortcut_stop())
        self.bind("<plus>", lambda e: self.control_panel.adjust_threshold(0.05))
        self.bind("<equal>", lambda e: self.control_panel.adjust_threshold(0.05))
        self.bind("<minus>", lambda e: self.control_panel.adjust_threshold(-0.05))
        self.bind("<underscore>", lambda e: self.control_panel.adjust_threshold(-0.05))

    def _on_shortcut_space(self) -> None:
        """Spacebar pauses/resumes active live stream or video."""
        if self.active_mode == "webcam" and self.camera_stream.is_running():
            self._toggle_camera_pause()
        elif self.active_mode == "video":
            self._toggle_video_play()

    def _on_shortcut_stop(self) -> None:
        """Stop active stream or video playback."""
        if self.active_mode == "webcam":
            self._stop_camera()
        elif self.active_mode == "video":
            self._stop_video()

    def _on_mode_switch(self, selected_label: str) -> None:
        """Handle switching between Image, Video, and Webcam tabs."""
        # Stop any running streams before switching modes
        if self.camera_stream.is_running() or self.camera_stream.is_paused():
            self._stop_camera()
        if self.is_video_playing:
            self._stop_video()

        self.stats_tracker.reset()
        self.stats_panel.reset()
        self.preview_panel.clear()

        if "Image" in selected_label:
            self.active_mode = "image"
            self.control_panel.show_mode("image")
            self.preview_panel.set_status("Ready | Open an image file to detect faces")
        elif "Video" in selected_label:
            self.active_mode = "video"
            self.control_panel.show_mode("video")
            self.preview_panel.set_status("Ready | Open a video file for frame-by-frame analysis")
        elif "Webcam" in selected_label:
            self.active_mode = "webcam"
            self.control_panel.show_mode("webcam")
            self.preview_panel.set_status("Ready | Click 'Start Camera' to begin live stream")

    def _on_options_changed(self, options: DetectionOptions) -> None:
        """Callback when slider, box style, or color changes."""
        self.detection_options = options
        self.renderer.update_options(options)

        # If an image is currently loaded, re-render immediately
        if self.active_mode == "image" and self.current_image_result is not None:
            self._reprocess_current_image()

    # -------------------------------------------------------------
    # Image Mode Handlers
    # -------------------------------------------------------------
    def _browse_image(self) -> None:
        """Open file dialog to pick an image."""
        file_path = filedialog.askopenfilename(
            title="Select Face Image",
            filetypes=[
                ("Image Files", "*.jpg *.jpeg *.png *.bmp *.webp *.tiff"),
                ("All Files", "*.*"),
            ],
        )
        if file_path:
            self._process_image_path(Path(file_path))

    def _load_sample_image(self, sample_filename: str) -> None:
        """Load bundled sample image from samples/ directory."""
        sample_path = SAMPLES_DIR / sample_filename
        if not sample_path.exists():
            messagebox.showwarning("Sample Not Found", f"Sample file not found at: {sample_path.name}")
            return
        self._process_image_path(sample_path)

    def _process_image_path(self, path: Path) -> None:
        """Run face detection on image path and refresh UI."""
        self.preview_panel.set_status(f"Processing image: {path.name}...")
        self.update_idletasks()

        try:
            result = self.image_processor.process_file(path, self.detection_options)
            self.current_image_result = result

            # Update stats panel
            self.stats_panel.update_stats(
                face_count=result.detection_result.count,
                fps=0.0,
                latency_ms=result.detection_result.latency_ms,
                avg_confidence=result.detection_result.average_confidence,
            )

            # Display annotated image
            self.preview_panel.display_bgr_frame(result.annotated_image)
            self.preview_panel.set_status(
                f"Completed | {result.detection_result.count} face(s) found in {result.detection_result.latency_ms:.1f}ms",
                SUCCESS_COLOR,
            )

        except Exception as e:
            logger.exception("Failed to process image")
            messagebox.showerror("Image Processing Error", str(e))
            self.preview_panel.set_status("Error processing image", DANGER_COLOR)

    def _reprocess_current_image(self) -> None:
        """Re-run detection on the currently loaded image with updated settings."""
        if self.current_image_result is None:
            return

        frame = self.current_image_result.original_image
        detection_result = self.detector.detect(
            frame, self.detection_options.confidence_threshold
        )
        annotated = self.renderer.render(frame, detection_result)

        self.current_image_result.detection_result = detection_result
        self.current_image_result.annotated_image = annotated

        self.stats_panel.update_stats(
            face_count=detection_result.count,
            fps=0.0,
            latency_ms=detection_result.latency_ms,
            avg_confidence=detection_result.average_confidence,
        )
        self.preview_panel.display_bgr_frame(annotated)

    def _save_image_detection(self) -> None:
        """Save annotated image result to outputs/detections/."""
        if self.current_image_result is None:
            messagebox.showinfo("No Image", "Please load an image first before saving.")
            return

        try:
            saved_path = self.image_processor.save_annotated(self.current_image_result)
            self.history_panel.add_item(
                saved_path,
                item_type="IMAGE",
                face_count=self.current_image_result.detection_result.count,
            )
            self.preview_panel.set_status(f"Saved to: {saved_path.name}", SUCCESS_COLOR)
        except Exception as e:
            messagebox.showerror("Save Error", str(e))

    def _save_image_crops(self) -> None:
        """Export cropped face regions to disk."""
        if self.current_image_result is None or not self.current_image_result.face_crops:
            messagebox.showinfo("No Faces", "No faces detected to crop.")
            return

        try:
            saved_crops = self.image_processor.save_crops(self.current_image_result)
            messagebox.showinfo(
                "Face Crops Saved",
                f"Successfully saved {len(saved_crops)} face crops to:\noutputs/detections/crops/",
            )
        except Exception as e:
            messagebox.showerror("Crop Error", str(e))

    # -------------------------------------------------------------
    # Video Mode Handlers
    # -------------------------------------------------------------
    def _browse_video(self) -> None:
        """Open file dialog to choose video source."""
        file_path = filedialog.askopenfilename(
            title="Select Video File",
            filetypes=[
                ("Video Files", "*.mp4 *.avi *.mov *.mkv *.webm"),
                ("All Files", "*.*"),
            ],
        )
        if file_path:
            self._load_video_file(Path(file_path))

    def _load_video_file(self, path: Path) -> None:
        """Open video in processor and prepare playback."""
        success, msg = self.video_processor.open_video(path)
        if not success:
            messagebox.showerror("Video Error", msg)
            return

        self.preview_panel.set_status(msg, SUCCESS_COLOR)
        self.control_panel.set_video_progress(0, self.video_processor.total_frames, 0.0)

        # Show first frame
        ret, frame, pos = self.video_processor.read_frame()
        if ret and frame is not None:
            result = self.detector.detect(frame, self.detection_options.confidence_threshold)
            annotated = self.renderer.render(frame, result)
            self.preview_panel.display_bgr_frame(annotated)
            self.video_processor.seek_frame(0)

    def _toggle_video_play(self) -> None:
        """Play or pause video playback."""
        if self.video_processor.cap is None:
            messagebox.showinfo("No Video", "Please open a video file first.")
            return

        self.is_video_playing = not self.is_video_playing
        self.control_panel.set_video_running_ui(self.is_video_playing)

        if self.is_video_playing:
            self.preview_panel.set_status("Playing video...", SUCCESS_COLOR)
            self._video_playback_loop()
        else:
            self.preview_panel.set_status("Video paused.")
            if self._video_loop_id:
                self.after_cancel(self._video_loop_id)
                self._video_loop_id = None

    def _video_playback_loop(self) -> None:
        """Recursive loop for smooth frame playback."""
        if not self.is_video_playing:
            return

        ret, frame, frame_idx = self.video_processor.read_frame()
        if not ret or frame is None:
            # End of video
            self.is_video_playing = False
            self.control_panel.set_video_running_ui(False)
            self.preview_panel.set_status("Video playback ended.")
            self.video_processor.seek_frame(0)
            return

        # Inference & Rendering
        result = self.detector.detect(frame, self.detection_options.confidence_threshold)
        self.stats_tracker.update_frame(
            face_count=result.count,
            latency_ms=result.latency_ms,
            confidences=[b.confidence for b in result.boxes],
        )

        metrics = self.stats_tracker.get_snapshot()
        self.stats_panel.update_stats(
            face_count=result.count,
            fps=metrics.fps,
            latency_ms=result.latency_ms,
            avg_confidence=metrics.avg_confidence,
        )

        annotated = self.renderer.render(frame, result)
        self.preview_panel.display_bgr_frame(annotated)

        # Update progress bar
        total = self.video_processor.total_frames
        fraction = (frame_idx / total) if total > 0 else 0.0
        self.control_panel.set_video_progress(frame_idx, total, fraction)

        # Schedule next frame according to target video FPS
        target_delay = max(10, int(1000.0 / max(1.0, self.video_processor.fps)))
        self._video_loop_id = self.after(target_delay, self._video_playback_loop)

    def _stop_video(self) -> None:
        """Stop video and reset playback head."""
        self.is_video_playing = False
        if self._video_loop_id:
            self.after_cancel(self._video_loop_id)
            self._video_loop_id = None

        self.control_panel.set_video_running_ui(False)
        self.video_processor.seek_frame(0)
        self.control_panel.set_video_progress(0, self.video_processor.total_frames, 0.0)
        self.preview_panel.set_status("Video stopped.")

    def _export_video(self) -> None:
        """Export entire processed video in background thread with progress dialog."""
        if self.video_processor.video_path is None:
            messagebox.showinfo("No Video", "Please select a video file first.")
            return

        # Pause playback during export
        if self.is_video_playing:
            self._toggle_video_play()

        # Modal progress window
        prog_win = ctk.CTkToplevel(self)
        prog_win.title("Exporting Processed Video")
        prog_win.geometry("450x200")
        prog_win.transient(self)
        prog_win.grab_set()

        lbl_info = ctk.CTkLabel(
            prog_win,
            text=f"Exporting: {self.video_processor.video_path.name}",
            font=FONT_SUBHEADING,
        )
        lbl_info.pack(pady=(20, 10))

        bar = ctk.CTkProgressBar(prog_win, width=380)
        bar.set(0.0)
        bar.pack(pady=10)

        lbl_details = ctk.CTkLabel(
            prog_win,
            text="Preparing video frames...",
            font=FONT_SMALL,
            text_color=TEXT_SECONDARY,
        )
        lbl_details.pack(pady=4)

        def _cancel():
            self.video_processor.cancel_export()
            prog_win.destroy()

        btn_cancel = ctk.CTkButton(
            prog_win,
            text="Cancel Export",
            fg_color=DANGER_COLOR,
            hover_color=DANGER_HOVER,
            command=_cancel,
        )
        btn_cancel.pack(pady=10)

        def _progress_cb(p: VideoProcessingProgress):
            if prog_win.winfo_exists():
                bar.set(p.percentage / 100.0)
                lbl_details.configure(
                    text=f"Frame {p.current_frame}/{p.total_frames} ({p.percentage:.1f}%) | "
                         f"{p.fps:.1f} FPS | ETA: {p.estimated_time_remaining_sec:.0f}s"
                )

        def _worker():
            try:
                dest = self.video_processor.export_processed_video(
                    video_path=self.video_processor.video_path,
                    options=self.detection_options,
                    progress_callback=_progress_cb,
                )
                if prog_win.winfo_exists():
                    prog_win.destroy()
                self.history_panel.add_item(dest, item_type="VIDEO", face_count=0)
                messagebox.showinfo("Export Complete", f"Processed video saved to:\n{dest.name}")
            except Exception as e:
                if prog_win.winfo_exists():
                    prog_win.destroy()
                if not isinstance(e, InterruptedError):
                    messagebox.showerror("Export Failed", str(e))

        threading.Thread(target=_worker, daemon=True).start()

    # -------------------------------------------------------------
    # Live Webcam Handlers
    # -------------------------------------------------------------
    def _scan_cameras_async(self) -> None:
        """Scan available camera devices in a background worker thread."""
        def _worker():
            cameras = list_available_cameras(max_devices=4)
            self.after(0, lambda: self.control_panel.update_camera_list(cameras))

        threading.Thread(target=_worker, daemon=True).start()

    def _start_camera(self, camera_idx: int) -> None:
        """Start real-time live webcam capture."""
        self.preview_panel.set_status(f"Connecting to Camera {camera_idx}...", WARNING_COLOR)
        self.update_idletasks()

        success, msg = self.camera_stream.start(camera_idx)
        if not success:
            messagebox.showerror(
                "Camera Connection Failed",
                f"{msg}\n\n"
                "• Check device permissions (e.g. System Settings -> Privacy & Security -> Camera)\n"
                "• Ensure another application isn't locking the camera\n"
                "• Try a different camera index from the dropdown"
            )
            self.preview_panel.set_status(f"Camera error: {msg}", DANGER_COLOR)
            self.control_panel.set_camera_running_ui(False)
            return

        self.control_panel.set_camera_running_ui(True)
        self.preview_panel.set_status("Live Webcam active", SUCCESS_COLOR)
        self.stats_tracker.reset()

        # Start continuous update loop
        self._webcam_update_loop()

    def _toggle_camera_pause(self) -> None:
        """Pause or resume live camera stream."""
        if self.camera_stream.is_paused():
            self.camera_stream.resume()
            self.control_panel.set_camera_running_ui(True, is_paused=False)
            self.preview_panel.set_status("Live Webcam active", SUCCESS_COLOR)
            self._webcam_update_loop()
        elif self.camera_stream.is_running():
            self.camera_stream.pause()
            self.control_panel.set_camera_running_ui(True, is_paused=True)
            self.preview_panel.set_status("Camera stream paused", WARNING_COLOR)

    def _stop_camera(self) -> None:
        """Stop camera capture and release resources."""
        if self._webcam_loop_id:
            self.after_cancel(self._webcam_loop_id)
            self._webcam_loop_id = None

        self.camera_stream.stop()
        self.control_panel.set_camera_running_ui(False)
        self.preview_panel.clear()
        self.preview_panel.set_status("Camera stopped.")
        self.stats_panel.reset()

    def _webcam_update_loop(self) -> None:
        """Frame pump for live webcam detection and canvas blitting."""
        if not self.camera_stream.is_running():
            return

        frame = self.camera_stream.get_latest_frame()
        if frame is not None and frame.size > 0:
            # Perform inference
            result = self.detector.detect(frame, self.detection_options.confidence_threshold)

            # Record metrics
            self.stats_tracker.update_frame(
                face_count=result.count,
                latency_ms=result.latency_ms,
                confidences=[b.confidence for b in result.boxes],
            )

            metrics = self.stats_tracker.get_snapshot()
            self.stats_panel.update_stats(
                face_count=result.count,
                fps=metrics.fps,
                latency_ms=result.latency_ms,
                avg_confidence=metrics.avg_confidence,
            )

            # Render overlay annotations
            annotated = self.renderer.render(frame, result)
            self.preview_panel.display_bgr_frame(annotated)

        # Target ~30 FPS UI refresh rate
        self._webcam_loop_id = self.after(16, self._webcam_update_loop)

    def _take_snapshot(self) -> None:
        """Capture screenshot from active webcam frame or current view."""
        frame_to_save: Optional[np.ndarray] = None
        face_count = 0

        if self.active_mode == "webcam" and (self.camera_stream.is_running() or self.camera_stream.is_paused()):
            raw_frame = self.camera_stream.get_latest_frame()
            if raw_frame is not None:
                result = self.detector.detect(raw_frame, self.detection_options.confidence_threshold)
                frame_to_save = self.renderer.render(raw_frame, result, render_hud=True)
                face_count = result.count
        elif self.active_mode == "image" and self.current_image_result is not None:
            frame_to_save = self.current_image_result.annotated_image
            face_count = self.current_image_result.detection_result.count
        elif self.active_mode == "video" and self.video_processor.cap is not None:
            # Grab current video frame
            curr_pos = int(self.video_processor.cap.get(cv2.CAP_PROP_POS_FRAMES))
            ret, frame = self.video_processor.cap.read()
            if ret and frame is not None:
                result = self.detector.detect(frame, self.detection_options.confidence_threshold)
                frame_to_save = self.renderer.render(frame, result, render_hud=True)
                face_count = result.count
                self.video_processor.seek_frame(curr_pos)

        if frame_to_save is None:
            messagebox.showinfo("Snapshot", "No active frame available to capture.")
            return

        # Visual feedback cue
        self.preview_panel.flash_feedback()

        SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
        filename = generate_timestamp_filename("snapshot", "jpg")
        dest_path = SCREENSHOTS_DIR / filename

        success, _ = save_image(frame_to_save, dest_path)
        if success:
            self.history_panel.add_item(dest_path, item_type="SNAPSHOT", face_count=face_count)
            self.preview_panel.set_status(f"Snapshot captured: {dest_path.name}", SUCCESS_COLOR)
        else:
            messagebox.showerror("Snapshot Error", "Failed to save screenshot.")

    def _on_close(self) -> None:
        """Clean shutdown protocol on window closure."""
        logger.info("Application shutting down...")
        self._stop_camera()
        self._stop_video()
        self.video_processor.close_video()
        self.destroy()
