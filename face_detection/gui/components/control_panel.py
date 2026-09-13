"""
Control panel containing mode switches, action buttons, camera selectors, and tuning sliders.
"""

from typing import Callable, Optional, List, Dict, Any
import customtkinter as ctk

from ..styles import (
    SURFACE_DARK,
    BORDER_COLOR,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    TEXT_MUTED,
    ACCENT_PRIMARY,
    ACCENT_HOVER,
    SUCCESS_COLOR,
    SUCCESS_HOVER,
    WARNING_COLOR,
    DANGER_COLOR,
    DANGER_HOVER,
    FONT_SUBHEADING,
    FONT_BODY,
    FONT_BODY_BOLD,
    FONT_SMALL,
)
from ...config import (
    ALL_BOX_STYLES,
    COLOR_PALETTES,
    DEFAULT_PALETTE,
    DEFAULT_CONFIDENCE,
    DetectionOptions,
)


class ControlPanel(ctk.CTkScrollableFrame):
    """Scrollable control dock housing tuning controls and mode-specific action buttons."""

    def __init__(
        self,
        master,
        on_options_changed: Callable[[DetectionOptions], None],
        on_browse_image: Callable[[], None],
        on_sample_image: Callable[[str], None],
        on_save_detection: Callable[[], None],
        on_save_crops: Callable[[], None],
        on_browse_video: Callable[[], None],
        on_video_play_toggle: Callable[[], None],
        on_video_stop: Callable[[], None],
        on_video_export: Callable[[], None],
        on_camera_start: Callable[[int], None],
        on_camera_pause_toggle: Callable[[], None],
        on_camera_stop: Callable[[], None],
        on_camera_snapshot: Callable[[], None],
        on_camera_refresh: Callable[[], None],
    ):
        super().__init__(
            master,
            fg_color=SURFACE_DARK,
            border_color=BORDER_COLOR,
            border_width=1,
            corner_radius=10,
            width=320,
        )

        self.on_options_changed = on_options_changed
        self.on_browse_image = on_browse_image
        self.on_sample_image = on_sample_image
        self.on_save_detection = on_save_detection
        self.on_save_crops = on_save_crops
        self.on_browse_video = on_browse_video
        self.on_video_play_toggle = on_video_play_toggle
        self.on_video_stop = on_video_stop
        self.on_video_export = on_video_export
        self.on_camera_start = on_camera_start
        self.on_camera_pause_toggle = on_camera_pause_toggle
        self.on_camera_stop = on_camera_stop
        self.on_camera_snapshot = on_camera_snapshot
        self.on_camera_refresh = on_camera_refresh

        self.current_options = DetectionOptions()
        self.camera_device_map: Dict[str, int] = {"Camera 0 (Default)": 0}

        self._build_settings_section()
        self._build_mode_sections()

    def _build_settings_section(self) -> None:
        """Construct universal threshold and visual settings."""
        lbl_sec = ctk.CTkLabel(
            self,
            text="DETECTION SETTINGS",
            font=FONT_SUBHEADING,
            text_color=TEXT_PRIMARY,
        )
        lbl_sec.pack(anchor="w", padx=12, pady=(10, 8))

        # Confidence Slider Header
        slider_header = ctk.CTkFrame(self, fg_color="transparent")
        slider_header.pack(fill="x", padx=12, pady=(2, 0))

        lbl_conf = ctk.CTkLabel(
            slider_header,
            text="Confidence Threshold",
            font=FONT_SMALL,
            text_color=TEXT_SECONDARY,
        )
        lbl_conf.pack(side="left")

        self.lbl_conf_value = ctk.CTkLabel(
            slider_header,
            text=f"{int(DEFAULT_CONFIDENCE * 100)}%",
            font=FONT_BODY_BOLD,
            text_color=ACCENT_PRIMARY,
        )
        self.lbl_conf_value.pack(side="right")

        # Confidence Slider
        self.slider_conf = ctk.CTkSlider(
            self,
            from_=0.10,
            to=0.99,
            number_of_steps=89,
            command=self._on_slider_change,
        )
        self.slider_conf.set(DEFAULT_CONFIDENCE)
        self.slider_conf.pack(fill="x", padx=12, pady=(2, 10))

        # Box Style Dropdown
        lbl_style = ctk.CTkLabel(
            self, text="Bounding Box Style", font=FONT_SMALL, text_color=TEXT_SECONDARY
        )
        lbl_style.pack(anchor="w", padx=12, pady=(2, 2))

        self.combo_style = ctk.CTkComboBox(
            self,
            values=ALL_BOX_STYLES,
            command=self._on_style_change,
            state="readonly",
        )
        self.combo_style.set(self.current_options.box_style)
        self.combo_style.pack(fill="x", padx=12, pady=(0, 10))

        # Color Palette Dropdown
        lbl_color = ctk.CTkLabel(
            self, text="Box Accent Color", font=FONT_SMALL, text_color=TEXT_SECONDARY
        )
        lbl_color.pack(anchor="w", padx=12, pady=(2, 2))

        self.combo_color = ctk.CTkComboBox(
            self,
            values=list(COLOR_PALETTES.keys()),
            command=self._on_color_change,
            state="readonly",
        )
        self.combo_color.set(DEFAULT_PALETTE)
        self.combo_color.pack(fill="x", padx=12, pady=(0, 10))

        # Toggles frame
        toggles_frame = ctk.CTkFrame(self, fg_color="#141720", corner_radius=6)
        toggles_frame.pack(fill="x", padx=12, pady=(0, 14))

        self.chk_conf = ctk.CTkCheckBox(
            toggles_frame,
            text="Show Confidence %",
            font=FONT_SMALL,
            command=self._on_toggle_change,
        )
        self.chk_conf.select()
        self.chk_conf.pack(anchor="w", padx=10, pady=(8, 4))

        self.chk_labels = ctk.CTkCheckBox(
            toggles_frame,
            text="Show Face Labels (#ID)",
            font=FONT_SMALL,
            command=self._on_toggle_change,
        )
        self.chk_labels.select()
        self.chk_labels.pack(anchor="w", padx=10, pady=4)

        self.chk_blur = ctk.CTkCheckBox(
            toggles_frame,
            text="Privacy Blur Faces",
            font=FONT_SMALL,
            command=self._on_toggle_change,
        )
        self.chk_blur.pack(anchor="w", padx=10, pady=(4, 8))

        # Separator
        sep = ctk.CTkFrame(self, height=1, fg_color=BORDER_COLOR)
        sep.pack(fill="x", padx=12, pady=10)

    def _build_mode_sections(self) -> None:
        """Construct containers for mode-specific buttons."""
        self.mode_container = ctk.CTkFrame(self, fg_color="transparent")
        self.mode_container.pack(fill="x", padx=0, pady=0)

        # 1. Image Mode Controls
        self.frame_image_mode = ctk.CTkFrame(self.mode_container, fg_color="transparent")
        lbl_img_title = ctk.CTkLabel(
            self.frame_image_mode, text="IMAGE CONTROLS", font=FONT_SUBHEADING, text_color=TEXT_PRIMARY
        )
        lbl_img_title.pack(anchor="w", padx=12, pady=(0, 8))

        self.btn_browse_img = ctk.CTkButton(
            self.frame_image_mode,
            text="📂 Browse Image File...",
            font=FONT_BODY_BOLD,
            command=self.on_browse_image,
        )
        self.btn_browse_img.pack(fill="x", padx=12, pady=4)

        # Sample selector
        samples_row = ctk.CTkFrame(self.frame_image_mode, fg_color="transparent")
        samples_row.pack(fill="x", padx=12, pady=4)
        ctk.CTkButton(
            samples_row,
            text="Sample 1 (Single)",
            font=FONT_SMALL,
            fg_color="#272f42",
            hover_color="#333c54",
            command=lambda: self.on_sample_image("sample_portrait.jpg"),
        ).pack(side="left", fill="x", expand=True, padx=(0, 4))

        ctk.CTkButton(
            samples_row,
            text="Sample 2 (Group)",
            font=FONT_SMALL,
            fg_color="#272f42",
            hover_color="#333c54",
            command=lambda: self.on_sample_image("sample_group.jpg"),
        ).pack(side="right", fill="x", expand=True, padx=(4, 0))

        self.btn_save_img = ctk.CTkButton(
            self.frame_image_mode,
            text="💾 Save Annotated Image",
            font=FONT_BODY,
            fg_color="#272f42",
            hover_color="#333c54",
            command=self.on_save_detection,
        )
        self.btn_save_img.pack(fill="x", padx=12, pady=4)

        self.btn_save_crops = ctk.CTkButton(
            self.frame_image_mode,
            text="✂️ Export Face Crops",
            font=FONT_BODY,
            fg_color="#272f42",
            hover_color="#333c54",
            command=self.on_save_crops,
        )
        self.btn_save_crops.pack(fill="x", padx=12, pady=4)

        # 2. Video Mode Controls
        self.frame_video_mode = ctk.CTkFrame(self.mode_container, fg_color="transparent")
        lbl_vid_title = ctk.CTkLabel(
            self.frame_video_mode, text="VIDEO CONTROLS", font=FONT_SUBHEADING, text_color=TEXT_PRIMARY
        )
        lbl_vid_title.pack(anchor="w", padx=12, pady=(0, 8))

        self.btn_browse_vid = ctk.CTkButton(
            self.frame_video_mode,
            text="📂 Browse Video File...",
            font=FONT_BODY_BOLD,
            command=self.on_browse_video,
        )
        self.btn_browse_vid.pack(fill="x", padx=12, pady=4)

        video_ctrl_row = ctk.CTkFrame(self.frame_video_mode, fg_color="transparent")
        video_ctrl_row.pack(fill="x", padx=12, pady=4)

        self.btn_vid_play = ctk.CTkButton(
            video_ctrl_row,
            text="▶ Play",
            font=FONT_BODY_BOLD,
            fg_color=SUCCESS_COLOR,
            hover_color=SUCCESS_HOVER,
            command=self.on_video_play_toggle,
        )
        self.btn_vid_play.pack(side="left", fill="x", expand=True, padx=(0, 4))

        self.btn_vid_stop = ctk.CTkButton(
            video_ctrl_row,
            text="⏹ Stop",
            font=FONT_BODY,
            fg_color="#272f42",
            hover_color="#333c54",
            command=self.on_video_stop,
        )
        self.btn_vid_stop.pack(side="right", fill="x", expand=True, padx=(4, 0))

        # Video progress bar
        self.prog_bar = ctk.CTkProgressBar(self.frame_video_mode)
        self.prog_bar.set(0.0)
        self.prog_bar.pack(fill="x", padx=12, pady=(8, 2))

        self.lbl_video_progress = ctk.CTkLabel(
            self.frame_video_mode,
            text="Frame: 0 / 0",
            font=FONT_SMALL,
            text_color=TEXT_MUTED,
        )
        self.lbl_video_progress.pack(anchor="w", padx=12, pady=(0, 8))

        self.btn_export_video = ctk.CTkButton(
            self.frame_video_mode,
            text="🎬 Export Processed Video",
            font=FONT_BODY_BOLD,
            fg_color="#4f46e5",
            hover_color="#4338ca",
            command=self.on_video_export,
        )
        self.btn_export_video.pack(fill="x", padx=12, pady=4)

        # 3. Webcam Mode Controls
        self.frame_webcam_mode = ctk.CTkFrame(self.mode_container, fg_color="transparent")
        lbl_cam_title = ctk.CTkLabel(
            self.frame_webcam_mode, text="LIVE WEBCAM", font=FONT_SUBHEADING, text_color=TEXT_PRIMARY
        )
        lbl_cam_title.pack(anchor="w", padx=12, pady=(0, 8))

        # Camera selection dropdown with refresh button
        cam_select_row = ctk.CTkFrame(self.frame_webcam_mode, fg_color="transparent")
        cam_select_row.pack(fill="x", padx=12, pady=4)

        self.combo_camera = ctk.CTkComboBox(
            cam_select_row,
            values=["Camera 0 (Default)"],
            state="readonly",
        )
        self.combo_camera.pack(side="left", fill="x", expand=True, padx=(0, 4))

        btn_refresh_cam = ctk.CTkButton(
            cam_select_row,
            text="🔄",
            width=36,
            command=self.on_camera_refresh,
        )
        btn_refresh_cam.pack(side="right")

        # Camera Action Buttons
        self.btn_cam_start = ctk.CTkButton(
            self.frame_webcam_mode,
            text="▶ Start Camera",
            font=FONT_BODY_BOLD,
            fg_color=SUCCESS_COLOR,
            hover_color=SUCCESS_HOVER,
            command=self._handle_camera_start,
        )
        self.btn_cam_start.pack(fill="x", padx=12, pady=4)

        cam_row_ctrl = ctk.CTkFrame(self.frame_webcam_mode, fg_color="transparent")
        cam_row_ctrl.pack(fill="x", padx=12, pady=4)

        self.btn_cam_pause = ctk.CTkButton(
            cam_row_ctrl,
            text="⏸ Pause",
            font=FONT_BODY,
            fg_color="#272f42",
            hover_color="#333c54",
            command=self.on_camera_pause_toggle,
            state="disabled",
        )
        self.btn_cam_pause.pack(side="left", fill="x", expand=True, padx=(0, 4))

        self.btn_cam_stop = ctk.CTkButton(
            cam_row_ctrl,
            text="⏹ Stop",
            font=FONT_BODY,
            fg_color=DANGER_COLOR,
            hover_color=DANGER_HOVER,
            command=self.on_camera_stop,
            state="disabled",
        )
        self.btn_cam_stop.pack(side="right", fill="x", expand=True, padx=(4, 0))

        self.btn_snapshot = ctk.CTkButton(
            self.frame_webcam_mode,
            text="📸 Capture Snapshot (S)",
            font=FONT_BODY_BOLD,
            fg_color=ACCENT_PRIMARY,
            hover_color=ACCENT_HOVER,
            command=self.on_camera_snapshot,
            state="disabled",
        )
        self.btn_snapshot.pack(fill="x", padx=12, pady=(8, 4))

        # Default visible mode is Image
        self.show_mode("image")

    def show_mode(self, mode_name: str) -> None:
        """Switch visible action panel based on active mode."""
        self.frame_image_mode.pack_forget()
        self.frame_video_mode.pack_forget()
        self.frame_webcam_mode.pack_forget()

        if mode_name == "image":
            self.frame_image_mode.pack(fill="x", pady=4)
        elif mode_name == "video":
            self.frame_video_mode.pack(fill="x", pady=4)
        elif mode_name == "webcam":
            self.frame_webcam_mode.pack(fill="x", pady=4)

    def update_camera_list(self, cameras: List[Dict[str, Any]]) -> None:
        """Populate the camera dropdown with detected devices."""
        self.camera_device_map.clear()
        labels = []
        if not cameras:
            labels = ["Camera 0 (Default)"]
            self.camera_device_map["Camera 0 (Default)"] = 0
        else:
            for cam in cameras:
                lbl = cam["label"]
                labels.append(lbl)
                self.camera_device_map[lbl] = cam["index"]

        self.combo_camera.configure(values=labels)
        self.combo_camera.set(labels[0])

    def _handle_camera_start(self) -> None:
        selected_label = self.combo_camera.get()
        camera_idx = self.camera_device_map.get(selected_label, 0)
        self.on_camera_start(camera_idx)

    def set_camera_running_ui(self, is_running: bool, is_paused: bool = False) -> None:
        """Toggle button states when camera is running or stopped."""
        if is_running:
            self.btn_cam_start.configure(state="disabled")
            self.btn_cam_stop.configure(state="normal")
            self.btn_cam_pause.configure(
                state="normal",
                text="▶ Resume" if is_paused else "⏸ Pause"
            )
            self.btn_snapshot.configure(state="normal")
        else:
            self.btn_cam_start.configure(state="normal")
            self.btn_cam_stop.configure(state="disabled")
            self.btn_cam_pause.configure(state="disabled", text="⏸ Pause")
            self.btn_snapshot.configure(state="disabled")

    def set_video_running_ui(self, is_playing: bool) -> None:
        """Toggle video playback button text."""
        self.btn_vid_play.configure(text="⏸ Pause" if is_playing else "▶ Play")

    def set_video_progress(self, current: int, total: int, fraction: float) -> None:
        """Update video scrub/progress bar."""
        self.prog_bar.set(fraction)
        self.lbl_video_progress.configure(text=f"Frame: {current} / {total} ({fraction*100:.1f}%)")

    def _on_slider_change(self, value: float) -> None:
        self.lbl_conf_value.configure(text=f"{int(value * 100)}%")
        self.current_options.confidence_threshold = round(value, 2)
        self.on_options_changed(self.current_options)

    def _on_style_change(self, choice: str) -> None:
        self.current_options.box_style = choice
        self.on_options_changed(self.current_options)

    def _on_color_change(self, choice: str) -> None:
        self.current_options.color_palette = choice
        self.on_options_changed(self.current_options)

    def _on_toggle_change(self) -> None:
        self.current_options.show_confidence = bool(self.chk_conf.get())
        self.current_options.show_labels = bool(self.chk_labels.get())
        self.current_options.blur_faces = bool(self.chk_blur.get())
        self.on_options_changed(self.current_options)

    def adjust_threshold(self, delta: float) -> None:
        """Increment/decrement threshold via keyboard shortcuts."""
        new_val = max(0.10, min(0.99, self.slider_conf.get() + delta))
        self.slider_conf.set(new_val)
        self._on_slider_change(new_val)
