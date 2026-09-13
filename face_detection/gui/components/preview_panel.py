"""
Main visual canvas panel for rendering images, video feeds, and camera streams.
Handles aspect-ratio scaling, smooth PIL-to-Tk rendering, and visual feedback cues.
"""

from typing import Optional, Tuple
import tkinter as tk
import customtkinter as ctk
from PIL import Image, ImageTk
import numpy as np

from ..styles import (
    SURFACE_DARK,
    BORDER_COLOR,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    TEXT_MUTED,
    ACCENT_PRIMARY,
    FONT_HEADING,
    FONT_SUBHEADING,
    FONT_BODY,
    FONT_SMALL,
)
from ...utils.media_utils import bgr_to_pil, fit_image_to_bounds


class PreviewPanel(ctk.CTkFrame):
    """Container for the primary image / video canvas with aspect-ratio preserving display."""

    def __init__(self, master):
        super().__init__(
            master,
            fg_color=SURFACE_DARK,
            border_color=BORDER_COLOR,
            border_width=1,
            corner_radius=10,
        )

        self.grid_rowconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=0)
        self.grid_columnconfigure(0, weight=1)

        # Canvas for displaying image / video frames
        self.canvas = tk.Canvas(
            self,
            bg="#0b0d13",
            highlightthickness=0,
            cursor="crosshair",
        )
        self.canvas.grid(row=0, column=0, sticky="nsew", padx=2, pady=2)
        self.canvas.bind("<Configure>", self._on_canvas_resize)

        # Bottom info strip
        self.bottom_bar = ctk.CTkFrame(self, fg_color="transparent", height=28)
        self.bottom_bar.grid(row=1, column=0, sticky="ew", padx=12, pady=(4, 6))

        self.lbl_status = ctk.CTkLabel(
            self.bottom_bar,
            text="Status: Ready | Select a mode to begin",
            font=FONT_SMALL,
            text_color=TEXT_SECONDARY,
        )
        self.lbl_status.pack(side="left")

        self.lbl_resolution = ctk.CTkLabel(
            self.bottom_bar,
            text="0 x 0",
            font=FONT_SMALL,
            text_color=TEXT_MUTED,
        )
        self.lbl_resolution.pack(side="right")

        # Internal state
        self._current_pil_image: Optional[Image.Image] = None
        self._photo_image: Optional[ImageTk.PhotoImage] = None
        self._canvas_img_id: Optional[int] = None
        self._canvas_w: int = 640
        self._canvas_h: int = 480

        # Draw initial placeholder
        self.after(100, self._render_placeholder)

    def _on_canvas_resize(self, event) -> None:
        """Handle window/canvas resizing gracefully."""
        if event.width > 50 and event.height > 50:
            self._canvas_w = event.width
            self._canvas_h = event.height
            if self._current_pil_image:
                self._draw_current_image()
            else:
                self._render_placeholder()

    def set_status(self, text: str, text_color: Optional[str] = None) -> None:
        """Update the preview status indicator text."""
        color = text_color or TEXT_SECONDARY
        self.lbl_status.configure(text=f"Status: {text}", text_color=color)

    def display_bgr_frame(self, bgr_frame: np.ndarray, source_resolution: Optional[Tuple[int, int]] = None) -> None:
        """Convert BGR OpenCV frame and render onto canvas."""
        if bgr_frame is None or bgr_frame.size == 0:
            return

        h, w = bgr_frame.shape[:2]
        if source_resolution:
            self.lbl_resolution.configure(text=f"{source_resolution[0]} x {source_resolution[1]}")
        else:
            self.lbl_resolution.configure(text=f"{w} x {h}")

        pil_img = bgr_to_pil(bgr_frame)
        self._current_pil_image = pil_img
        self._draw_current_image()

    def _draw_current_image(self) -> None:
        """Scale and blit the current PIL image to the canvas center."""
        if self._current_pil_image is None or self._canvas_w <= 10 or self._canvas_h <= 10:
            return

        scaled_img = fit_image_to_bounds(
            self._current_pil_image,
            target_w=self._canvas_w,
            target_h=self._canvas_h,
            resample=Image.Resampling.BILINEAR,
        )

        self._photo_image = ImageTk.PhotoImage(scaled_img)

        # Center on canvas
        cx = self._canvas_w // 2
        cy = self._canvas_h // 2

        self.canvas.delete("all")
        self._canvas_img_id = self.canvas.create_image(
            cx, cy, anchor=tk.CENTER, image=self._photo_image
        )

    def clear(self) -> None:
        """Reset preview back to placeholder screen."""
        self._current_pil_image = None
        self._photo_image = None
        self.lbl_resolution.configure(text="0 x 0")
        self._render_placeholder()

    def flash_feedback(self) -> None:
        """Provide a visual flash effect when a snapshot is captured."""
        self.canvas.configure(bg="#ffffff")
        self.after(60, lambda: self.canvas.configure(bg="#0b0d13"))

    def _render_placeholder(self) -> None:
        """Draw aesthetic placeholder state when no stream or image is active."""
        self.canvas.delete("all")
        cx = max(320, self._canvas_w // 2)
        cy = max(240, self._canvas_h // 2)

        # Outer subtle box
        box_w, box_h = 320, 180
        x1, y1 = cx - box_w // 2, cy - box_h // 2
        x2, y2 = cx + box_w // 2, cy + box_h // 2

        self.canvas.create_rectangle(
            x1, y1, x2, y2, outline="#1f2433", width=2, dash=(6, 4)
        )

        # Icon and text
        self.canvas.create_text(
            cx,
            cy - 35,
            text="📷",
            font=("Segoe UI", 36),
            fill="#3b82f6",
        )
        self.canvas.create_text(
            cx,
            cy + 15,
            text="Face Detection Preview",
            font=("Segoe UI", 15, "bold"),
            fill="#e5e7eb",
        )
        self.canvas.create_text(
            cx,
            cy + 40,
            text="Select Image, Video, or Start Webcam in Controls",
            font=("Segoe UI", 11),
            fill="#6b7280",
        )
