"""
Real-time statistics dashboard cards displaying detection metrics.
"""

import customtkinter as ctk
from typing import Optional
from ..styles import (
    SURFACE_DARK,
    METRIC_BG,
    METRIC_BORDER,
    BORDER_COLOR,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    ACCENT_PRIMARY,
    SUCCESS_COLOR,
    WARNING_COLOR,
    FONT_METRIC_VALUE,
    FONT_METRIC_LABEL,
    FONT_SMALL,
)


class MetricCard(ctk.CTkFrame):
    """Individual metric indicator card with icon, title, and dynamic value."""

    def __init__(self, master, icon: str, label: str, default_value: str, accent_color: str):
        super().__init__(
            master,
            fg_color=METRIC_BG,
            border_color=METRIC_BORDER,
            border_width=1,
            corner_radius=8,
        )

        self.grid_columnconfigure(0, weight=1)

        # Header with Icon & Label
        header_frame = ctk.CTkFrame(self, fg_color="transparent")
        header_frame.grid(row=0, column=0, sticky="ew", padx=12, pady=(8, 2))

        self.lbl_icon = ctk.CTkLabel(
            header_frame,
            text=icon,
            font=("Segoe UI", 13),
            text_color=accent_color,
        )
        self.lbl_icon.pack(side="left", padx=(0, 5))

        self.lbl_title = ctk.CTkLabel(
            header_frame,
            text=label.upper(),
            font=FONT_METRIC_LABEL,
            text_color=TEXT_SECONDARY,
        )
        self.lbl_title.pack(side="left")

        # Value Label
        self.lbl_value = ctk.CTkLabel(
            self,
            text=default_value,
            font=FONT_METRIC_VALUE,
            text_color=TEXT_PRIMARY,
        )
        self.lbl_value.grid(row=1, column=0, sticky="w", padx=14, pady=(0, 8))

    def set_value(self, value_text: str):
        self.lbl_value.configure(text=value_text)


class StatsPanel(ctk.CTkFrame):
    """Horizontal grid of metric cards displaying real-time analytics."""

    def __init__(self, master):
        super().__init__(
            master,
            fg_color=SURFACE_DARK,
            border_color=BORDER_COLOR,
            border_width=1,
            corner_radius=10,
        )

        # 4 equal columns
        for c in range(4):
            self.grid_columnconfigure(c, weight=1, uniform="stat_col")
        self.grid_rowconfigure(0, weight=1)

        self.card_faces = MetricCard(
            self, icon="👤", label="Faces Detected", default_value="0", accent_color=ACCENT_PRIMARY
        )
        self.card_faces.grid(row=0, column=0, padx=6, pady=6, sticky="nsew")

        self.card_fps = MetricCard(
            self, icon="⚡", label="Real-time FPS", default_value="0.0", accent_color=SUCCESS_COLOR
        )
        self.card_fps.grid(row=0, column=1, padx=6, pady=6, sticky="nsew")

        self.card_latency = MetricCard(
            self, icon="⏱️", label="Inference Time", default_value="0.0 ms", accent_color=WARNING_COLOR
        )
        self.card_latency.grid(row=0, column=2, padx=6, pady=6, sticky="nsew")

        self.card_conf = MetricCard(
            self, icon="🎯", label="Avg Confidence", default_value="0.0%", accent_color="#a855f7"
        )
        self.card_conf.grid(row=0, column=3, padx=6, pady=6, sticky="nsew")

    def update_stats(
        self,
        face_count: int,
        fps: float,
        latency_ms: float,
        avg_confidence: float,
    ) -> None:
        """Update metric card values."""
        self.card_faces.set_value(str(face_count))
        self.card_fps.set_value(f"{fps:.1f}")
        self.card_latency.set_value(f"{latency_ms:.1f} ms")
        self.card_conf.set_value(f"{avg_confidence * 100:.1f}%")

    def reset(self) -> None:
        """Reset all cards to zero state."""
        self.update_stats(0, 0.0, 0.0, 0.0)
