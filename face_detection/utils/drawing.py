"""
Visual rendering engine for stylish bounding boxes, HUD metrics, and privacy filters.
Provides Cyberpunk corner brackets, semi-transparent label pills, and Gaussian face blurring.
"""

from typing import Tuple, List, Optional
import cv2
import numpy as np

from ..config import (
    BOX_STYLE_CYBER,
    BOX_STYLE_RECTANGLE,
    BOX_STYLE_BLUR,
    COLOR_PALETTES,
    DEFAULT_PALETTE,
    DetectionOptions,
)
from ..model.detector import DetectionBox, DetectionResult


class VisualRenderer:
    """Renders high-grade overlays, bounding boxes, and HUD metrics onto video/image frames."""

    def __init__(self, options: Optional[DetectionOptions] = None):
        self.options = options or DetectionOptions()

    def update_options(self, options: DetectionOptions) -> None:
        """Update current rendering preferences."""
        self.options = options

    def get_bgr_color(self) -> Tuple[int, int, int]:
        """Resolve BGR color from configured palette name."""
        palette = COLOR_PALETTES.get(self.options.color_palette, COLOR_PALETTES[DEFAULT_PALETTE])
        return palette[0]

    def render(
        self,
        frame: np.ndarray,
        result: DetectionResult,
        render_hud: bool = False,
        fps: Optional[float] = None,
    ) -> np.ndarray:
        """
        Draw annotations onto a copy of the input frame.
        """
        if frame is None or frame.size == 0:
            return frame

        annotated = frame.copy()
        color = self.get_bgr_color()

        for idx, box in enumerate(result.boxes, start=1):
            # 1. Privacy Blur if enabled or if box style is BLUR
            if self.options.blur_faces or self.options.box_style == BOX_STYLE_BLUR:
                self._apply_gaussian_blur(annotated, box)

            # 2. Draw Bounding Box according to style
            if self.options.box_style == BOX_STYLE_CYBER:
                self._draw_cyber_corners(annotated, box, color)
            elif self.options.box_style == BOX_STYLE_RECTANGLE:
                self._draw_rectangle(annotated, box, color)
            elif self.options.box_style == BOX_STYLE_BLUR:
                self._draw_dashed_rect(annotated, box, color)
            else:
                self._draw_cyber_corners(annotated, box, color)

            # 3. Draw Pill Label if enabled
            if self.options.show_labels:
                label_text = f"#{idx}"
                if self.options.show_confidence:
                    label_text += f" {box.confidence * 100:.1f}%"
                self._draw_label_pill(annotated, box, label_text, color)

        # 4. Optional HUD overlay (for exported media or direct view)
        if render_hud:
            self._draw_hud(annotated, result.count, result.latency_ms, fps)

        return annotated

    def _draw_cyber_corners(
        self,
        img: np.ndarray,
        box: DetectionBox,
        color: Tuple[int, int, int],
        thickness: int = 2,
    ) -> None:
        """Draw subtle bounding box with reinforced glowing corner brackets."""
        x1, y1, x2, y2 = box.to_tuple()
        w, h = box.width, box.height

        # Faint inner box outline (semi-transparent border effect)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)

        # Length of corner brackets (25% of dimension, min 10px, max 30px)
        line_len_x = max(10, min(int(w * 0.25), 32))
        line_len_y = max(10, min(int(h * 0.25), 32))
        bracket_thickness = thickness + 1

        # Top-Left Corner
        cv2.line(img, (x1, y1), (x1 + line_len_x, y1), color, bracket_thickness, cv2.LINE_AA)
        cv2.line(img, (x1, y1), (x1, y1 + line_len_y), color, bracket_thickness, cv2.LINE_AA)

        # Top-Right Corner
        cv2.line(img, (x2, y1), (x2 - line_len_x, y1), color, bracket_thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y1), (x2, y1 + line_len_y), color, bracket_thickness, cv2.LINE_AA)

        # Bottom-Left Corner
        cv2.line(img, (x1, y2), (x1 + line_len_x, y2), color, bracket_thickness, cv2.LINE_AA)
        cv2.line(img, (x1, y2), (x1, y2 - line_len_y), color, bracket_thickness, cv2.LINE_AA)

        # Bottom-Right Corner
        cv2.line(img, (x2, y2), (x2 - line_len_x, y2), color, bracket_thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y2), (x2, y2 - line_len_y), color, bracket_thickness, cv2.LINE_AA)

    def _draw_rectangle(
        self,
        img: np.ndarray,
        box: DetectionBox,
        color: Tuple[int, int, int],
        thickness: int = 2,
    ) -> None:
        """Standard solid bounding box."""
        x1, y1, x2, y2 = box.to_tuple()
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)

    def _draw_dashed_rect(
        self,
        img: np.ndarray,
        box: DetectionBox,
        color: Tuple[int, int, int],
    ) -> None:
        """Subtle dashed border for privacy blur."""
        x1, y1, x2, y2 = box.to_tuple()
        cv2.rectangle(img, (x1, y1), (x2, y2), (180, 180, 180), 1, cv2.LINE_AA)

    def _draw_label_pill(
        self,
        img: np.ndarray,
        box: DetectionBox,
        text: str,
        color: Tuple[int, int, int],
    ) -> None:
        """
        Draw a dark semi-transparent pill badge behind high-contrast text.
        Guarantees readability regardless of background lightness or complex scene.
        """
        font = cv2.FONT_HERSHEY_DUPLEX
        font_scale = 0.52
        font_thickness = 1

        (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, font_thickness)

        pad_x = 7
        pad_y = 5

        # Place pill above box if there's room, otherwise inside top of box
        x1, y1 = box.x1, box.y1
        img_h, img_w = img.shape[:2]

        if y1 - text_h - (pad_y * 2) > 5:
            pill_y2 = y1 - 3
            pill_y1 = pill_y2 - text_h - (pad_y * 2)
        else:
            pill_y1 = y1 + 3
            pill_y2 = pill_y1 + text_h + (pad_y * 2)

        pill_x1 = max(0, x1)
        pill_x2 = min(img_w - 1, pill_x1 + text_w + (pad_x * 2))

        # Alpha blend dark background
        sub_img = img[pill_y1:pill_y2, pill_x1:pill_x2]
        if sub_img.size > 0:
            dark_rect = np.zeros_like(sub_img, dtype=np.uint8)
            cv2.addWeighted(sub_img, 0.25, dark_rect, 0.75, 0, sub_img)
            img[pill_y1:pill_y2, pill_x1:pill_x2] = sub_img

            # Border around label
            cv2.rectangle(img, (pill_x1, pill_y1), (pill_x2, pill_y2), color, 1, cv2.LINE_AA)

            # Draw text
            text_pos = (pill_x1 + pad_x, pill_y2 - pad_y - baseline // 2)
            cv2.putText(
                img,
                text,
                text_pos,
                font,
                font_scale,
                (255, 255, 255),
                font_thickness,
                cv2.LINE_AA,
            )

    def _apply_gaussian_blur(self, img: np.ndarray, box: DetectionBox) -> None:
        """Apply heavy Gaussian blur to the face region for privacy protection."""
        x1, y1, x2, y2 = box.to_tuple()
        face_roi = img[y1:y2, x1:x2]
        if face_roi.size > 0:
            # Kernel size must be odd and proportional to face dimensions
            kw = max(15, (box.width // 4) * 2 + 1)
            kh = max(15, (box.height // 4) * 2 + 1)
            blurred = cv2.GaussianBlur(face_roi, (kw, kh), sigmaX=30)
            img[y1:y2, x1:x2] = blurred

    def _draw_hud(
        self,
        img: np.ndarray,
        face_count: int,
        latency_ms: float,
        fps: Optional[float] = None,
    ) -> None:
        """Render floating status HUD in upper-left corner of the frame."""
        hud_lines = [
            f"FACES: {face_count}",
            f"LATENCY: {latency_ms:.1f}ms",
        ]
        if fps is not None and fps > 0:
            hud_lines.insert(1, f"FPS: {fps:.1f}")

        x, y = 14, 26
        line_height = 22

        # Draw semi-transparent HUD background
        hud_w = 175
        hud_h = (len(hud_lines) * line_height) + 12
        sub_img = img[y - 18: y - 18 + hud_h, x - 8: x - 8 + hud_w]
        if sub_img.size > 0:
            overlay = np.zeros_like(sub_img)
            cv2.addWeighted(sub_img, 0.3, overlay, 0.7, 0, sub_img)
            img[y - 18: y - 18 + hud_h, x - 8: x - 8 + hud_w] = sub_img
            cv2.rectangle(
                img,
                (x - 8, y - 18),
                (x - 8 + hud_w, y - 18 + hud_h),
                (50, 60, 80),
                1,
                cv2.LINE_AA,
            )

        for line in hud_lines:
            cv2.putText(
                img,
                line,
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 200),
                1,
                cv2.LINE_AA,
            )
            y += line_height
