"""
Theme tokens, color palettes, and typography configurations for CustomTkinter GUI.
"""

from typing import Dict, Any

# Primary Theme
APPEARANCE_MODE = "Dark"
COLOR_THEME = "blue"

# Surface & UI Colors (Dark mode)
BG_DARK = "#0f1117"          # App root background
SURFACE_DARK = "#181b24"     # Card containers / panels
SURFACE_HOVER = "#222736"    # Hover states
BORDER_COLOR = "#2a3042"     # Subtle borders
TEXT_PRIMARY = "#f3f4f6"     # High-contrast white
TEXT_SECONDARY = "#9ca3af"   # Muted gray
TEXT_MUTED = "#6b7280"       # Faint labels

# Accent Colors
ACCENT_PRIMARY = "#3b82f6"   # Electric Blue
ACCENT_HOVER = "#2563eb"
SUCCESS_COLOR = "#10b981"    # Emerald Green
SUCCESS_HOVER = "#059669"
WARNING_COLOR = "#f59e0b"    # Amber
DANGER_COLOR = "#ef4444"     # Crimson
DANGER_HOVER = "#dc2626"

# Metrics Card Colors
METRIC_BG = "#13161f"
METRIC_BORDER = "#252b3b"

# Typography Settings
FONT_FAMILY = "Segoe UI"     # Cross-platform fallback handled by Tk
FONT_HEADING = (FONT_FAMILY, 16, "bold")
FONT_SUBHEADING = (FONT_FAMILY, 13, "bold")
FONT_BODY = (FONT_FAMILY, 12)
FONT_BODY_BOLD = (FONT_FAMILY, 12, "bold")
FONT_SMALL = (FONT_FAMILY, 11)
FONT_METRIC_VALUE = (FONT_FAMILY, 20, "bold")
FONT_METRIC_LABEL = (FONT_FAMILY, 10, "bold")
