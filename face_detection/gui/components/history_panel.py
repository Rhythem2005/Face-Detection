"""
History panel tracking detections, snapshots, and exported media generated in the session.
Provides direct file actions and reveals saved files in the system file manager.
"""

import sys
import subprocess
from pathlib import Path
from typing import Optional, List
import customtkinter as ctk

from ..styles import (
    SURFACE_DARK,
    BORDER_COLOR,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    TEXT_MUTED,
    ACCENT_PRIMARY,
    FONT_SUBHEADING,
    FONT_BODY,
    FONT_BODY_BOLD,
    FONT_SMALL,
)
from ...config import OUTPUTS_DIR


class HistoryItemCard(ctk.CTkFrame):
    """Card representing a single saved asset."""

    def __init__(self, master, file_path: Path, item_type: str, face_count: int):
        super().__init__(
            master,
            fg_color="#12151e",
            border_color=BORDER_COLOR,
            border_width=1,
            corner_radius=6,
        )

        self.file_path = file_path

        # Top row: Type badge & face count
        top_row = ctk.CTkFrame(self, fg_color="transparent")
        top_row.pack(fill="x", padx=8, pady=(6, 2))

        badge_color = "#3b82f6" if "SNAP" in item_type else ("#10b981" if "IMG" in item_type else "#8b5cf6")
        lbl_badge = ctk.CTkLabel(
            top_row,
            text=f"[{item_type}]",
            font=("Segoe UI", 10, "bold"),
            text_color=badge_color,
        )
        lbl_badge.pack(side="left")

        lbl_faces = ctk.CTkLabel(
            top_row,
            text=f"{face_count} face{'s' if face_count != 1 else ''}",
            font=FONT_SMALL,
            text_color=TEXT_SECONDARY,
        )
        lbl_faces.pack(side="right")

        # Middle row: Filename
        lbl_name = ctk.CTkLabel(
            self,
            text=file_path.name,
            font=FONT_SMALL,
            text_color=TEXT_PRIMARY,
            anchor="w",
        )
        lbl_name.pack(fill="x", padx=8, pady=(0, 4))

        # Bottom row: Actions
        btn_row = ctk.CTkFrame(self, fg_color="transparent")
        btn_row.pack(fill="x", padx=8, pady=(0, 6))

        btn_open = ctk.CTkButton(
            btn_row,
            text="Open File",
            height=24,
            font=FONT_SMALL,
            fg_color="#1f2433",
            hover_color="#2b3247",
            command=self._open_file,
        )
        btn_open.pack(side="left", fill="x", expand=True, padx=(0, 2))

    def _open_file(self) -> None:
        """Cross-platform open file in default viewer."""
        try:
            if sys.platform == "darwin":
                subprocess.run(["open", str(self.file_path)], check=False)
            elif sys.platform.startswith("win"):
                import os
                os.startfile(str(self.file_path))
            else:
                subprocess.run(["xdg-open", str(self.file_path)], check=False)
        except Exception as e:
            print(f"Failed to open file: {e}")


class HistoryPanel(ctk.CTkFrame):
    """Session history drawer listing exported results and snapshots."""

    def __init__(self, master):
        super().__init__(
            master,
            fg_color=SURFACE_DARK,
            border_color=BORDER_COLOR,
            border_width=1,
            corner_radius=10,
        )

        self.grid_rowconfigure(1, weight=1)
        self.grid_columnconfigure(0, weight=1)

        # Header with Open Folder shortcut
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=12, pady=(10, 6))

        lbl_title = ctk.CTkLabel(
            header,
            text="SESSION EXPORTS",
            font=FONT_SUBHEADING,
            text_color=TEXT_PRIMARY,
        )
        lbl_title.pack(side="left")

        btn_folder = ctk.CTkButton(
            header,
            text="📁 Open Folder",
            height=26,
            font=FONT_SMALL,
            fg_color="#272f42",
            hover_color="#333c54",
            command=self._open_outputs_dir,
        )
        btn_folder.pack(side="right")

        # Scrollable container for cards
        self.scroll_cards = ctk.CTkScrollableFrame(self, fg_color="transparent")
        self.scroll_cards.grid(row=1, column=0, sticky="nsew", padx=6, pady=(0, 6))

        self.lbl_empty = ctk.CTkLabel(
            self.scroll_cards,
            text="No exported media yet.\nSnapshots and saved files will appear here.",
            font=FONT_SMALL,
            text_color=TEXT_MUTED,
            justify="center",
        )
        self.lbl_empty.pack(pady=40)

        self.item_count = 0

    def add_item(self, file_path: Path, item_type: str, face_count: int) -> None:
        """Add an item card to the history stack."""
        if self.item_count == 0:
            self.lbl_empty.pack_forget()

        card = HistoryItemCard(self.scroll_cards, file_path, item_type, face_count)
        # Pack at top of list
        card.pack(fill="x", pady=4)
        self.item_count += 1

    def _open_outputs_dir(self) -> None:
        """Open outputs folder in OS file explorer."""
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        try:
            if sys.platform == "darwin":
                subprocess.run(["open", str(OUTPUTS_DIR)], check=False)
            elif sys.platform.startswith("win"):
                import os
                os.startfile(str(OUTPUTS_DIR))
            else:
                subprocess.run(["xdg-open", str(OUTPUTS_DIR)], check=False)
        except Exception as e:
            print(f"Failed to open outputs dir: {e}")
