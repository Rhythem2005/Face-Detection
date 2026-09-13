"""
Model manager for verifying, validating, and downloading model assets.
Ensures network weights and architecture definitions are intact before inference.
"""

import os
import sys
import urllib.request
import logging
from pathlib import Path
from typing import Optional, Callable, Tuple

from ..config import (
    MODEL_FILENAME,
    CONFIG_FILENAME,
    MODEL_PRIMARY_PATH,
    CONFIG_PRIMARY_PATH,
    MODEL_URL,
    CONFIG_URL,
    MODEL_MIN_SIZE_BYTES,
    CONFIG_MIN_SIZE_BYTES,
)

logger = logging.getLogger(__name__)


class ModelManager:
    """Manages the lifecycle, download, and verification of OpenCV DNN face detection models."""

    def __init__(
        self,
        config_path: Optional[Path] = None,
        model_path: Optional[Path] = None,
    ):
        self.config_path = Path(config_path) if config_path else CONFIG_PRIMARY_PATH
        self.model_path = Path(model_path) if model_path else MODEL_PRIMARY_PATH

    def is_model_available(self) -> bool:
        """Check if both the config and weights files exist on disk."""
        return self.config_path.exists() and self.model_path.exists()

    def validate_model_files(self) -> Tuple[bool, str]:
        """
        Validate presence and minimum file size to prevent truncated or corrupted weights.
        Returns:
            (is_valid, status_message)
        """
        if not self.config_path.exists():
            return False, f"Missing configuration file: {self.config_path.name}"

        if not self.model_path.exists():
            return False, f"Missing model weights: {self.model_path.name}"

        config_size = self.config_path.stat().st_size
        if config_size < CONFIG_MIN_SIZE_BYTES:
            return False, (
                f"Config file appears corrupted or incomplete "
                f"({config_size} bytes, expected >= {CONFIG_MIN_SIZE_BYTES})"
            )

        model_size = self.model_path.stat().st_size
        if model_size < MODEL_MIN_SIZE_BYTES:
            return False, (
                f"Model weights file appears corrupted or incomplete "
                f"({model_size} bytes, expected >= {MODEL_MIN_SIZE_BYTES})"
            )

        return True, "Model files verified successfully."

    def ensure_model(
        self,
        progress_callback: Optional[Callable[[str, float], None]] = None,
    ) -> Tuple[Path, Path]:
        """
        Ensure model files exist and are valid. Downloads if missing.
        Args:
            progress_callback: Optional callable accepting (stage_name, percentage_float_0_to_1)
        Returns:
            Tuple of (config_path, model_path)
        """
        is_valid, msg = self.validate_model_files()
        if is_valid:
            return self.config_path, self.model_path

        logger.info("Model files missing or invalid: %s. Initiating download...", msg)

        # Download Config file if needed
        if (
            not self.config_path.exists()
            or self.config_path.stat().st_size < CONFIG_MIN_SIZE_BYTES
        ):
            self._download_file(
                CONFIG_URL,
                self.config_path,
                "Downloading Model Architecture (deploy.prototxt)",
                progress_callback,
            )

        # Download Model weights if needed
        if (
            not self.model_path.exists()
            or self.model_path.stat().st_size < MODEL_MIN_SIZE_BYTES
        ):
            self._download_file(
                MODEL_URL,
                self.model_path,
                "Downloading SSD ResNet-10 Weights (~10.6 MB)",
                progress_callback,
            )

        # Re-verify after download
        is_valid, msg = self.validate_model_files()
        if not is_valid:
            raise RuntimeError(f"Model download verification failed: {msg}")

        return self.config_path, self.model_path

    def _download_file(
        self,
        url: str,
        dest_path: Path,
        description: str,
        progress_callback: Optional[Callable[[str, float], None]] = None,
    ) -> None:
        """Download file with progress reporting and atomic write."""
        temp_dest = dest_path.with_suffix(".tmp")
        if progress_callback:
            progress_callback(f"{description} (Connecting...)", 0.0)

        def _reporthook(block_num: int, block_size: int, total_size: int):
            if total_size > 0:
                downloaded = block_num * block_size
                fraction = min(1.0, downloaded / total_size)
                if progress_callback:
                    progress_callback(
                        f"{description}: {downloaded // 1024}/{total_size // 1024} KB ({fraction*100:.1f}%)",
                        fraction,
                    )
            else:
                if progress_callback:
                    progress_callback(f"{description}: Downloading...", 0.5)

        try:
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            logger.info("Downloading %s to %s", url, dest_path)
            urllib.request.urlretrieve(url, str(temp_dest), reporthook=_reporthook)

            # Atomic replace
            if temp_dest.exists():
                temp_dest.replace(dest_path)
            logger.info("Downloaded %s successfully.", dest_path.name)
        except Exception as e:
            if temp_dest.exists():
                temp_dest.unlink(missing_ok=True)
            raise RuntimeError(f"Failed to download {description} from {url}: {e}") from e
