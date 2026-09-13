#!/usr/bin/env python3
"""
Face Detection System using OpenCV Deep Neural Network (DNN)
ResNet-10 Single Shot MultiBox Detector (SSD) Architecture

Unified Entry Point:
  - Default: Launches the Modern Desktop GUI (CustomTkinter)
  - CLI: python app.py --cli --mode [image|video|webcam]
  - Benchmark: python app.py --benchmark
"""

import sys
import os
import logging
from pathlib import Path

# Configure clean console logging format
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("FaceDetectionApp")


def main():
    # Detect CLI flags
    cli_flags = {"--cli", "--benchmark", "--download-model", "--help", "-h"}
    wants_cli = any(flag in sys.argv for flag in cli_flags) or ("--mode" in sys.argv and "--cli" not in sys.argv)

    if wants_cli:
        from face_detection.cli import parse_cli_args, run_cli
        args = parse_cli_args()
        run_cli(args)
    else:
        try:
            from face_detection.gui import FaceDetectionApp
            app = FaceDetectionApp()
            app.mainloop()
        except tk_error() as e:
            logger.warning(
                "Display server not found or Tkinter could not open window (%s). "
                "Switching to CLI mode. Use 'python app.py --help' for CLI options.",
                e,
            )
            from face_detection.cli import parse_cli_args, run_cli
            args = parse_cli_args(["--cli", "--mode", "image", "--help"])
            run_cli(args)


def tk_error():
    """Return Tkinter TclError safely for exception matching."""
    try:
        import tkinter
        return (tkinter.TclError, ImportError)
    except ImportError:
        return (ImportError,)


if __name__ == "__main__":
    main()