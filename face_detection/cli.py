"""
Command Line Interface (CLI) runner for Face Detection System.
Enables headless server runs, batch scripting, benchmarking, and OpenCV window mode.
"""

import sys
import time
import argparse
from pathlib import Path
from typing import Optional
import cv2
import numpy as np

from .config import (
    DEFAULT_CONFIDENCE,
    BOX_STYLE_CYBER,
    BOX_STYLE_RECTANGLE,
    BOX_STYLE_BLUR,
    COLOR_PALETTES,
    DEFAULT_PALETTE,
    DETECTIONS_DIR,
    SCREENSHOTS_DIR,
    VIDEOS_DIR,
    DetectionOptions,
    ensure_directories,
)
from .model.detector import FaceDetector
from .model.model_manager import ModelManager
from .core.image_processor import ImageProcessor
from .core.video_processor import VideoProcessor, VideoProcessingProgress
from .core.tracker import DetectionStatsTracker
from .utils.drawing import VisualRenderer
from .utils.media_utils import save_image, generate_timestamp_filename


def run_benchmark(detector: FaceDetector, iterations: int = 50) -> None:
    """Benchmark raw inference latency of the DNN model on CPU."""
    print("\n=======================================================")
    print("       Face Detection DNN ResNet-10 Benchmark          ")
    print("=======================================================")
    print(f"Running {iterations} iterations on simulated 640x480 frame...")

    dummy_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

    # Warm-up pass
    detector.detect(dummy_frame)

    latencies = []
    for i in range(iterations):
        t0 = time.perf_counter()
        detector.detect(dummy_frame)
        lat = (time.perf_counter() - t0) * 1000.0
        latencies.append(lat)
        if (i + 1) % 10 == 0 or i == iterations - 1:
            print(f"  Iteration {i + 1}/{iterations}: {lat:.2f} ms")

    avg_lat = sum(latencies) / len(latencies)
    min_lat = min(latencies)
    max_lat = max(latencies)
    fps = 1000.0 / avg_lat if avg_lat > 0 else 0

    print("\n--- Benchmark Results ---")
    print(f"Average Latency: {avg_lat:.2f} ms")
    print(f"Min / Max:       {min_lat:.2f} ms / {max_lat:.2f} ms")
    print(f"Achievable FPS:  {fps:.1f} FPS (Inference only)")
    print("=======================================================\n")


def run_cli_image(
    image_path: Path,
    output_path: Optional[Path],
    confidence: float,
    box_style: str,
    palette: str,
    no_display: bool,
) -> None:
    """Process a static image file via CLI."""
    ensure_directories()
    detector = FaceDetector()
    processor = ImageProcessor(detector)

    options = DetectionOptions(
        confidence_threshold=confidence,
        box_style=box_style,
        color_palette=palette,
        show_labels=True,
        show_confidence=True,
    )

    print(f"\nProcessing Image: {image_path.name}")
    print(f"Confidence Threshold: {confidence * 100:.0f}%")

    result = processor.process_file(image_path, options)

    print(f"\nDetection Complete:")
    print(f"  Faces Detected: {result.detection_result.count}")
    print(f"  Inference Time: {result.detection_result.latency_ms:.1f} ms")

    for idx, box in enumerate(result.detection_result.boxes, start=1):
        print(f"  [Face #{idx}] Confidence: {box.confidence * 100:.1f}%, Box: {box.to_tuple()}")

    # Determine destination
    dest = output_path
    if dest is None:
        dest = DETECTIONS_DIR / generate_timestamp_filename(f"detected_{image_path.stem}", "jpg")

    save_image(result.annotated_image, dest)
    print(f"\nSaved annotated image to: {dest}")

    if not no_display:
        cv2.imshow("Face Detection (Press any key to exit)", result.annotated_image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def run_cli_video(
    video_path: Path,
    output_path: Optional[Path],
    confidence: float,
    box_style: str,
    palette: str,
    no_display: bool,
) -> None:
    """Process a video file via CLI."""
    ensure_directories()
    detector = FaceDetector()
    video_proc = VideoProcessor(detector)

    options = DetectionOptions(
        confidence_threshold=confidence,
        box_style=box_style,
        color_palette=palette,
    )

    dest = output_path or (VIDEOS_DIR / generate_timestamp_filename(f"detected_{video_path.stem}", "mp4"))
    print(f"\nProcessing Video: {video_path.name} -> {dest.name}")
    print(f"Confidence Threshold: {confidence * 100:.0f}%")

    def _progress(p: VideoProcessingProgress):
        print(
            f"\r  Frame {p.current_frame}/{p.total_frames} ({p.percentage:.1f}%) | "
            f"{p.fps:.1f} FPS | Faces: {p.faces_detected_in_frame} | "
            f"ETA: {p.estimated_time_remaining_sec:.0f}s",
            end="",
            flush=True,
        )

    out_file = video_proc.export_processed_video(
        video_path=video_path,
        options=options,
        output_path=dest,
        progress_callback=_progress,
        render_hud=True,
    )
    print(f"\n\nVideo successfully exported to: {out_file}")


def run_cli_webcam(
    camera_index: int,
    confidence: float,
    box_style: str,
    palette: str,
) -> None:
    """Run real-time webcam detection with OpenCV display window."""
    ensure_directories()
    detector = FaceDetector()
    renderer = VisualRenderer(
        DetectionOptions(
            confidence_threshold=confidence,
            box_style=box_style,
            color_palette=palette,
        )
    )
    tracker = DetectionStatsTracker(window_size=30)

    print(f"\nInitializing Camera {camera_index}...")
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"Error: Could not open Camera {camera_index}. Check device and permissions.")
        sys.exit(1)

    print("Webcam stream started successfully.")
    print("Controls:")
    print("  'q' or Esc: Quit")
    print("  '+' or '=': Increase confidence")
    print("  '-' or '_': Decrease confidence")
    print("  's': Capture snapshot")
    print("  'p': Pause / Resume")

    threshold = confidence
    paused = False
    last_frame = None

    try:
        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret or frame is None:
                    print("\nWarning: Dropped frame from camera.")
                    time.sleep(0.03)
                    continue
                last_frame = frame
            else:
                frame = last_frame

            result = detector.detect(frame, threshold)
            tracker.update_frame(
                face_count=result.count,
                latency_ms=result.latency_ms,
                confidences=[b.confidence for b in result.boxes],
            )

            metrics = tracker.get_snapshot()
            annotated = renderer.render(
                frame=frame,
                result=result,
                render_hud=True,
                fps=metrics.fps,
            )

            cv2.imshow("FaceID Live Stream (OpenCV)", annotated)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break
            elif key in (ord("+"), ord("=")):
                threshold = min(0.99, round(threshold + 0.05, 2))
                print(f"Confidence threshold: {threshold * 100:.0f}%")
            elif key in (ord("-"), ord("_")):
                threshold = max(0.10, round(threshold - 0.05, 2))
                print(f"Confidence threshold: {threshold * 100:.0f}%")
            elif key == ord("s"):
                snap_path = SCREENSHOTS_DIR / generate_timestamp_filename("cli_snapshot", "jpg")
                save_image(annotated, snap_path)
                print(f"\nSnapshot captured: {snap_path}")
            elif key == ord("p"):
                paused = not paused
                print("Stream Paused." if paused else "Stream Resumed.")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("\nWebcam session ended.")


def parse_cli_args(args: Optional[list] = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Face Detection System using OpenCV DNN (ResNet-10 SSD)"
    )
    parser.add_argument("--cli", action="store_true", help="Run in command-line mode instead of GUI")
    parser.add_argument(
        "--mode",
        choices=["image", "video", "webcam"],
        default="image",
        help="Detection mode (image, video, or webcam)",
    )
    parser.add_argument("--input", "-i", type=str, help="Path to input image or video file")
    parser.add_argument("--output", "-o", type=str, help="Path to save output media")
    parser.add_argument(
        "--conf",
        "-c",
        type=float,
        default=DEFAULT_CONFIDENCE,
        help=f"Confidence threshold 0.10 to 0.99 (default: {DEFAULT_CONFIDENCE})",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera device index for webcam mode (default: 0)",
    )
    parser.add_argument(
        "--box-style",
        choices=[BOX_STYLE_CYBER, BOX_STYLE_RECTANGLE, BOX_STYLE_BLUR],
        default=BOX_STYLE_CYBER,
        help="Bounding box visual style",
    )
    parser.add_argument(
        "--palette",
        choices=list(COLOR_PALETTES.keys()),
        default=DEFAULT_PALETTE,
        help="Color theme for bounding boxes",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Do not display GUI/OpenCV preview window (headless)",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run inference speed benchmark on local CPU",
    )
    parser.add_argument(
        "--download-model",
        action="store_true",
        help="Verify or download model weights and configuration",
    )

    return parser.parse_args(args)


def run_cli(args: argparse.Namespace) -> None:
    """Dispatch CLI command."""
    if args.download_model:
        mgr = ModelManager()
        is_valid, msg = mgr.validate_model_files()
        if is_valid:
            print("Model files are intact and verified.")
        else:
            print(f"Downloading model assets: {msg}")
            mgr.ensure_model()
            print("Model assets verified and ready.")
        return

    if args.benchmark:
        detector = FaceDetector()
        run_benchmark(detector)
        return

    if args.mode == "image":
        if not args.input:
            print("Error: --input <path_to_image> is required for image mode.")
            sys.exit(1)
        run_cli_image(
            image_path=Path(args.input),
            output_path=Path(args.output) if args.output else None,
            confidence=args.conf,
            box_style=args.box_style,
            palette=args.palette,
            no_display=args.no_display,
        )

    elif args.mode == "video":
        if not args.input:
            print("Error: --input <path_to_video> is required for video mode.")
            sys.exit(1)
        run_cli_video(
            video_path=Path(args.input),
            output_path=Path(args.output) if args.output else None,
            confidence=args.conf,
            box_style=args.box_style,
            palette=args.palette,
            no_display=args.no_display,
        )

    elif args.mode == "webcam":
        run_cli_webcam(
            camera_index=args.camera,
            confidence=args.conf,
            box_style=args.box_style,
            palette=args.palette,
        )
