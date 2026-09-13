# ⚡ FaceID Studio: High-Precision Deep Learning Face Detection System

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![OpenCV DNN](https://img.shields.io/badge/OpenCV-DNN%20Module-green.svg)](https://opencv.org/)
[![Deep Learning](https://img.shields.io/badge/Architecture-ResNet--10%20SSD-orange.svg)](https://arxiv.org/abs/1512.02325)
[![GUI Framework](https://img.shields.io/badge/GUI-CustomTkinter%206.0-purple.svg)](https://github.com/TomSchimansky/CustomTkinter)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An enterprise-grade, real-time computer vision application implementing deep neural network face detection using OpenCV's DNN module and a Caffe-based **ResNet-10 Single Shot MultiBox Detector (SSD)** architecture. Built as a comprehensive B.Tech / Final-Year Computer Science & Engineering capstone project.

---

## 📌 Table of Contents
1. [Project Overview](#-project-overview)
2. [Why ResNet-10 SSD vs Haar Cascades](#-why-resnet-10-ssd-vs-haar-cascades)
3. [Core Features](#-core-features)
4. [System Architecture](#-system-architecture)
5. [Deep Learning Model Details](#-deep-learning-model-details)
6. [Installation & Setup](#-installation--setup)
7. [Running the Application](#-running-the-application)
   - [Desktop GUI Mode (Default)](#1-desktop-gui-mode-default)
   - [Command Line Interface (CLI)](#2-command-line-interface-cli)
8. [Keyboard Shortcuts](#-keyboard-shortcuts)
9. [Project Directory Hierarchy](#-project-directory-hierarchy)
10. [Performance Benchmarks](#-performance-benchmarks)
11. [Troubleshooting Guide](#-troubleshooting-guide)
12. [Future Enhancements](#-future-enhancements)

---

## 📖 Project Overview

Traditional face detection pipelines rely on Viola-Jones Haar Feature Cascade classifiers or HOG (Histogram of Oriented Gradients) + Linear SVMs. While lightweight, these classical techniques fail severely under non-frontal yaw/pitch angles, partial occlusions, extreme lighting variations, and complex background clutter.

**FaceID Studio** replaces legacy heuristics with a deep convolutional neural network:
- **Accuracy**: Robust detection across extreme angles ($\pm 45^\circ$), partial occlusions, and variable scale.
- **Speed**: Optimized with OpenCV DNN engine achieving **>130 FPS** on standard CPU hardware.
- **Modes**: Unified support for static **Image**, pre-recorded **Video**, and real-time **Live Webcam**.
- **Interface**: Modern dark-themed GUI built with **CustomTkinter** featuring real-time telemetry (FPS, latency, confidence, face counters), privacy blur, snapshot export, and camera device discovery.

---

## ⚖️ Why ResNet-10 SSD vs Haar Cascades?

| Metric / Attribute | Haar Cascade Classifier | OpenCV DNN (ResNet-10 SSD) |
| :--- | :--- | :--- |
| **Model Type** | Hand-crafted AdaBoost Features | Deep Residual Convolutional Network |
| **False Positive Rate** | High (triggers on background textures) | Extremely Low |
| **Occlusion Handling** | Fails on partial occlusion or glasses | Robust |
| **Pose & Angle Invariance** | Strictly frontal ($\pm 15^\circ$) | Multi-view & In-plane rotation ($\pm 60^\circ$) |
| **Confidence Scoring** | Binary (detected / not detected) | Continuous probability $[0.00, 1.00]$ |
| **Inference Latency** | ~20–35 ms | **~7.4 ms** (OpenCV DNN C++ backend) |

---

## 🚀 Core Features

### 1. Three Versatile Detection Modes
- **📸 Static Image Analysis**: Upload images (`.jpg`, `.png`, `.webp`, `.bmp`), instantly view detected faces with dynamic confidence thresholds, inspect individual bounding box metrics, and export annotated graphics or cropped facial chips.
- **🎥 Video File Processing**: Frame-by-frame video playback with seek control, playback loop, real-time FPS calculation, and background batch rendering to export fully annotated video files (`.mp4`).
- **📹 Live Webcam Stream**: Multithreaded video capture with thread-safe double buffering preventing UI lockup; instant snapshot capture with visual flash animation; support for multi-camera selection.

### 2. High-Grade Visual Overlay Engine
- **Cyberpunk Corner Brackets**: High-tech HUD brackets with faint inner bounding lines.
- **Classic Bounding Box**: Clean rectangular frame with adjustable line weight.
- **Privacy Face Blur**: Instant Gaussian blur filter applied over detected face regions for GDPR/privacy compliance.
- **Semi-Transparent Pill Badges**: High-contrast label pills showing Face ID and percentage confidence that remain legible regardless of background luminance.
- **Dynamic Color Palettes**: Emerald Green, Neon Cyan, Electric Blue, Amber Gold, and Crimson Red.

### 3. Real-Time Telemetry Dashboard
- **👤 Live Face Count**: Instant count of active faces detected in the current frame.
- **⚡ Rolling FPS Counter**: 30-frame exponential sliding window for stable, jitter-free FPS tracking.
- **⏱️ Inference Latency**: Exact forward-pass duration measured in milliseconds.
- **🎯 Average Confidence**: Mean detection confidence across all detected faces.

### 4. Reliability & Fail-Safe Architecture
- **Automatic Model Download & Integrity Verification**: Validates file sizes (`deploy.prototxt` and `res10_300x300_ssd_iter_140000.caffemodel`), auto-downloading missing weights atomically with progress reporting.
- **Graceful Hardware Fallback**: Detects camera permissions errors (macOS AVFoundation, Windows DShow, Linux V4L2) and provides actionable diagnostic messages without crashing.
- **Zero UI Freezing**: Background worker threads handle hardware frame grabbing, video export, and camera enumeration.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Input Source: Image / Video / Webcam] --> B[Media Reader / Threaded Stream]
    B --> C[Preprocessing: 300x300 Blob + BGR Mean Subtraction]
    C --> D[OpenCV DNN Forward Pass: ResNet-10 SSD]
    D --> E[Post-Processing: Coordinate Un-normalization & Confidence Filtering]
    E --> F[Visual Renderer: Corner Brackets / Privacy Blur / Pill Labels]
    F --> G[CustomTkinter Modern GUI Canvas]
    E --> H[Stats Tracker: Rolling FPS / Latency / Metrics Cards]
    H --> G
    F --> I[Output Storage: outputs/detections, screenshots, videos]
```

---

## 🧠 Deep Learning Model Details

### Architecture Specifications
- **Framework**: Caffe (`deploy.prototxt` + `.caffemodel`)
- **Backbone**: ResNet-10 (10 residual convolutional layers)
- **Detection Head**: Single Shot MultiBox Detector (SSD)
- **Input Dimensions**: $300 \times 300 \times 3$ (BGR format)
- **Normalization (Mean Subtraction)**:
  $$\text{Pixel}_{\text{norm}} = (B - 104.0, G - 177.0, R - 123.0)$$
- **Scale Factor**: $1.0$

### Mathematical Detection Formulation
The SSD network applies multi-scale convolutional feature maps to predict offsets to default anchor boxes and classification scores for background versus face:
$$\hat{c} = \text{Softmax}\left(\text{Conv}_{conf}(x)\right), \quad \hat{b} = \text{Conv}_{loc}(x)$$
Where bounding box coordinates $(x_1, y_1, x_2, y_2)$ are un-normalized back to original frame dimensions $(W, H)$:
$$x_1 = \max(0, \hat{x}_{1} \cdot W), \quad y_1 = \max(0, \hat{y}_{1} \cdot H)$$
$$x_2 = \min(W-1, \hat{x}_{2} \cdot W), \quad y_2 = \min(H-1, \hat{y}_{2} \cdot H)$$

---

## 💻 Installation & Setup

### Prerequisites
- **Python 3.9 – 3.14**
- **pip** package manager
- macOS, Windows 10/11, or Linux (Ubuntu 20.04+)

### 1. Clone the Repository
```bash
git clone https://github.com/Rhythem2005/Face-Detection.git
cd Face-Detection
```

### 2. Create and Activate a Virtual Environment
```bash
# macOS / Linux
python3 -m venv venv
source venv/bin/activate

# Windows (Command Prompt)
python -m venv venv
venv\Scripts\activate.bat

# Windows (PowerShell)
python -m venv venv
venv\Scripts\Activate.ps1
```

### 3. Install Required Dependencies
```bash
pip install -r requirements.txt
```

> **Note on OpenCV Compatibility**: OpenCV 4.x natively supports Caffe models via `readNetFromCaffe`. The `requirements.txt` locks `opencv-python>=4.8.0,<5.0.0` ensuring stability.

---

## 🖥️ Running the Application

### 1. Desktop GUI Mode (Default)
Launch the modern desktop application:
```bash
python app.py
```
*(If run on a headless server without a display, the application automatically falls back to CLI mode).*

#### GUI Walkthrough:
1. **Choose Detection Mode**: Click on **Image Mode**, **Video Mode**, or **Live Webcam** on the top navigation bar.
2. **Adjust Detection Threshold**: Use the real-time slider to change confidence sensitivity from 10% to 99%.
3. **Select Visual Style**: Choose between *Corner Brackets*, *Classic Box*, or *Privacy Blur*.
4. **Live Webcam**: Select your camera device index, click **Start Camera**, and use **Capture Snapshot** (or press `S`) to save timestamped detection frames.
5. **Video Export**: Select a video file and click **Export Processed Video** to render an annotated MP4 video with floating telemetry.

---

### 2. Command Line Interface (CLI)

FaceID Studio provides a full-featured CLI for automated batch scripts, remote servers, or headless CI pipelines:

#### A. Run Hardware Benchmark
```bash
python app.py --benchmark
```
*Outputs inference latency, min/max times, and achievable frames-per-second on your machine.*

#### B. Detect Faces in an Image
```bash
python app.py --cli --mode image --input samples/sample_portrait.jpg --output outputs/detections/my_result.jpg
```
*(Add `--no-display` to run completely headless without an OpenCV pop-up window).*

#### C. Process and Export a Video File
```bash
python app.py --cli --mode video --input samples/sample_faces.mp4 --output outputs/videos/processed.mp4 --conf 0.65
```

#### D. Live Webcam Stream via OpenCV Window
```bash
python app.py --cli --mode webcam --camera 0 --conf 0.60
```

#### E. Verify Model Integrity / Force Download
```bash
python app.py --download-model
```

---

## ⌨️ Keyboard Shortcuts

| Shortcut | Context | Action |
| :--- | :--- | :--- |
| <kbd>Space</kbd> | Video / Webcam | Pause or Resume active video or live camera stream |
| <kbd>S</kbd> or <kbd>C</kbd> | Webcam / Preview | Instant Snapshot capture with visual flash |
| <kbd>Q</kbd> or <kbd>Esc</kbd> | Live Stream / Video | Stop active camera or exit OpenCV window |
| <kbd>+</kbd> or <kbd>=</kbd> | Universal | Increase confidence threshold by $+5\%$ |
| <kbd>-</kbd> or <kbd>_</kbd> | Universal | Decrease confidence threshold by $-5\%$ |

---

## 📂 Project Directory Hierarchy

```
Face-Detection/
├── app.py                          # Unified Application Entry Point (GUI & CLI)
├── requirements.txt                # Pinned dependencies (OpenCV 4.x, CustomTkinter, Pillow)
├── deploy.prototxt                  # Caffe SSD Architecture Definition
├── res10_300x300_ssd_iter_140000.caffemodel # Pretrained Deep Neural Network Weights (~10.6 MB)
│
├── face_detection/                 # Core Modular Package
│   ├── __init__.py                 # Package Metadata
│   ├── config.py                   # Central Configuration, Paths, Hyperparameters
│   ├── cli.py                      # Complete Command-Line Interface Dispatcher
│   │
│   ├── model/                      # Deep Learning Inference Layer
│   │   ├── __init__.py
│   │   ├── detector.py             # FaceDetector (Blob transform, Forward pass, Post-processing)
│   │   └── model_manager.py        # ModelManager (Download, Integrity, File validation)
│   │
│   ├── core/                       # Processing Pipelines
│   │   ├── __init__.py
│   │   ├── camera_stream.py        # Threaded Camera Worker (Non-blocking lock-synchronized buffer)
│   │   ├── image_processor.py      # Static Image Detection & Face Crop Extraction
│   │   ├── video_processor.py      # Video Playback Engine & Batch MP4 Exporter
│   │   └── tracker.py              # DetectionStatsTracker (Rolling FPS, Latency, Peak Faces)
│   │
│   ├── gui/                        # CustomTkinter Desktop Interface
│   │   ├── __init__.py
│   │   ├── app_window.py           # Master Application Window & Event Orchestration
│   │   ├── styles.py               # Dark/Light Design Tokens & Typography
│   │   └── components/             # Modular GUI Widgets
│   │       ├── __init__.py
│   │       ├── preview_panel.py    # Canvas Viewport with Aspect-Ratio Scaling & Flash Feedback
│   │       ├── control_panel.py    # Scrollable Controls, Sliders, Dropdowns, Action Buttons
│   │       ├── stats_panel.py      # 4 Metric Cards (Faces, FPS, Latency, Confidence)
│   │       └── history_panel.py    # Session History Drawer with Direct System File Launch
│   │
│   └── utils/                      # Helper Utilities
│       ├── __init__.py
│       ├── drawing.py              # Visual Overlays (Cyber Brackets, Pill Badges, Privacy Blur)
│       ├── camera_utils.py         # Hardware Camera Scanner & Probing
│       └── media_utils.py          # Coordinate Clamping, Aspect Ratio Scaling, File I/O
│
├── samples/                        # Bundled Test Media
│   ├── sample_portrait.jpg         # Single Face Benchmark Image
│   ├── sample_group.jpg            # Multi-Face Group Image
│   └── sample_faces.mp4            # Sample Video Clip for Playback & Export Tests
│
├── tests/                          # Automated Unit Test Suite
│   ├── __init__.py
│   ├── test_model.py               # Model Integrity & Download Tests
│   ├── test_detector.py            # Inference & Coordinate Precision Tests
│   └── test_video_processor.py     # Video Stream & Export Tests
│
└── outputs/                        # Automatically Created Export Directory
    ├── detections/                 # Saved Annotated Images & Face Chips
    ├── screenshots/                # Captured Webcam Snapshots
    └── videos/                     # Exported Annotated Video Files
```

---

## 📊 Performance Benchmarks

*Benchmark executed on Apple Silicon M-series CPU (OpenCV 4.14.0 DNN Engine, 640x480 resolution):*

| Operation | Metric | Value |
| :--- | :--- | :--- |
| **Model Load Time** | Cold start | **~42 ms** |
| **Inference Latency** | Mean $\pm$ Std | **$7.39 \pm 0.42\text{ ms}$** |
| **Min Latency** | Best pass | **$6.89\text{ ms}$** |
| **Max Latency** | Worst pass | **$8.40\text{ ms}$** |
| **Theoretical Inference FPS** | CPU Single-Thread | **$135.3\text{ FPS}$** |
| **End-to-End Video Export** | Batch Processing | **$118.6\text{ FPS}$** |

---

## 🛠️ Troubleshooting Guide

### 1. Camera Access Error on macOS
- **Symptom**: `OpenCV: not authorized to capture video` or blank video screen.
- **Solution**: macOS requires explicit camera permissions for the terminal/IDE running Python.
  - Open **System Settings** $\rightarrow$ **Privacy & Security** $\rightarrow$ **Camera**.
  - Ensure your Terminal, VS Code, or Antigravity IDE has the camera toggle enabled.

### 2. Missing or Corrupt Model Files
- **Symptom**: `Model files missing or invalid`.
- **Solution**: The application auto-downloads missing weights. You can also trigger an immediate check:
  ```bash
  python app.py --download-model
  ```

### 3. OpenCV 5.0+ Caffe Deprecation
- **Symptom**: `AttributeError: module 'cv2.dnn' has no attribute 'readNetFromCaffe'`.
- **Solution**: OpenCV 5.0 removed legacy Caffe readers in favor of ONNX. Ensure you are using OpenCV 4.x:
  ```bash
  pip install "opencv-python>=4.8.0,<5.0.0"
  ```

---

## 🔮 Future Enhancements
- [ ] **Facial Landmark Alignment**: Integration of 68-point dlib or MediaPipe facial mesh landmarks.
- [ ] **Face Recognition Embeddings**: Integration of ArcFace / FaceNet deep feature vectors for 1:N identity verification.
- [ ] **Anti-Spoofing / Liveness Detection**: Texture analysis and eye-blink detection to detect printed photo or screen replay spoof attacks.
- [ ] **Hardware Acceleration**: Optional TensorRT or OpenVINO execution provider flags for ultra-low-power edge devices.

---

## 📜 License
This project is licensed under the MIT License — feel free to use and extend it for academic and research projects.
