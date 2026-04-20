# Face Detection using Deep Neural Network (DNN)

This project implements a high-accuracy face detection system using OpenCV's Deep Neural Network (DNN) module with a pre-trained ResNet-10 SSD model. It is significantly more accurate than traditional Haar Cascade classifiers and handles variations in face orientation and lighting much better.

## Features

- **Image Detection**: Detect faces in static images.
- **Real-time Detection**: Live face detection using your computer's webcam.
- **Dynamic Thresholding**: Adjust the confidence threshold in real-time using `+` and `-` keys.
- **Auto-Download**: Automatically downloads the required model weights and configuration files if they are missing.

## Requirements

- Python 3.x
- OpenCV (`opencv-python`)

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/Rhythem2005/Face-Detection.git
   cd Face-Detection
   ```

2. Install dependencies:
   ```bash
   pip install opencv-python
   ```

## Usage

Run the main application:

```bash
python app.py
```

Follow the on-screen prompts:
1. Select `1` to detect faces in a specific image file.
2. Select `2` for real-time webcam detection.

### Real-time Controls
- `q`: Quit the application.
- `+`: Increase confidence threshold (more strict).
- `-`: Decrease confidence threshold (less strict).

## How it Works

The project uses a Caffe-based ResNet-10 architecture with Single Shot MultiBox Detector (SSD) framework.
- **Model weights**: `res10_300x300_ssd_iter_140000.caffemodel`
- **Config file**: `deploy.prototxt`
