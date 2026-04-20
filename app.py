"""
Face Detection using OpenCV DNN (Deep Neural Network)
AIML Practical Program - High Accuracy Version

Uses a pre-trained ResNet SSD model — far more accurate than Haar Cascade.
No extra installs needed beyond opencv-python.
"""

import cv2
import urllib.request
import os

MODEL_FILE   = "res10_300x300_ssd_iter_140000.caffemodel"
CONFIG_FILE  = "deploy.prototxt"

MODEL_URL  = "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"
CONFIG_URL = "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"

def download_model():
    """Download DNN model files if they don't already exist."""
    if not os.path.exists(CONFIG_FILE):
        print("Downloading model config...")
        urllib.request.urlretrieve(CONFIG_URL, CONFIG_FILE)
        print("Config downloaded.")

    if not os.path.exists(MODEL_FILE):
        print("Downloading model weights (~2MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_FILE)
        print("Model downloaded.")

def load_model():
    download_model()
    net = cv2.dnn.readNetFromCaffe(CONFIG_FILE, MODEL_FILE)
    print("DNN Face Detection model loaded successfully.")
    return net

def detect_faces_in_image(net, image_path, confidence_threshold=0.6):
    """
    Detect faces in an image using the DNN model.
    confidence_threshold: only show detections above this confidence (0.0 - 1.0)
    """
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not load image '{image_path}'")
        return

    h, w = img.shape[:2]

    blob = cv2.dnn.blobFromImage(cv2.resize(img, (300, 300)), 1.0,
                                  (300, 300), (104.0, 177.0, 123.0))
    net.setInput(blob)
    detections = net.forward()

    face_count = 0
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]

        if confidence > confidence_threshold:
            face_count += 1
            box = detections[0, 0, i, 3:7] * [w, h, w, h]
            (x1, y1, x2, y2) = box.astype("int")

            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

            label = f"Face: {confidence * 100:.1f}%"
            cv2.putText(img, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    print(f"Faces detected: {face_count}")
    cv2.imshow("Face Detection (DNN)", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def detect_faces_realtime(net, confidence_threshold=0.6):
    """
    Real-time face detection from webcam using DNN model.
    Press 'q' to quit. Press '+'/'-' to adjust confidence threshold.
    """
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Real-time DNN Face Detection started.")
    print("Press 'q' to quit | '+' to increase threshold | '-' to decrease threshold")

    threshold = confidence_threshold

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]

        blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0,
                                      (300, 300), (104.0, 177.0, 123.0))
        net.setInput(blob)
        detections = net.forward()

        face_count = 0
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]

            if confidence > threshold:
                face_count += 1
                box = detections[0, 0, i, 3:7] * [w, h, w, h]
                (x1, y1, x2, y2) = box.astype("int")

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"Face: {confidence * 100:.1f}%"
                cv2.putText(frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.putText(frame, f"Faces: {face_count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
        cv2.putText(frame, f"Threshold: {threshold:.2f}  (+/-)", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 0), 2)

        cv2.imshow("Real-Time Face Detection (DNN)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('+') and threshold < 0.95:
            threshold = round(threshold + 0.05, 2)
            print(f"Threshold increased to {threshold}")
        elif key == ord('-') and threshold > 0.1:
            threshold = round(threshold - 0.05, 2)
            print(f"Threshold decreased to {threshold}")

    cap.release()
    cv2.destroyAllWindows()
    print("Face Detection stopped.")

if __name__ == "__main__":
    print("=== Face Detection using Deep Neural Network (DNN) ===")
    print("Model: ResNet-10 SSD | Much more accurate than Haar Cascade\n")

    net = load_model()

    print("\n1. Detect faces in an image")
    print("2. Real-time face detection (Webcam)")

    choice = input("\nEnter your choice (1 or 2): ").strip()

    if choice == '1':
        path = input("Enter image path (e.g., photo.jpg): ").strip()
        detect_faces_in_image(net, path)
    elif choice == '2':
        detect_faces_realtime(net)
    else:
        print("Invalid choice.")