"""
Real-Time Face Emotion Detector using OpenCV and TensorFlow.

Uses Haar Cascade for fast face detection and the trained CNN for emotion
classification on live webcam video streams. Optimized for low-latency
real-time performance.
"""

import os
import time
import cv2
import numpy as np
from tensorflow.keras.models import load_model

from src.data_preprocessing import EMOTION_LABELS, IMG_SIZE


# Color palette for emotion labels (BGR format for OpenCV)
EMOTION_COLORS = {
    'angry':    (0, 0, 255),      # Red
    'disgust':  (0, 140, 255),    # Dark Orange
    'fear':     (0, 165, 255),    # Orange
    'happy':    (0, 255, 0),      # Green
    'sad':      (255, 100, 0),    # Blue
    'surprise': (255, 255, 0),    # Cyan
    'neutral':  (200, 200, 200),  # Gray
}


class EmotionDetector:
    """Real-time face emotion detector using OpenCV and a trained CNN."""

    def __init__(self, model_path='models/emotion_model.h5'):
        """
        Initialize the detector.

        Args:
            model_path: Path to the trained emotion detection model.
        """
        # Load trained model
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found at '{model_path}'. "
                "Please train the model first with: python app.py train"
            )

        print("[INFO] Loading emotion detection model...")
        self.model = load_model(model_path)
        print("[INFO] Model loaded successfully.")

        # Load Haar Cascade face detector
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)

        if self.face_cascade.empty():
            raise RuntimeError(
                "Failed to load Haar Cascade face detector. "
                "Ensure OpenCV is properly installed."
            )
        print("[INFO] Face detector loaded.")

        # Performance tracking
        self.fps_counter = FPSCounter()

    def detect_from_webcam(self):
        """
        Launch real-time emotion detection from webcam feed.

        Press 'q' to quit.
        """
        print("\n" + "=" * 50)
        print("  REAL-TIME EMOTION DETECTION")
        print("  Press 'q' to quit")
        print("=" * 50 + "\n")

        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            print("[ERROR] Cannot access webcam. Please check your camera.")
            return

        # Set camera resolution for better performance
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        while True:
            ret, frame = cap.read()
            if not ret:
                print("[ERROR] Failed to read frame from webcam.")
                break

            self.fps_counter.tick()

            # Process frame
            processed_frame = self._process_frame(frame)

            # Draw FPS counter
            fps = self.fps_counter.get_fps()
            cv2.putText(
                processed_frame, f'FPS: {fps:.1f}',
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2
            )

            # Display
            cv2.imshow('Face Emotion Detection', processed_frame)

            # Quit on 'q' press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
        print("\n[INFO] Detection stopped.")

    def detect_from_image(self, image_path):
        """
        Detect emotions in a static image.

        Args:
            image_path: Path to the input image file.
        """
        if not os.path.exists(image_path):
            print(f"[ERROR] Image not found: {image_path}")
            return

        print(f"[INFO] Processing image: {image_path}")
        frame = cv2.imread(image_path)

        if frame is None:
            print(f"[ERROR] Could not read image: {image_path}")
            return

        # Process the frame
        processed_frame = self._process_frame(frame)

        # Display result
        cv2.imshow('Emotion Detection Result', processed_frame)
        print("[INFO] Press any key to close the window.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

        # Save result
        output_path = os.path.splitext(image_path)[0] + '_emotions.jpg'
        cv2.imwrite(output_path, processed_frame)
        print(f"[INFO] Result saved to: {output_path}")

    def _process_frame(self, frame):
        """
        Process a single frame: detect faces and predict emotions.

        Optimized pipeline:
        1. Convert to grayscale
        2. Detect faces with Haar Cascade
        3. For each face: extract ROI → resize → normalize → predict
        4. Draw bounding boxes and labels

        Args:
            frame: BGR image frame from OpenCV.

        Returns:
            Annotated frame with bounding boxes and emotion labels.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
            flags=cv2.CASCADE_SCALE_IMAGE
        )

        for (x, y, w, h) in faces:
            # Extract face region of interest
            roi_gray = gray[y:y + h, x:x + w]

            # Preprocess for model: resize to 48x48, normalize
            roi_resized = cv2.resize(roi_gray, (IMG_SIZE, IMG_SIZE))
            roi_normalized = roi_resized.astype('float32') / 255.0
            roi_input = np.expand_dims(roi_normalized, axis=(0, -1))  # (1, 48, 48, 1)

            # Predict emotion
            predictions = self.model.predict(roi_input, verbose=0)
            emotion_idx = np.argmax(predictions[0])
            emotion_label = EMOTION_LABELS[emotion_idx]
            confidence = predictions[0][emotion_idx] * 100

            # Get color for this emotion
            color = EMOTION_COLORS.get(emotion_label, (255, 255, 255))

            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

            # Draw label background
            label_text = f'{emotion_label}: {confidence:.1f}%'
            (label_w, label_h), baseline = cv2.getTextSize(
                label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
            )
            cv2.rectangle(
                frame,
                (x, y - label_h - baseline - 10),
                (x + label_w + 10, y),
                color, -1
            )

            # Draw label text
            cv2.putText(
                frame, label_text,
                (x + 5, y - baseline - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 0, 0), 2
            )

            # Draw confidence bar
            bar_x = x
            bar_y = y + h + 5
            bar_width = int(w * (confidence / 100))
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + w, bar_y + 8), (50, 50, 50), -1)
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + 8), color, -1)

        return frame


class FPSCounter:
    """Simple FPS counter using a rolling window."""

    def __init__(self, window_size=30):
        self.window_size = window_size
        self.timestamps = []

    def tick(self):
        """Record a frame timestamp."""
        self.timestamps.append(time.time())
        if len(self.timestamps) > self.window_size:
            self.timestamps.pop(0)

    def get_fps(self):
        """Calculate current FPS from rolling window."""
        if len(self.timestamps) < 2:
            return 0.0
        elapsed = self.timestamps[-1] - self.timestamps[0]
        if elapsed == 0:
            return 0.0
        return (len(self.timestamps) - 1) / elapsed


if __name__ == '__main__':
    detector = EmotionDetector()
    detector.detect_from_webcam()
