# Face Emotion Recognition System

> Real-time facial emotion detection using Custom CNN architectures, TensorFlow & OpenCV.

![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15+-orange?logo=tensorflow)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-green?logo=opencv)

## Overview

An end-to-end deep learning project that **classifies facial expressions into 7 emotion categories** using live webcam video streams. The system uses a custom CNN architecture trained on the FER-2013 dataset and achieves real-time performance through an optimized frame processing pipeline.

### Emotions Detected

| Emotion | Label | Description |
|---------|-------|-------------|
| 😠 Angry | 0 | Anger expression |
| 🤢 Disgust | 1 | Disgust expression |
| 😨 Fear | 2 | Fear expression |
| 😊 Happy | 3 | Happy/smiling expression |
| 😢 Sad | 4 | Sad expression |
| 😲 Surprise | 5 | Surprise expression |
| 😐 Neutral | 6 | Neutral/no expression |

## Project Structure

```
Face Emotion Detection/
├── data/                          # Dataset directory (FER-2013)
│   └── README.md                  # Download instructions
├── models/                        # Saved trained models
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py      # Data loading, augmentation, generators
│   ├── model.py                   # Custom CNN architecture
│   ├── train.py                   # Training pipeline with callbacks
│   ├── evaluate.py                # Evaluation metrics & visualizations
│   └── real_time_detector.py      # Live webcam emotion detection
├── training_logs/                 # Training curves, logs, evaluation plots
├── app.py                         # Main CLI entry point
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## Setup

### 1. Clone & Create Virtual Environment

```bash
cd "Face Emotion Detection"
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Download Dataset

Download the FER-2013 dataset from [Kaggle](https://www.kaggle.com/datasets/msambare/fer2013) and extract it into the `data/` directory. See [`data/README.md`](data/README.md) for detailed instructions.

Your `data/` folder should look like:
```
data/
├── train/
│   ├── angry/
│   ├── disgust/
│   ├── fear/
│   ├── happy/
│   ├── neutral/
│   ├── sad/
│   └── surprise/
└── test/
    └── ...
```

## Usage

### Train the Model

```bash
python app.py train
```

With custom parameters:

```bash
python app.py train --epochs 100 --batch-size 32 --lr 0.001
```

### Evaluate the Model

```bash
python app.py evaluate
```

Generates:
- Confusion matrix heatmap
- Classification report (precision, recall, F1-score)
- Per-class accuracy analysis
- Sample predictions grid

### Real-Time Webcam Detection

```bash
python app.py detect
```

Press `q` to quit the webcam feed.

### Detect from Image

```bash
python app.py detect --image path/to/face.jpg
```

## Model Architecture

Custom CNN with **4 convolutional blocks** and **2 fully connected layers**:

```
Input (48×48×1)
  → [Conv2D(64) → BN → ReLU] ×2 → MaxPool → Dropout(0.25)
  → [Conv2D(128) → BN → ReLU] ×2 → MaxPool → Dropout(0.25)
  → [Conv2D(256) → BN → ReLU] ×2 → MaxPool → Dropout(0.25)
  → [Conv2D(512) → BN → ReLU] ×2 → MaxPool → Dropout(0.25)
  → Flatten
  → Dense(512) → BN → ReLU → Dropout(0.5)
  → Dense(256) → BN → ReLU → Dropout(0.5)
  → Dense(7, softmax)
```

**Key Design Choices:**
- **BatchNormalization** after every conv/dense layer for stable training
- **Dropout** (0.25 conv, 0.5 dense) to prevent overfitting
- **Class weights** to handle FER-2013's imbalanced classes (e.g., disgust)
- **Adam optimizer** with learning rate scheduling

### Training Callbacks
- `ModelCheckpoint` — saves best model by validation accuracy
- `EarlyStopping` — stops training after 10 epochs without val_loss improvement
- `ReduceLROnPlateau` — reduces LR by 5× when val_loss plateaus for 5 epochs
- `CSVLogger` — logs per-epoch metrics for analysis

## Real-Time Detection Pipeline

Optimized for low-latency performance:

1. **Capture** frame from webcam (640×480)
2. **Convert** to grayscale
3. **Detect** faces using Haar Cascade classifier
4. **Extract** face ROI → Resize to 48×48 → Normalize to [0, 1]
5. **Predict** emotion with CNN model
6. **Annotate** frame with bounding box, emotion label, confidence bar
7. **Display** with FPS counter

## Technologies

- **Python 3.9+** — Core programming language
- **TensorFlow/Keras** — Deep learning framework for CNN model
- **OpenCV** — Computer vision: webcam capture, face detection, image processing
- **NumPy** — Numerical operations and array manipulation
- **scikit-learn** — Evaluation metrics, class weight computation
- **Matplotlib/Seaborn** — Training curves and evaluation visualizations

## License

This project is for educational and portfolio purposes.
