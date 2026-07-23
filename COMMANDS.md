# Face Emotion Recognition System — Command Reference

Quick reference guide for running all commands in the project.

---

## 1. Setup & Environment

Navigate to the project folder and activate the Python virtual environment:

```bash
cd "/Users/apple/Face Emotion Detection"
source .venv/bin/activate
```

---

## 2. Real-Time Emotion Detection (Webcam)

Launch the live webcam face emotion recognition feed:

```bash
python app.py detect
```

> **Controls**: Press **`q`** on your keyboard while focusing on the video window to stop detection.

---

## 3. Detect Emotions from an Image File

Classify facial emotions in any static image (`.jpg`, `.png`, etc.):

```bash
python app.py detect --image path/to/your/image.jpg
```

---

## 4. Evaluate Model Performance

Evaluate test set accuracy, print classification report, and generate visual plots:

```bash
python app.py evaluate
```

**Generates:**
- `training_logs/confusion_matrix.png`
- `training_logs/sample_predictions.png`

---

## 5. Model Training Commands

### Ultra-Fast Training Mode (Recommended — Fast & Lightweight CNN)
```bash
python app.py train --fast --epochs 30
```

### Full Deep CNN Architecture Training (~7.2M parameters)
```bash
python app.py train --batch-size 128 --epochs 30
```

### Resume Training from Last Checkpoint
```bash
python app.py train --resume --epochs 20
```

---

## 6. Summary of Project Options

| Command / Option | Description |
|------------------|-------------|
| `python app.py detect` | Start live webcam emotion detection |
| `python app.py detect --image <path>` | Predict emotions on a single image file |
| `python app.py evaluate` | Evaluate model & save confusion matrix plots |
| `python app.py train --fast` | Train lightweight Fast CNN model |
| `python app.py train --resume` | Continue training from existing `models/emotion_model.h5` |
| `python app.py train --epochs N` | Specify maximum number of epochs (default: 50) |
| `python app.py train --batch-size N` | Set batch size (default: 128) |
| `python app.py train --lr N` | Set initial learning rate (default: 0.0005) |
