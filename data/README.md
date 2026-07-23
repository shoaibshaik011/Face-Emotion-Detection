# FER-2013 Dataset

## Download Instructions

This project uses the **FER-2013** (Facial Expression Recognition 2013) dataset.

### Option 1: Image Folder Format (Recommended)

Download from Kaggle: [FER-2013 Image Dataset](https://www.kaggle.com/datasets/msambare/fer2013)

After downloading and extracting, your `data/` directory should look like:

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
    ├── angry/
    ├── disgust/
    ├── fear/
    ├── happy/
    ├── neutral/
    ├── sad/
    └── surprise/
```

Each subfolder contains 48×48 grayscale `.jpg` images of faces.

### Option 2: CSV Format

Download `fer2013.csv` from [Kaggle](https://www.kaggle.com/datasets/deadskull7/fer2013)

Place the CSV file in this directory:

```
data/
└── fer2013.csv
```

### Dataset Summary

| Emotion   | Label | Training Samples | Test Samples |
|-----------|-------|-----------------|--------------|
| Angry     | 0     | ~3,995          | ~958         |
| Disgust   | 1     | ~436            | ~111         |
| Fear      | 2     | ~4,097          | ~1,024       |
| Happy     | 3     | ~7,215          | ~1,774       |
| Sad       | 4     | ~4,830          | ~1,247       |
| Surprise  | 5     | ~3,171          | ~831         |
| Neutral   | 6     | ~4,965          | ~1,233       |

> **Note**: The dataset has class imbalance (disgust has very few samples). The training pipeline accounts for this with class weights.
