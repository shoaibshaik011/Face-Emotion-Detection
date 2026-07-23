"""
Data Preprocessing Module for Face Emotion Detection.

Supports two dataset formats:
1. Image folder format: data/train/<emotion>/ and data/test/<emotion>/
2. CSV format: data/fer2013.csv

Provides data loading, augmentation, and generator creation for training.
"""

import os
import numpy as np
import pandas as pd
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical


# Emotion label mapping
EMOTION_LABELS = {
    0: 'angry',
    1: 'disgust',
    2: 'fear',
    3: 'happy',
    4: 'sad',
    5: 'surprise',
    6: 'neutral'
}

NUM_CLASSES = 7
IMG_SIZE = 48


def get_data_generators(data_dir='data', batch_size=64):
    """
    Create train and validation data generators.

    Automatically detects whether data is in image folder or CSV format.

    Args:
        data_dir: Path to the data directory.
        batch_size: Batch size for generators.

    Returns:
        train_generator, validation_generator, class_weights dict
    """
    csv_path = os.path.join(data_dir, 'fer2013.csv')
    train_dir = os.path.join(data_dir, 'train')

    if os.path.isdir(train_dir):
        print("[INFO] Detected image folder format.")
        return _load_from_image_folders(data_dir, batch_size)
    elif os.path.isfile(csv_path):
        print("[INFO] Detected CSV format (fer2013.csv).")
        return _load_from_csv(csv_path, batch_size)
    else:
        raise FileNotFoundError(
            f"No dataset found in '{data_dir}'. "
            "Please download the FER-2013 dataset. "
            "See data/README.md for instructions."
        )


def _load_from_image_folders(data_dir, batch_size):
    """Load data from train/ and test/ image folder structure preloaded into RAM for ultra-fast training."""
    import cv2
    train_dir = os.path.join(data_dir, 'train')
    test_dir = os.path.join(data_dir, 'test')

    def load_images_from_dir(directory):
        X, y = [], []
        subdirs = sorted([d for d in os.listdir(directory) if os.path.isdir(os.path.join(directory, d))])
        class_indices = {d: i for i, d in enumerate(subdirs)}
        print(f"  - Loading images from '{directory}' into RAM...")
        for label_name, label_idx in class_indices.items():
            folder_path = os.path.join(directory, label_name)
            for fname in os.listdir(folder_path):
                if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    img_path = os.path.join(folder_path, fname)
                    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        if img.shape != (IMG_SIZE, IMG_SIZE):
                            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                        X.append(img)
                        y.append(label_idx)
        X = np.array(X, dtype='float32').reshape(-1, IMG_SIZE, IMG_SIZE, 1) / 255.0
        y = np.array(y, dtype='int32')
        return X, y, class_indices

    X_train_full, y_train_full, class_indices = load_images_from_dir(train_dir)
    X_test, y_test, _ = load_images_from_dir(test_dir)

    # Train/Validation split (90% train, 10% val)
    from sklearn.model_selection import train_test_split
    X_train, X_val, y_train_raw, y_val_raw = train_test_split(
        X_train_full, y_train_full, test_size=0.1, random_state=42, stratify=y_train_full
    )

    y_train = to_categorical(y_train_raw, NUM_CLASSES)
    y_val = to_categorical(y_val_raw, NUM_CLASSES)
    y_test_cat = to_categorical(y_test, NUM_CLASSES)

    # In-memory data augmentation generator
    train_datagen = ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.15,
        zoom_range=0.15,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    train_datagen.fit(X_train)

    train_generator = train_datagen.flow(X_train, y_train, batch_size=batch_size)
    validation_generator = (X_val, y_val)
    test_generator = (X_test, y_test_cat)

    # Compute class weights
    class_weights = _compute_class_weights_from_labels(y_train_raw)

    print(f"[INFO] Training samples (RAM): {len(X_train):,}")
    print(f"[INFO] Validation samples (RAM): {len(X_val):,}")
    print(f"[INFO] Test samples (RAM): {len(X_test):,}")
    print(f"[INFO] Class mapping: {class_indices}")

    return train_generator, validation_generator, test_generator, class_weights


def _load_from_csv(csv_path, batch_size):
    """Load data from fer2013.csv format."""
    print(f"[INFO] Loading CSV from {csv_path}...")
    df = pd.read_csv(csv_path)

    # Parse pixel strings into numpy arrays
    pixels = df['pixels'].apply(
        lambda x: np.fromstring(x, sep=' ').reshape(IMG_SIZE, IMG_SIZE, 1)
    )
    X = np.stack(pixels.values)
    y = df['emotion'].values

    # Normalize pixel values to [0, 1]
    X = X.astype('float32') / 255.0

    # Split based on 'Usage' column
    if 'Usage' in df.columns:
        train_mask = df['Usage'] == 'Training'
        val_mask = df['Usage'] == 'PublicTest'
        test_mask = df['Usage'] == 'PrivateTest'

        X_train, y_train = X[train_mask], y[train_mask]
        X_val, y_val = X[val_mask], y[val_mask]
        X_test, y_test = X[test_mask], y[test_mask]
    else:
        # Fallback: manual split
        from sklearn.model_selection import train_test_split
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
        )

    # One-hot encode labels
    y_train = to_categorical(y_train, NUM_CLASSES)
    y_val = to_categorical(y_val, NUM_CLASSES)
    y_test = to_categorical(y_test, NUM_CLASSES)

    # Data augmentation for training
    train_datagen = ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.15,
        zoom_range=0.15,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    train_datagen.fit(X_train)

    train_generator = train_datagen.flow(X_train, y_train, batch_size=batch_size)
    validation_generator = (X_val, y_val)
    test_data = (X_test, y_test)

    # Compute class weights
    class_weights = _compute_class_weights_from_labels(np.argmax(y_train, axis=1))

    print(f"[INFO] Training samples: {len(X_train)}")
    print(f"[INFO] Validation samples: {len(X_val)}")
    print(f"[INFO] Test samples: {len(X_test)}")

    return train_generator, validation_generator, test_data, class_weights


def _compute_class_weights(generator):
    """Compute class weights from a DirectoryIterator to handle imbalanced data."""
    from sklearn.utils.class_weight import compute_class_weight

    classes = np.unique(generator.classes)
    weights = compute_class_weight(
        class_weight='balanced',
        classes=classes,
        y=generator.classes
    )
    class_weights = dict(zip(classes, weights))

    print(f"[INFO] Class weights: {class_weights}")
    return class_weights


def _compute_class_weights_from_labels(y):
    """Compute class weights from label array."""
    from sklearn.utils.class_weight import compute_class_weight

    classes = np.unique(y)
    weights = compute_class_weight(
        class_weight='balanced',
        classes=classes,
        y=y
    )
    class_weights = dict(zip(classes, weights))

    print(f"[INFO] Class weights: {class_weights}")
    return class_weights


def get_emotion_label(index):
    """Get emotion label string from class index."""
    return EMOTION_LABELS.get(index, 'unknown')
