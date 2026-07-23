"""
Training Pipeline for Face Emotion Detection.

Handles the complete training workflow:
- Load data with preprocessing and augmentation
- Build and compile the CNN model
- Train with callbacks (checkpointing, early stopping, LR scheduling)
- Plot training history curves
- Save trained model
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau,
    CSVLogger
)

from src.data_preprocessing import get_data_generators
from src.model import build_emotion_cnn, build_fast_emotion_cnn, print_model_summary


def train(
    data_dir='data',
    model_save_path='models/emotion_model.h5',
    epochs=50,
    batch_size=128,
    learning_rate=0.0005,
    resume=False,
    fast=False
):
    """
    Train the emotion detection CNN model.

    Args:
        data_dir: Path to dataset directory.
        model_save_path: Path to save the best model.
        epochs: Maximum number of training epochs.
        batch_size: Training batch size.
        learning_rate: Initial learning rate.
        resume: If True, load existing model weights if available.
        fast: If True, use fast lightweight architecture (~350k params).

    Returns:
        Trained model and training history.
    """
    print("=" * 60)
    print("  FACE EMOTION DETECTION — TRAINING PIPELINE")
    print("=" * 60)

    # ── Step 1: Load Data ──
    print("\n[STEP 1] Loading and preprocessing data into RAM...")
    result = get_data_generators(data_dir, batch_size)
    train_gen, val_data, test_data, class_weights = result

    # ── Step 2: Build or Load Model ──
    print("\n[STEP 2] Preparing CNN model...")
    if resume and os.path.exists(model_save_path):
        print(f"  - Loading existing model weights from '{model_save_path}' to resume...")
        from tensorflow.keras.models import load_model
        model = load_model(model_save_path)
    elif fast:
        print("  - Building FAST lightweight CNN architecture (~350k parameters)...")
        model = build_fast_emotion_cnn(
            input_shape=(48, 48, 1),
            num_classes=7,
            learning_rate=0.001 if learning_rate == 0.0001 else learning_rate
        )
    else:
        print("  - Building Deep CNN architecture (~7.2M parameters)...")
        model = build_emotion_cnn(
            input_shape=(48, 48, 1),
            num_classes=7,
            learning_rate=learning_rate
        )
    print_model_summary(model)

    # ── Step 3: Setup Callbacks ──
    print("\n[STEP 3] Configuring training callbacks...")

    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    log_dir = 'training_logs'
    os.makedirs(log_dir, exist_ok=True)

    callbacks = [
        # Save the best model based on validation accuracy
        ModelCheckpoint(
            filepath=model_save_path,
            monitor='val_accuracy',
            mode='max',
            save_best_only=True,
            verbose=1
        ),
        # Stop early if validation loss doesn't improve
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        # Reduce learning rate when val_loss plateaus
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        # Log training metrics to CSV
        CSVLogger(
            os.path.join(log_dir, 'training_log.csv'),
            append=False
        )
    ]

    print(f"  - ModelCheckpoint: saving best to '{model_save_path}'")
    print(f"  - EarlyStopping: patience=10 on val_loss")
    print(f"  - ReduceLROnPlateau: factor=0.2, patience=5")
    print(f"  - CSVLogger: '{log_dir}/training_log.csv'")

    # ── Step 4: Train ──
    print(f"\n[STEP 4] Training for up to {epochs} epochs...")
    print(f"  - Batch size: {batch_size}")
    print(f"  - Learning rate: {learning_rate}")
    print(f"  - Class weights applied: Yes")
    print("-" * 60)

    # Handle both generator and array validation data
    if isinstance(val_data, tuple):
        # CSV format: validation data is (X_val, y_val)
        history = model.fit(
            train_gen,
            epochs=epochs,
            validation_data=val_data,
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=1
        )
    else:
        # Image folder format: validation data is a generator
        history = model.fit(
            train_gen,
            epochs=epochs,
            validation_data=val_data,
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=1
        )

    # ── Step 5: Save & Plot ──
    print(f"\n[STEP 5] Training complete!")
    print(f"  - Best model saved to: {model_save_path}")

    # Plot training curves
    plot_training_history(history, save_dir=log_dir)

    return model, history


def plot_training_history(history, save_dir='training_logs'):
    """
    Plot and save training/validation accuracy and loss curves.

    Args:
        history: Keras training History object.
        save_dir: Directory to save plot images.
    """
    os.makedirs(save_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ── Accuracy Plot ──
    axes[0].plot(history.history['accuracy'], label='Training Accuracy',
                 color='#2196F3', linewidth=2)
    axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy',
                 color='#FF5722', linewidth=2)
    axes[0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Accuracy', fontsize=12)
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)

    # ── Loss Plot ──
    axes[1].plot(history.history['loss'], label='Training Loss',
                 color='#2196F3', linewidth=2)
    axes[1].plot(history.history['val_loss'], label='Validation Loss',
                 color='#FF5722', linewidth=2)
    axes[1].set_title('Model Loss', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Loss', fontsize=12)
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    save_path = os.path.join(save_dir, 'training_curves.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Training curves saved to: {save_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train Face Emotion Detection Model')
    parser.add_argument('--data-dir', type=str, default='data',
                        help='Path to dataset directory')
    parser.add_argument('--model-path', type=str, default='models/emotion_model.h5',
                        help='Path to save the trained model')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=64,
                        help='Training batch size')
    parser.add_argument('--lr', type=float, default=0.0001,
                        help='Initial learning rate')

    args = parser.parse_args()

    train(
        data_dir=args.data_dir,
        model_save_path=args.model_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr
    )
