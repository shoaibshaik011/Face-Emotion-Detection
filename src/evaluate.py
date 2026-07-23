"""
Evaluation Module for Face Emotion Detection.

Generates:
- Confusion matrix heatmap
- Classification report (precision, recall, F1-score per emotion)
- Per-class accuracy analysis
- Sample predictions visualization
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)
from tensorflow.keras.models import load_model

from src.data_preprocessing import (
    get_data_generators,
    EMOTION_LABELS,
    NUM_CLASSES
)


def evaluate(
    model_path='models/emotion_model.h5',
    data_dir='data',
    batch_size=64,
    save_dir='training_logs'
):
    """
    Evaluate the trained model on the test dataset.

    Args:
        model_path: Path to the trained model file.
        data_dir: Path to dataset directory.
        batch_size: Batch size for evaluation.
        save_dir: Directory to save evaluation plots.

    Returns:
        Dictionary with evaluation metrics.
    """
    print("=" * 60)
    print("  FACE EMOTION DETECTION — EVALUATION")
    print("=" * 60)

    # ── Load Model ──
    print(f"\n[STEP 1] Loading model from '{model_path}'...")
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at '{model_path}'. "
            "Please train the model first with: python app.py train"
        )
    model = load_model(model_path)
    print("  - Model loaded successfully.")

    # ── Load Test Data ──
    print("\n[STEP 2] Loading test data...")
    result = get_data_generators(data_dir, batch_size)
    _, _, test_data, _ = result

    # Get predictions and true labels
    if isinstance(test_data, tuple):
        # CSV format: test_data is (X_test, y_test)
        X_test, y_test = test_data
        y_pred_probs = model.predict(X_test, verbose=1)
        y_pred = np.argmax(y_pred_probs, axis=1)
        y_true = np.argmax(y_test, axis=1)
    else:
        # Image folder format: test_data is a generator
        test_data.reset()
        y_pred_probs = model.predict(test_data, verbose=1)
        y_pred = np.argmax(y_pred_probs, axis=1)
        y_true = test_data.classes

    # ── Metrics ──
    print("\n[STEP 3] Computing metrics...")

    emotion_names = [EMOTION_LABELS[i] for i in range(NUM_CLASSES)]

    # Overall accuracy
    overall_acc = accuracy_score(y_true, y_pred)
    print(f"\n  Overall Test Accuracy: {overall_acc:.4f} ({overall_acc*100:.2f}%)")

    # Classification report
    report = classification_report(
        y_true, y_pred,
        target_names=emotion_names,
        digits=4
    )
    print(f"\n{'='*60}")
    print("  CLASSIFICATION REPORT")
    print(f"{'='*60}")
    print(report)

    # Per-class accuracy
    print(f"\n{'='*60}")
    print("  PER-CLASS ACCURACY")
    print(f"{'='*60}")
    cm = confusion_matrix(y_true, y_pred)
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    for i, (name, acc) in enumerate(zip(emotion_names, per_class_acc)):
        bar = '█' * int(acc * 30) + '░' * (30 - int(acc * 30))
        print(f"  {name:>10s}: {bar} {acc:.4f}")

    # ── Plots ──
    print(f"\n[STEP 4] Generating evaluation plots...")
    os.makedirs(save_dir, exist_ok=True)

    # Confusion Matrix
    plot_confusion_matrix(cm, emotion_names, save_dir)

    # Sample Predictions (only if we have access to images)
    if isinstance(test_data, tuple):
        X_test, _ = test_data
        plot_sample_predictions(X_test, y_true, y_pred, y_pred_probs, emotion_names, save_dir)

    results = {
        'overall_accuracy': overall_acc,
        'confusion_matrix': cm,
        'per_class_accuracy': dict(zip(emotion_names, per_class_acc)),
        'classification_report': report
    }

    print(f"\n{'='*60}")
    print(f"  Evaluation complete! Plots saved to '{save_dir}/'")
    print(f"{'='*60}")

    return results


def plot_confusion_matrix(cm, class_names, save_dir):
    """
    Plot and save a confusion matrix heatmap.

    Args:
        cm: Confusion matrix array.
        class_names: List of class names.
        save_dir: Directory to save the plot.
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    # Normalize confusion matrix
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt='.2f',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        square=True,
        linewidths=0.5,
        linecolor='white',
        ax=ax,
        vmin=0,
        vmax=1,
        cbar_kws={'label': 'Proportion'}
    )

    ax.set_title('Confusion Matrix (Normalized)', fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('Predicted Emotion', fontsize=13, labelpad=10)
    ax.set_ylabel('True Emotion', fontsize=13, labelpad=10)
    ax.tick_params(axis='both', labelsize=11)

    plt.tight_layout()
    save_path = os.path.join(save_dir, 'confusion_matrix.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  - Confusion matrix saved to: {save_path}")


def plot_sample_predictions(X_test, y_true, y_pred, y_pred_probs, class_names, save_dir):
    """
    Plot a grid of sample predictions showing faces with predicted vs actual labels.

    Args:
        X_test: Test images array.
        y_true: True labels.
        y_pred: Predicted labels.
        y_pred_probs: Prediction probabilities.
        class_names: List of class names.
        save_dir: Directory to save the plot.
    """
    fig, axes = plt.subplots(4, 6, figsize=(18, 12))
    fig.suptitle('Sample Predictions', fontsize=18, fontweight='bold', y=1.02)

    # Select random indices
    indices = np.random.choice(len(X_test), size=24, replace=False)

    for idx, ax in zip(indices, axes.flat):
        img = X_test[idx].squeeze()
        true_label = class_names[y_true[idx]]
        pred_label = class_names[y_pred[idx]]
        confidence = y_pred_probs[idx][y_pred[idx]] * 100

        ax.imshow(img, cmap='gray')
        ax.axis('off')

        correct = y_true[idx] == y_pred[idx]
        color = '#4CAF50' if correct else '#F44336'
        symbol = '✓' if correct else '✗'

        ax.set_title(
            f'{symbol} Pred: {pred_label} ({confidence:.1f}%)\nTrue: {true_label}',
            fontsize=9,
            color=color,
            fontweight='bold'
        )

    plt.tight_layout()
    save_path = os.path.join(save_dir, 'sample_predictions.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  - Sample predictions saved to: {save_path}")


if __name__ == '__main__':
    evaluate()
