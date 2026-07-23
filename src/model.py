"""
Custom CNN Model for Face Emotion Detection.

Architecture designed for 48x48 grayscale face images with 7 emotion classes.
Uses batch normalization and dropout for regularization.
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Dense, Dropout,
    Flatten, BatchNormalization, Input
)
from tensorflow.keras.optimizers import Adam


def build_emotion_cnn(input_shape=(48, 48, 1), num_classes=7, learning_rate=0.0001):
    """
    Build the custom CNN model for emotion recognition.

    Architecture:
        4 Convolutional blocks (Conv2D → BatchNorm → ReLU → MaxPool → Dropout)
        2 Fully connected layers with BatchNorm and Dropout
        Output softmax layer for 7 emotions

    Args:
        input_shape: Shape of input images (height, width, channels).
        num_classes: Number of emotion classes.
        learning_rate: Initial learning rate for Adam optimizer.

    Returns:
        Compiled Keras Sequential model.
    """
    model = Sequential(name='EmotionCNN')

    # Input layer
    model.add(Input(shape=input_shape))

    # ── Block 1: 64 filters ──
    model.add(Conv2D(64, (3, 3), padding='same', activation='relu'))
    model.add(BatchNormalization())
    model.add(Conv2D(64, (3, 3), padding='same', activation='relu'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))

    # ── Block 2: 128 filters ──
    model.add(Conv2D(128, (3, 3), padding='same', activation='relu'))
    model.add(BatchNormalization())
    model.add(Conv2D(128, (3, 3), padding='same', activation='relu'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))

    # ── Block 3: 256 filters ──
    model.add(Conv2D(256, (3, 3), padding='same', activation='relu'))
    model.add(BatchNormalization())
    model.add(Conv2D(256, (3, 3), padding='same', activation='relu'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))

    # ── Block 4: 512 filters ──
    model.add(Conv2D(512, (3, 3), padding='same', activation='relu'))
    model.add(BatchNormalization())
    model.add(Conv2D(512, (3, 3), padding='same', activation='relu'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))

    # ── Fully Connected Layers ──
    model.add(Flatten())

    model.add(Dense(512, activation='relu'))
    model.add(BatchNormalization())
    model.add(Dropout(0.5))

    model.add(Dense(256, activation='relu'))
    model.add(BatchNormalization())
    model.add(Dropout(0.5))

    # ── Output Layer ──
    model.add(Dense(num_classes, activation='softmax'))

    # Compile model
    optimizer = Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


def build_fast_emotion_cnn(input_shape=(48, 48, 1), num_classes=7, learning_rate=0.001):
    """
    Build a lightweight, fast CNN model (~350k parameters) optimized for high-speed training.

    Architecture:
        3 Convolutional blocks (32 → 64 → 128)
        1 Dense layer (128 units)
        Softmax output (7 classes)
    """
    model = Sequential(name='FastEmotionCNN')
    model.add(Input(shape=input_shape))

    # Block 1
    model.add(Conv2D(32, (3, 3), padding='same', activation='relu'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.2))

    # Block 2
    model.add(Conv2D(64, (3, 3), padding='same', activation='relu'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))

    # Block 3
    model.add(Conv2D(128, (3, 3), padding='same', activation='relu'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.3))

    # Dense
    model.add(Flatten())
    model.add(Dense(128, activation='relu'))
    model.add(BatchNormalization())
    model.add(Dropout(0.4))

    # Output
    model.add(Dense(num_classes, activation='softmax'))

    optimizer = Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


def print_model_summary(model):
    """Print model architecture summary with parameter counts."""
    model.summary()

    total_params = model.count_params()
    print(f"\n{'='*50}")
    print(f"Total parameters: {total_params:,}")
    print(f"{'='*50}")


if __name__ == '__main__':
    # Quick test: build and display model
    model = build_emotion_cnn()
    print_model_summary(model)
