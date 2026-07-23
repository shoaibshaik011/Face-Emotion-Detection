"""
Face Emotion Detection — Main Application Entry Point.

Usage:
    python app.py train       Train the emotion detection model
    python app.py evaluate    Evaluate model on test set
    python app.py detect      Launch real-time webcam detection
    python app.py detect --image path/to/image.jpg  Detect from image

Run 'python app.py <command> --help' for command-specific options.
"""

import argparse
import sys


def main():
    parser = argparse.ArgumentParser(
        description='Face Emotion Detection System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python app.py train                          Train with default settings
  python app.py train --epochs 100 --lr 0.001  Train with custom settings
  python app.py evaluate                       Evaluate on test set
  python app.py detect                         Launch webcam detection
  python app.py detect --image face.jpg        Detect from image file
        """
    )

    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # ── Train Command ──
    train_parser = subparsers.add_parser('train', help='Train the emotion detection model')
    train_parser.add_argument(
        '--data-dir', type=str, default='data',
        help='Path to dataset directory (default: data/)'
    )
    train_parser.add_argument(
        '--model-path', type=str, default='models/emotion_model.h5',
        help='Path to save the trained model (default: models/emotion_model.h5)'
    )
    train_parser.add_argument(
        '--epochs', type=int, default=50,
        help='Number of training epochs (default: 50)'
    )
    train_parser.add_argument(
        '--batch-size', type=int, default=128,
        help='Training batch size (default: 128)'
    )
    train_parser.add_argument(
        '--lr', type=float, default=0.0005,
        help='Initial learning rate (default: 0.0005)'
    )
    train_parser.add_argument(
        '--resume', action='store_true',
        help='Resume training from existing saved model weights'
    )
    train_parser.add_argument(
        '--fast', action='store_true',
        help='Use lightweight Fast CNN (~350k params) for super fast training'
    )

    # ── Evaluate Command ──
    eval_parser = subparsers.add_parser('evaluate', help='Evaluate model on test set')
    eval_parser.add_argument(
        '--model-path', type=str, default='models/emotion_model.h5',
        help='Path to the trained model (default: models/emotion_model.h5)'
    )
    eval_parser.add_argument(
        '--data-dir', type=str, default='data',
        help='Path to dataset directory (default: data/)'
    )
    eval_parser.add_argument(
        '--batch-size', type=int, default=64,
        help='Evaluation batch size (default: 64)'
    )

    # ── Detect Command ──
    detect_parser = subparsers.add_parser('detect', help='Real-time emotion detection')
    detect_parser.add_argument(
        '--model-path', type=str, default='models/emotion_model.h5',
        help='Path to the trained model (default: models/emotion_model.h5)'
    )
    detect_parser.add_argument(
        '--image', type=str, default=None,
        help='Path to an image file (omit for webcam mode)'
    )

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    # ── Execute Command ──
    if args.command == 'train':
        from src.train import train
        train(
            data_dir=args.data_dir,
            model_save_path=args.model_path,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            resume=args.resume,
            fast=args.fast
        )

    elif args.command == 'evaluate':
        from src.evaluate import evaluate
        evaluate(
            model_path=args.model_path,
            data_dir=args.data_dir,
            batch_size=args.batch_size
        )

    elif args.command == 'detect':
        from src.real_time_detector import EmotionDetector
        detector = EmotionDetector(model_path=args.model_path)

        if args.image:
            detector.detect_from_image(args.image)
        else:
            detector.detect_from_webcam()


if __name__ == '__main__':
    main()
