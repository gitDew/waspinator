#!/usr/bin/env python3
"""
Convert YOLO PyTorch model (.pt) to TensorFlow Lite format (.tflite)
for use with the C++ inference code.
"""

import argparse
from pathlib import Path

from ultralytics import YOLO


def convert_model(model_path: str, imgsz: int = 640) -> Path:
    """
    Convert a YOLO PyTorch model to TensorFlow Lite format with int8 quantization.

    Args:
        model_path: Path to the .pt model file
        imgsz: Input image size

    Returns:
        Path to the exported .tflite model
    """
    model = YOLO(model_path)

    print(f"Exporting {model_path} to TFLite format (int8 quantization)...")
    exported_path = model.export(format="tflite", imgsz=imgsz, int8=True)

    print(f"Model exported to: {exported_path}")
    return Path(exported_path)


def main():
    parser = argparse.ArgumentParser(
        description="Convert YOLO .pt model to .tflite for C++ inference"
    )
    parser.add_argument(
        "-m",
        "--model",
        default="models/yolo26s-waspinator-chamber.pt",
        help="Path to the .pt model file (default: models/yolo26s-waspinator-chamber.pt)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Input image size (default: 640)",
    )

    args = parser.parse_args()

    convert_model(model_path=args.model, imgsz=args.imgsz)


if __name__ == "__main__":
    main()
