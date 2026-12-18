#!/usr/bin/env python3
"""
TFLite Model Test Script
========================
Runs inference on images using a trained TFLite model.

Usage:
    python test_only.py --model path/to/model.tflite --images path/to/images/

Output format (one line per image):
    File: [filename]| Result: [detected class]| [classname]: [confidence]
"""

import argparse
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Constants (must match training)
IMG_SIZE = 128

# Supported image extensions
IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.gif', '.webp'}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Test TFLite model on images",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python test_only.py --model output/models/velutina_classifier_int8.tflite --images ./test_images/
    python test_only.py -m model.tflite -i ./images/
        """
    )
    parser.add_argument(
        "--model", "-m",
        required=True,
        help="Path to TFLite model file"
    )
    parser.add_argument(
        "--images", "-i",
        required=True,
        help="Base directory containing images to test"
    )
    return parser.parse_args()


def collect_images(base_path: str) -> list:
    """
    Recursively collect all image files from a directory and its subdirectories.
    
    Args:
        base_path: Base directory path to scan
        
    Returns:
        List of Path objects for all found images
    """
    base = Path(base_path)
    images = []
    
    for ext in IMAGE_EXTENSIONS:
        images.extend(base.rglob(f"*{ext}"))
        images.extend(base.rglob(f"*{ext.upper()}"))
    
    images = sorted(set(images))
    return images


def preprocess_image(image_path: str, target_size: tuple = (IMG_SIZE, IMG_SIZE)) -> np.ndarray:
    """Load and preprocess image for inference using MobileNetV2 preprocessing."""
    img = Image.open(image_path).convert('RGB')
    img = img.resize(target_size)
    img_array = np.array(img, dtype=np.float32)
    # MobileNetV2 preprocessing: scale to [-1, 1]
    img_array = preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


def normalize_output_to_dual_probs(output: np.ndarray) -> np.ndarray:
    """
    Normalize model output to dual probabilities [velutina, other_insect].
    
    Handles single sigmoid output: value represents P(velutina), convert to [p, 1-p]
    """
    probs = output.flatten()
    
    if probs.shape[0] == 1:
        velutina_prob = float(probs[0])
        return np.array([velutina_prob, 1.0 - velutina_prob], dtype=np.float32)
    elif probs.shape[0] == 2:
        return probs.astype(np.float32)
    else:
        raise ValueError(f"Unexpected output shape: {output.shape}. Expected 1 or 2 output values.")


def predict_with_threshold(probabilities: np.ndarray, threshold: float = 0.5) -> Tuple[int, str, np.ndarray]:
    """
    Apply threshold logic to predictions.

    Returns:
        Tuple of (class_index, class_name, normalized_probabilities)
        Where normalized_probabilities is always [P(velutina), P(other_insect)]
    """
    probs = normalize_output_to_dual_probs(probabilities)

    class_labels = {
        0: "velutina",
        1: "other_insect"
    }

    if probs[0] > threshold:
        predicted_class = 0
    else:
        predicted_class = 1

    return predicted_class, class_labels[predicted_class], probs


def run_inference_tflite(interpreter, image_path: str, input_details: dict, output_details: dict) -> Tuple[int, str, np.ndarray]:
    """Run inference using a TFLite model."""
    input_data = preprocess_image(image_path)
    
    input_dtype = input_details['dtype']
    input_quant = input_details.get('quantization_parameters', {})
    input_scale = input_quant.get('scales', [])
    input_zero_point = input_quant.get('zero_points', [])
    
    # Quantize input if needed
    if input_dtype == np.uint8:
        if len(input_scale) > 0 and input_scale[0] != 0:
            input_data = (input_data / input_scale[0]) + input_zero_point[0]
        else:
            input_data = ((input_data + 1.0) / 2.0) * 255.0
        input_data = np.clip(input_data, 0, 255).astype(np.uint8)
    elif input_dtype == np.int8:
        if len(input_scale) > 0 and input_scale[0] != 0:
            input_data = (input_data / input_scale[0]) + input_zero_point[0]
        else:
            input_data = input_data * 127.0
        input_data = np.clip(input_data, -128, 127).astype(np.int8)
    else:
        input_data = input_data.astype(np.float32)
    
    interpreter.set_tensor(input_details['index'], input_data)
    interpreter.invoke()
    
    output_data = interpreter.get_tensor(output_details['index'])
    
    # Dequantize output if needed
    output_dtype = output_details['dtype']
    if output_dtype in [np.uint8, np.int8]:
        output_quant = output_details.get('quantization_parameters', {})
        output_scale = output_quant.get('scales', [])
        output_zero_point = output_quant.get('zero_points', [])
        if len(output_scale) > 0 and output_scale[0] != 0:
            output_data = (output_data.astype(np.float32) - output_zero_point[0]) * output_scale[0]
        else:
            output_data = output_data.astype(np.float32) / 255.0
    
    return predict_with_threshold(output_data)


def main():
    args = parse_args()
    
    # Validate model path
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"Error: Model file not found: {model_path}", file=sys.stderr)
        sys.exit(1)
    
    # Validate images directory
    images_dir = Path(args.images)
    if not images_dir.is_dir():
        print(f"Error: Images directory not found: {images_dir}", file=sys.stderr)
        sys.exit(1)
    
    # Collect images
    image_paths = collect_images(args.images)
    if not image_paths:
        print(f"Error: No images found in {images_dir}", file=sys.stderr)
        sys.exit(1)
    
    # Load TFLite model
    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]
    
    # Process each image
    for image_path in image_paths:
        try:
            pred_class_idx, pred_class_name, probs = run_inference_tflite(
                interpreter, str(image_path), input_details, output_details
            )
            
            # Get confidence for predicted class
            confidence = probs[pred_class_idx]
            
            # Output format: File: [filename]| Result: [detected class]| [classname]: [confidence]
            print(f"File: {image_path.name}| Result: {pred_class_name}| {pred_class_name}: {confidence:.4f}")
            
        except Exception as e:
            print(f"File: {image_path.name}| Result: ERROR| error: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
