#!/usr/bin/env python3
"""
Velutina vs Other Insects Classifier
=====================================
Trains a MobileNetV2-based binary classifier optimized for TFLite int8 conversion.
Target: ESP32 deployment (<3MB model size)

Setup (venv):
    python3 -m venv venv
    source venv/bin/activate  # On Windows: venv\\Scripts\\activate
    pip install -r requirements.txt

Usage:
    python train_velutina_classifier.py \\
        --velutina_train ./data/velutina_train \\
        --velutina_val ./data/velutina_val \\
        --other_train ./data/other_train \\
        --other_val ./data/other_val \\
        --velutina_test ./data/velutina_test \\
        --other_test ./data/other_test \\
        --epochs 20 \\
        --batch_size 32 \\
        --output ./output
"""

import argparse
import csv
import logging
import os
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


def setup_gpu():
    """
    Configure TensorFlow to use CUDA GPU with memory growth enabled.
    This prevents TensorFlow from allocating all GPU memory at once.
    """
    print("\n" + "=" * 60)
    print("GPU Configuration")
    print("=" * 60)
    
    # Check TensorFlow version
    print(f"TensorFlow version: {tf.__version__}")
    
    # List available physical devices
    gpus = tf.config.list_physical_devices('GPU')
    
    if not gpus:
        print("WARNING: No GPU detected. Training will run on CPU.")
        print("  Make sure CUDA and cuDNN are properly installed.")
        print("  For TensorFlow 2.19, you need:")
        print("    - CUDA 12.x")
        print("    - cuDNN 9.x")
        return False
    
    print(f"Found {len(gpus)} GPU(s):")
    for i, gpu in enumerate(gpus):
        print(f"  [{i}] {gpu.name}")
    
    # Enable memory growth on all GPUs
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("Memory growth enabled for all GPUs")
    except RuntimeError as e:
        print(f"WARNING: Could not enable memory growth: {e}")
    
    # Verify GPU is accessible
    try:
        with tf.device('/GPU:0'):
            # Simple test operation
            a = tf.constant([[1.0, 2.0], [3.0, 4.0]])
            b = tf.constant([[1.0, 1.0], [0.0, 1.0]])
            c = tf.matmul(a, b)
        print("GPU test operation successful")
    except RuntimeError as e:
        print(f"WARNING: GPU test failed: {e}")
        return False
    
    # Print GPU details using CUDA
    print("\nGPU Details:")
    for i, gpu in enumerate(gpus):
        try:
            gpu_details = tf.config.experimental.get_device_details(gpu)
            if gpu_details:
                print(f"  GPU {i}:")
                for key, value in gpu_details.items():
                    print(f"    {key}: {value}")
        except Exception:
            print(f"  GPU {i}: Details not available")
    
    print("=" * 60)
    return True

# Check for matplotlib (optional, for explainability)
try:
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend for server/headless
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("WARNING: matplotlib not installed. Explainability images will be skipped.")
    print("         Install with: pip install matplotlib")

# Constants
IMG_SIZE = 128
IMG_SHAPE = (IMG_SIZE, IMG_SIZE, 3)
AUTOTUNE = tf.data.AUTOTUNE

# Supported image extensions for test validation
IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.gif', '.webp'}

# Class definitions (binary: velutina vs other_insect)
CLASS_NAMES = ["velutina", "other_insect"]
CLASS_INDICES = {name: idx for idx, name in enumerate(CLASS_NAMES)}


def check_venv():
    """Check if running in a virtual environment and warn if not."""
    in_venv = (
        hasattr(sys, 'real_prefix') or 
        (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix)
    )
    if not in_venv:
        print("=" * 60)
        print("WARNING: Not running in a virtual environment!")
        print("It is recommended to use a venv:")
        print("  python3 -m venv venv")
        print("  source venv/bin/activate")
        print("  pip install -r requirements.txt")
        print("=" * 60)
        print()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train Velutina vs Other Insects Classifier",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Basic training with test validation
    python train_velutina_classifier.py \\
        --velutina_train ./data/velutina_train \\
        --velutina_val ./data/velutina_val \\
        --other_train ./data/other_train \\
        --other_val ./data/other_val \\
        --velutina_test ./data/velutina_test \\
        --other_test ./data/other_test \\
        --output ./output

    # Custom training parameters
    python train_velutina_classifier.py \\
        --velutina_train ./data/velutina_train \\
        --velutina_val ./data/velutina_val \\
        --other_train ./data/other_train \\
        --other_val ./data/other_val \\
        --velutina_test ./data/velutina_test \\
        --other_test ./data/other_test \\
        --epochs 30 \\
        --batch_size 64 \\
        --learning_rate 0.0005 \\
        --output ./my_model_output
        """
    )
    parser.add_argument(
        "--velutina_train", required=True, help="Path to velutina training images"
    )
    parser.add_argument(
        "--velutina_val", required=True, help="Path to velutina validation images"
    )
    parser.add_argument(
        "--other_train", required=True, help="Path to other insects training images"
    )
    parser.add_argument(
        "--other_val", required=True, help="Path to other insects validation images"
    )
    parser.add_argument(
        "--velutina_test", required=True, help="Path to velutina test images (never used in training)"
    )
    parser.add_argument(
        "--other_test", required=True, help="Path to other insects test images (never used in training)"
    )
    parser.add_argument(
        "--epochs", type=int, default=20, help="Number of training epochs (default: 20)"
    )
    parser.add_argument(
        "--batch_size", type=int, default=32, help="Batch size (default: 32)"
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output directory for all results (models, logs, explainability images)",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=0.001,
        help="Initial learning rate (default: 0.001)",
    )
    parser.add_argument(
        "--fine_tune_epochs",
        type=int,
        default=10,
        help="Additional epochs for fine-tuning (default: 10)",
    )
    parser.add_argument(
        "--fine_tune_lr",
        type=float,
        default=0.0001,
        help="Learning rate for fine-tuning (default: 0.0001)",
    )
    parser.add_argument(
        "--no_explainability",
        action="store_true",
        help="Disable Grad-CAM explainability image generation during final validation",
    )
    parser.add_argument(
        "--leave_epochs",
        type=int,
        default=5,
        help="Stop training if no improvement for this many epochs (default: 5)",
    )
    return parser.parse_args()


def setup_output_directories(output_path):
    """Create all necessary output subdirectories."""
    directories = {
        "root": output_path,
        "models": os.path.join(output_path, "models"),
        "logs": os.path.join(output_path, "logs"),
        "explainability": os.path.join(output_path, "explainability"),
        "checkpoints": os.path.join(output_path, "checkpoints"),
    }
    
    for name, path in directories.items():
        os.makedirs(path, exist_ok=True)
        print(f"  Created directory: {path}")
    
    return directories


def prepare_directory_structure(velutina_train, velutina_val, other_train, other_val):
    """
    Create a temporary directory structure compatible with ImageDataGenerator.
    Structure: temp_dir/train/velutina, temp_dir/train/other, temp_dir/val/velutina, temp_dir/val/other
    Uses symlinks to avoid copying data.
    """
    temp_dir = tempfile.mkdtemp(prefix="velutina_training_")
    
    train_dir = os.path.join(temp_dir, "train")
    val_dir = os.path.join(temp_dir, "val")
    
    os.makedirs(train_dir)
    os.makedirs(val_dir)
    
    # Create symlinks to original directories
    os.symlink(os.path.abspath(velutina_train), os.path.join(train_dir, "velutina"))
    os.symlink(os.path.abspath(other_train), os.path.join(train_dir, "other"))
    os.symlink(os.path.abspath(velutina_val), os.path.join(val_dir, "velutina"))
    os.symlink(os.path.abspath(other_val), os.path.join(val_dir, "other"))
    
    return temp_dir, train_dir, val_dir


def create_data_generators(train_dir, val_dir, batch_size):
    """
    Create training and validation data generators with augmentation.
    
    IMPORTANT: MobileNetV2 expects inputs preprocessed to [-1, 1] range,
    NOT [0, 1]. Using the wrong preprocessing will cause model to fail.
    """
    # Training data augmentation
    # Use MobileNetV2's preprocessing_function which scales to [-1, 1]
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,  # Scales to [-1, 1] for MobileNetV2
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.15,
        zoom_range=0.2,
        horizontal_flip=True,
        vertical_flip=True,  # Insects can appear at any angle
        brightness_range=[0.8, 1.2],
        fill_mode="nearest",
    )

    # Validation data - only preprocessing, no augmentation
    # Must use same preprocessing as training!
    val_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        class_mode="binary",
        classes=["other", "velutina"],  # other=0, velutina=1
        shuffle=True,
    )

    val_generator = val_datagen.flow_from_directory(
        val_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        class_mode="binary",
        classes=["other", "velutina"],
        shuffle=False,
    )

    return train_generator, val_generator


def build_model(input_shape=IMG_SHAPE):
    """
    Build a MobileNetV2-based model optimized for TFLite int8 quantization.
    Uses a smaller alpha (width multiplier) to reduce model size.
    Returns a functional model for Grad-CAM compatibility.
    """
    # Use alpha=0.35 for smaller model size (~1-2MB when quantized)
    base_model = MobileNetV2(
        input_shape=input_shape,
        alpha=0.35,  # Width multiplier - reduces model size significantly
        include_top=False,
        weights="imagenet",
        pooling=None,
    )

    # Freeze the base model initially
    base_model.trainable = False

    # Build using Functional API for Grad-CAM compatibility
    inputs = layers.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    
    model = models.Model(inputs, outputs)

    return model, base_model


def compile_model(model, learning_rate):
    """Compile the model with appropriate optimizer and loss."""
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )
    return model



def get_callbacks(output_dirs, phase="initial", patience=5):
    """Create training callbacks.
    
    Args:
        output_dirs: Dictionary of output directories
        phase: Training phase name for logging
        patience: Number of epochs with no improvement before stopping (--leave_epochs)
    """
    checkpoint_path = os.path.join(output_dirs["checkpoints"], f"best_model_{phase}.keras")
    
    callback_list = [
        callbacks.ModelCheckpoint(
            checkpoint_path,
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1,
        ),
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1,
        ),
        callbacks.TensorBoard(
            log_dir=os.path.join(output_dirs["logs"], phase),
            histogram_freq=1,
        ),
    ]
    
    return callback_list


def representative_dataset_gen(val_generator, num_samples=200):
    """
    Generator for representative dataset used in int8 quantization.
    This helps the quantizer determine the proper scaling factors.
    """
    def generator():
        val_generator.reset()
        count = 0
        for images, _ in val_generator:
            for image in images:
                if count >= num_samples:
                    return
                # Ensure float32 and add batch dimension
                yield [np.expand_dims(image.astype(np.float32), axis=0)]
                count += 1
                if count >= num_samples:
                    return
    return generator


def convert_to_tflite(model, output_dirs, val_generator):
    """
    Convert the trained model to TFLite formats:
    - Float32 (for reference)
    - Float16 (smaller, good accuracy)
    - Int8 (smallest, for ESP32)
    """
    models_dir = output_dirs["models"]
    
    print("\n" + "=" * 60)
    print("Converting to TFLite formats...")
    print("=" * 60)

    # Save the Keras model first
    keras_path = os.path.join(models_dir, "velutina_classifier.keras")
    model.save(keras_path)
    print(f"Saved Keras model: {keras_path}")

    # 1. Float32 TFLite (reference)
    print("\nConverting to Float32 TFLite...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_float32 = converter.convert()
    float32_path = os.path.join(models_dir, "velutina_classifier_float32.tflite")
    with open(float32_path, "wb") as f:
        f.write(tflite_float32)
    float32_size = os.path.getsize(float32_path) / (1024 * 1024)
    print(f"  Saved: {float32_path} ({float32_size:.2f} MB)")

    # 2. Float16 TFLite (good balance)
    print("\nConverting to Float16 TFLite...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    tflite_float16 = converter.convert()
    float16_path = os.path.join(models_dir, "velutina_classifier_float16.tflite")
    with open(float16_path, "wb") as f:
        f.write(tflite_float16)
    float16_size = os.path.getsize(float16_path) / (1024 * 1024)
    print(f"  Saved: {float16_path} ({float16_size:.2f} MB)")

    # 3. Int8 TFLite (for ESP32)
    print("\nConverting to Int8 TFLite (full integer quantization)...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    
    # Use representative dataset for accurate int8 quantization
    converter.representative_dataset = representative_dataset_gen(val_generator)
    
    # Force full int8 quantization (including input/output)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.uint8  # or tf.int8
    converter.inference_output_type = tf.uint8  # or tf.int8
    
    tflite_int8 = converter.convert()
    int8_path = os.path.join(models_dir, "velutina_classifier_int8.tflite")
    with open(int8_path, "wb") as f:
        f.write(tflite_int8)
    int8_size = os.path.getsize(int8_path) / (1024 * 1024)
    print(f"  Saved: {int8_path} ({int8_size:.2f} MB)")

    # 4. Int8 TFLite with float input/output (easier to use)
    print("\nConverting to Int8 TFLite (with float I/O for easier integration)...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset_gen(val_generator)
    # Keep float input/output but quantize internal operations
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS_INT8,
        tf.lite.OpsSet.TFLITE_BUILTINS,
    ]
    
    tflite_int8_float_io = converter.convert()
    int8_float_io_path = os.path.join(models_dir, "velutina_classifier_int8_float_io.tflite")
    with open(int8_float_io_path, "wb") as f:
        f.write(tflite_int8_float_io)
    int8_float_io_size = os.path.getsize(int8_float_io_path) / (1024 * 1024)
    print(f"  Saved: {int8_float_io_path} ({int8_float_io_size:.2f} MB)")

    # Summary
    print("\n" + "=" * 60)
    print("TFLite Conversion Summary:")
    print("=" * 60)
    print(f"  Float32:        {float32_size:.2f} MB")
    print(f"  Float16:        {float16_size:.2f} MB")
    print(f"  Int8 (full):    {int8_size:.2f} MB")
    print(f"  Int8 (float I/O): {int8_float_io_size:.2f} MB")
    
    if int8_size < 3.0:
        print(f"\n  Int8 model is under 3MB target for ESP32!")
    else:
        print(f"\n  WARNING: Int8 model exceeds 3MB target. Consider reducing alpha further.")

    return {
        "float32": float32_path,
        "float16": float16_path,
        "int8": int8_path,
        "int8_float_io": int8_float_io_path,
    }


def evaluate_tflite_model(tflite_path, val_generator, num_samples=500):
    """
    Evaluate a TFLite model on validation data.
    
    NOTE: val_generator already applies MobileNetV2 preprocessing ([-1, 1] range).
    For quantized models, we use the quantization parameters from the model itself.
    """
    print(f"\nEvaluating TFLite model: {os.path.basename(tflite_path)}")
    
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    input_dtype = input_details[0]["dtype"]
    input_quant = input_details[0].get("quantization_parameters", {})
    input_scale = input_quant.get("scales", [])
    input_zero_point = input_quant.get("zero_points", [])
    
    val_generator.reset()
    correct = 0
    total = 0
    
    for images, labels in val_generator:
        for image, label in zip(images, labels):
            if total >= num_samples:
                break
            
            # Prepare input - image is already preprocessed to [-1, 1] by val_generator
            input_data = np.expand_dims(image, axis=0)
            
            # Quantize input if needed using model's quantization parameters
            if input_dtype == np.uint8:
                # Use quantization parameters from the model
                if len(input_scale) > 0 and input_scale[0] != 0:
                    # Quantize: q = (float_val / scale) + zero_point
                    input_data = (input_data / input_scale[0]) + input_zero_point[0]
                else:
                    # Fallback: map [-1, 1] to [0, 255]
                    input_data = ((input_data + 1.0) / 2.0) * 255.0
                input_data = np.clip(input_data, 0, 255).astype(np.uint8)
            elif input_dtype == np.int8:
                if len(input_scale) > 0 and input_scale[0] != 0:
                    # Quantize: q = (float_val / scale) + zero_point
                    input_data = (input_data / input_scale[0]) + input_zero_point[0]
                else:
                    # Fallback: map [-1, 1] to [-128, 127]
                    input_data = input_data * 127.0
                input_data = np.clip(input_data, -128, 127).astype(np.int8)
            else:
                input_data = input_data.astype(np.float32)
            
            interpreter.set_tensor(input_details[0]["index"], input_data)
            interpreter.invoke()
            
            output_data = interpreter.get_tensor(output_details[0]["index"])
            
            # Dequantize output if needed
            output_dtype = output_details[0]["dtype"]
            if output_dtype in [np.uint8, np.int8]:
                output_quant = output_details[0].get("quantization_parameters", {})
                output_scale = output_quant.get("scales", [])
                output_zero_point = output_quant.get("zero_points", [])
                if len(output_scale) > 0 and output_scale[0] != 0:
                    # Dequantize: float_val = (q - zero_point) * scale
                    prediction = (output_data.astype(np.float32) - output_zero_point[0]) * output_scale[0]
                else:
                    prediction = output_data.astype(np.float32) / 255.0
            else:
                prediction = output_data
            
            predicted_class = 1 if prediction[0] > 0.5 else 0
            if predicted_class == int(label):
                correct += 1
            total += 1
        
        if total >= num_samples:
            break
    
    accuracy = correct / total if total > 0 else 0
    print(f"  Accuracy: {accuracy:.4f} ({correct}/{total} samples)")
    return accuracy


def save_training_summary(output_dirs, args, tflite_paths, final_metrics):
    """Save a training summary file."""
    summary_path = os.path.join(output_dirs["root"], "training_summary.txt")
    
    with open(summary_path, "w") as f:
        f.write("=" * 60 + "\n")
        f.write("Velutina Classifier Training Summary\n")
        f.write("=" * 60 + "\n\n")
        
        f.write("Training Parameters:\n")
        f.write(f"  Epochs: {args.epochs}\n")
        f.write(f"  Fine-tune epochs: {args.fine_tune_epochs}\n")
        f.write(f"  Batch size: {args.batch_size}\n")
        f.write(f"  Learning rate: {args.learning_rate}\n")
        f.write(f"  Fine-tune LR: {args.fine_tune_lr}\n")
        f.write(f"  Early stopping patience: {args.leave_epochs}\n\n")
        
        f.write("Data Paths:\n")
        f.write(f"  Velutina train: {args.velutina_train}\n")
        f.write(f"  Velutina val: {args.velutina_val}\n")
        f.write(f"  Other train: {args.other_train}\n")
        f.write(f"  Other val: {args.other_val}\n")
        f.write(f"  Velutina test: {args.velutina_test}\n")
        f.write(f"  Other test: {args.other_test}\n\n")
        
        f.write("Final Metrics:\n")
        for name, value in final_metrics.items():
            f.write(f"  {name}: {value:.4f}\n")
        f.write("\n")
        
        f.write("Output Files:\n")
        for name, path in tflite_paths.items():
            size_mb = os.path.getsize(path) / (1024 * 1024)
            f.write(f"  {name}: {path} ({size_mb:.2f} MB)\n")
        
        f.write("\n")
        f.write("For ESP32 deployment, use: velutina_classifier_int8.tflite\n")
        f.write("Output: 0.0 = other insect, 1.0 = velutina\n")
    
    print(f"Saved training summary: {summary_path}")
    return summary_path


# =============================================================================
# Final Validation Functions (Test Phase)
# =============================================================================

def collect_test_images(base_path: str) -> List[Path]:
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


def preprocess_test_image(image_path: str, target_size: tuple = (IMG_SIZE, IMG_SIZE)) -> np.ndarray:
    """Load and preprocess image for inference using MobileNetV2 preprocessing."""
    img = Image.open(image_path).convert('RGB')
    img = img.resize(target_size)
    img_array = np.array(img, dtype=np.float32)
    # MobileNetV2 preprocessing: scale to [-1, 1]
    img_array = preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


def preprocess_image_raw(image_path: str, target_size: tuple = (IMG_SIZE, IMG_SIZE)) -> np.ndarray:
    """Load image without model-specific preprocessing (for visualization)."""
    img = Image.open(image_path).convert('RGB')
    img = img.resize(target_size)
    img_array = np.array(img, dtype=np.float32) / 255.0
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


def run_inference_tf_model(model, image_path: str) -> Tuple[int, str, np.ndarray]:
    """Run inference using a full TensorFlow model."""
    input_data = preprocess_test_image(image_path)
    output = model.predict(input_data, verbose=0)
    return predict_with_threshold(output)


def run_inference_tflite(interpreter, image_path: str, input_details: dict, output_details: dict) -> Tuple[int, str, np.ndarray]:
    """Run inference using a TFLite model."""
    input_data = preprocess_test_image(image_path)
    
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


def generate_gradcam_tf_model(model, image_path: str) -> Optional[np.ndarray]:
    """
    Generate GradCAM heatmap for full TensorFlow models.
    """
    input_data = preprocess_test_image(image_path)
    input_tensor = tf.convert_to_tensor(input_data)
    
    # Find the last convolutional layer in the nested MobileNetV2
    last_conv_layer = None
    grad_model = None
    
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):  # MobileNetV2 is nested
            for sublayer in reversed(layer.layers):
                try:
                    output_shape = sublayer.output.shape
                    if len(output_shape) == 4:  # Conv layer
                        last_conv_layer_name = sublayer.name
                        grad_model = tf.keras.Model(
                            model.inputs,
                            [layer.get_layer(last_conv_layer_name).output, model.output]
                        )
                        break
                except (AttributeError, ValueError):
                    continue
            if grad_model is not None:
                break
    
    if grad_model is None:
        logger.warning("No Conv2D layer found for GradCAM")
        return None
    
    # Compute gradients
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(input_tensor)
        probs = normalize_output_to_dual_probs(predictions.numpy())
        predicted_class = np.argmax(probs)
        if predictions.shape[-1] == 1:
            class_output = predictions[:, 0]
        else:
            class_output = predictions[:, predicted_class]
    
    grads = tape.gradient(class_output, conv_outputs)
    
    if grads is None:
        return None
    
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
    
    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-10)
    heatmap = heatmap.numpy()
    
    # Resize to image size
    heatmap = np.array(Image.fromarray(heatmap).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR))
    
    return heatmap


def generate_gradcam_tflite(interpreter, image_path: str, input_details: dict, output_details: dict) -> np.ndarray:
    """
    Generate a GradCAM-like heatmap for TFLite models using occlusion-based approach.
    """
    input_data = preprocess_test_image(image_path)
    
    input_dtype = input_details['dtype']
    input_quant = input_details.get('quantization_parameters', {})
    input_scale = input_quant.get('scales', [])
    input_zero_point = input_quant.get('zero_points', [])
    
    def prepare_input(data):
        if input_dtype == np.uint8:
            if len(input_scale) > 0 and input_scale[0] != 0:
                data = (data / input_scale[0]) + input_zero_point[0]
            else:
                data = ((data + 1.0) / 2.0) * 255.0
            return np.clip(data, 0, 255).astype(np.uint8)
        elif input_dtype == np.int8:
            if len(input_scale) > 0 and input_scale[0] != 0:
                data = (data / input_scale[0]) + input_zero_point[0]
            else:
                data = data * 127.0
            return np.clip(data, -128, 127).astype(np.int8)
        else:
            return data.astype(np.float32)
    
    def get_output(data):
        interpreter.set_tensor(input_details['index'], data)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details['index']).copy()
        
        output_dtype = output_details['dtype']
        if output_dtype in [np.uint8, np.int8]:
            output_quant = output_details.get('quantization_parameters', {})
            output_scale = output_quant.get('scales', [])
            output_zero_point = output_quant.get('zero_points', [])
            if len(output_scale) > 0 and output_scale[0] != 0:
                output = (output.astype(np.float32) - output_zero_point[0]) * output_scale[0]
            else:
                output = output.astype(np.float32) / 255.0
        return output
    
    # Get original prediction
    original_output = get_output(prepare_input(input_data))
    original_probs = normalize_output_to_dual_probs(original_output)
    predicted_class = np.argmax(original_probs)
    original_score = original_probs[predicted_class]
    
    # Create importance map using sliding window occlusion
    h, w = IMG_SIZE, IMG_SIZE
    window_size = 16
    stride = 8
    importance_map = np.zeros((h, w), dtype=np.float32)
    count_map = np.zeros((h, w), dtype=np.float32)
    
    for y in range(0, h - window_size + 1, stride):
        for x in range(0, w - window_size + 1, stride):
            occluded_input = input_data.copy()
            occluded_input[0, y:y+window_size, x:x+window_size, :] = 0
            
            occluded_output = get_output(prepare_input(occluded_input))
            occluded_probs = normalize_output_to_dual_probs(occluded_output)
            occluded_score = occluded_probs[predicted_class]
            
            importance = max(0, original_score - occluded_score)
            importance_map[y:y+window_size, x:x+window_size] += importance
            count_map[y:y+window_size, x:x+window_size] += 1
    
    count_map[count_map == 0] = 1
    importance_map = importance_map / count_map
    
    if importance_map.max() > importance_map.min():
        importance_map = (importance_map - importance_map.min()) / (importance_map.max() - importance_map.min())
    
    return importance_map


def save_gradcam_visualization(image_path: str, heatmap: np.ndarray, output_path: str, 
                               true_class: str, pred_class: str, confidence: float) -> None:
    """Save GradCAM visualization overlaid on the original image."""
    if not HAS_MATPLOTLIB:
        return
    
    img = preprocess_image_raw(image_path)
    
    heatmap_colored = cm.jet(heatmap)[:, :, :3]
    
    alpha = 0.4
    overlay = heatmap_colored * alpha + img * (1 - alpha)
    overlay = np.clip(overlay, 0, 1)
    
    correct = "CORRECT" if true_class == pred_class else "WRONG"
    
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    
    axes[0].imshow(img)
    axes[0].set_title(f'Original\nTrue: {true_class}')
    axes[0].axis('off')
    
    axes[1].imshow(heatmap, cmap='jet')
    axes[1].set_title('Importance Map')
    axes[1].axis('off')
    
    axes[2].imshow(overlay)
    axes[2].set_title(f'Prediction: {pred_class}\nConf: {confidence:.2%} [{correct}]')
    axes[2].axis('off')
    
    plt.tight_layout()
    
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=100, bbox_inches='tight')
    plt.close(fig)


def write_validation_results(results: List[Dict], output_path: str, model_type: str) -> None:
    """Write classification results to a text file."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write(f"Model Validation Results - {model_type}\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 80 + "\n\n")
        
        total = len(results)
        correct = sum(1 for r in results if r.get('correct', False))
        errors = sum(1 for r in results if r.get('predicted_class') == 'ERROR')
        
        f.write("SUMMARY\n")
        f.write("-" * 40 + "\n")
        f.write(f"Total images: {total}\n")
        f.write(f"Correct predictions: {correct}\n")
        f.write(f"Incorrect predictions: {total - correct - errors}\n")
        f.write(f"Errors: {errors}\n")
        f.write(f"Accuracy: {100*correct/(total-errors) if (total-errors) > 0 else 0:.2f}%\n\n")
        
        f.write("PER-CLASS STATISTICS\n")
        f.write("-" * 40 + "\n")
        for class_name in CLASS_NAMES:
            class_results = [r for r in results if r.get('true_class') == class_name]
            class_correct = sum(1 for r in class_results if r.get('correct', False))
            class_total = len(class_results)
            accuracy = 100*class_correct/class_total if class_total > 0 else 0
            f.write(f"{class_name}: {class_correct}/{class_total} ({accuracy:.2f}%)\n")
        f.write("\n")
        
        f.write("DETAILED RESULTS\n")
        f.write("=" * 80 + "\n\n")
        
        for i, result in enumerate(results, 1):
            f.write(f"[{i}] {result['image_path']}\n")
            f.write(f"    True class: {result['true_class']}\n")
            f.write(f"    Predicted:  {result['predicted_class']}\n")
            
            if 'probabilities' in result:
                probs = result['probabilities']
                f.write(f"    Probabilities: velutina={probs['velutina']:.4f}, "
                       f"other_insect={probs['other_insect']:.4f}\n")
            
            status = "CORRECT" if result.get('correct') else "INCORRECT"
            if result.get('predicted_class') == 'ERROR':
                status = f"ERROR: {result.get('error', 'Unknown error')}"
            f.write(f"    Status: {status}\n\n")
    
    logger.info(f"Results written to: {output_path}")


def write_confusion_matrix(confusion_matrix: np.ndarray, output_path: str) -> None:
    """Write confusion matrix to CSV file."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    num_classes = len(CLASS_NAMES)
    
    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)
        
        header = ['True \\ Predicted'] + CLASS_NAMES
        writer.writerow(header)
        
        for i, class_name in enumerate(CLASS_NAMES):
            row = [class_name] + [int(confusion_matrix[i, j]) for j in range(num_classes)]
            writer.writerow(row)
        
        writer.writerow([])
        writer.writerow(['Metrics'])
        
        total = confusion_matrix.sum()
        correct = np.trace(confusion_matrix)
        accuracy = correct / total if total > 0 else 0
        
        writer.writerow(['Total', total])
        writer.writerow(['Correct', int(correct)])
        writer.writerow(['Accuracy', f'{accuracy:.4f}'])
        
        writer.writerow([])
        writer.writerow(['Per-class metrics'])
        writer.writerow(['Class', 'Precision', 'Recall', 'F1-Score', 'Support'])
        
        for i, class_name in enumerate(CLASS_NAMES):
            tp = confusion_matrix[i, i]
            fp = confusion_matrix[:, i].sum() - tp
            fn = confusion_matrix[i, :].sum() - tp
            support = confusion_matrix[i, :].sum()
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            
            writer.writerow([class_name, f'{precision:.4f}', f'{recall:.4f}', f'{f1:.4f}', int(support)])
    
    logger.info(f"Confusion matrix written to: {output_path}")


def run_final_validation(
    model,
    tflite_paths: Dict[str, str],
    velutina_test_path: str,
    other_test_path: str,
    output_base: str,
    enable_explainability: bool = True
) -> Dict[str, Dict]:
    """
    Run final validation on test data with TF model, TFLite float32, and TFLite int8 models.
    
    Creates subdirectories under output_base for each model type:
    - test_tensorflow/
    - test_tflite_float32/
    - test_tflite_int8/
    
    Args:
        model: Trained TensorFlow/Keras model
        tflite_paths: Dictionary with paths to TFLite models
        velutina_test_path: Path to velutina test images
        other_test_path: Path to other insect test images
        output_base: Base output directory
        enable_explainability: Whether to generate GradCAM images
        
    Returns:
        Dictionary with validation results for each model type
    """
    logger.info("\n" + "=" * 60)
    logger.info("Starting Final Validation on Test Data")
    logger.info("=" * 60)
    
    # Collect test images
    logger.info("Collecting test images...")
    image_paths_by_class = {
        'velutina': collect_test_images(velutina_test_path),
        'other_insect': collect_test_images(other_test_path)
    }
    
    for class_name, paths in image_paths_by_class.items():
        logger.info(f"  {class_name}: {len(paths)} images found")
    
    total_images = sum(len(paths) for paths in image_paths_by_class.values())
    if total_images == 0:
        logger.error("No test images found!")
        return {}
    
    # Define model configurations to test
    model_configs = [
        {
            'name': 'tensorflow',
            'display_name': 'TensorFlow Model',
            'type': 'tf',
            'model': model,
            'path': None
        },
        {
            'name': 'tflite_float32',
            'display_name': 'TFLite Float32 Model',
            'type': 'tflite',
            'model': None,
            'path': tflite_paths.get('float32')
        },
        {
            'name': 'tflite_int8',
            'display_name': 'TFLite Int8 Model',
            'type': 'tflite',
            'model': None,
            'path': tflite_paths.get('int8')
        }
    ]
    
    all_results = {}
    
    for config in model_configs:
        if config['type'] == 'tflite' and config['path'] is None:
            logger.warning(f"Skipping {config['display_name']}: model path not found")
            continue
        
        logger.info(f"\n{'=' * 60}")
        logger.info(f"Validating: {config['display_name']}")
        logger.info(f"{'=' * 60}")
        
        # Create output directory for this model type
        test_output_dir = os.path.join(output_base, f"test_{config['name']}")
        explainability_dir = os.path.join(test_output_dir, "explainability")
        os.makedirs(test_output_dir, exist_ok=True)
        if enable_explainability:
            os.makedirs(explainability_dir, exist_ok=True)
        
        # Load TFLite interpreter if needed
        interpreter = None
        input_details = None
        output_details = None
        
        if config['type'] == 'tflite':
            interpreter = tf.lite.Interpreter(model_path=config['path'])
            interpreter.allocate_tensors()
            input_details = interpreter.get_input_details()[0]
            output_details = interpreter.get_output_details()[0]
            logger.info(f"  Input shape: {input_details['shape']}, dtype: {input_details['dtype']}")
        
        # Process all images
        results = []
        confusion_matrix = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int32)
        processed = 0
        
        for true_class_name, image_paths in image_paths_by_class.items():
            true_class_idx = CLASS_INDICES[true_class_name]
            
            logger.info(f"  Processing class '{true_class_name}': {len(image_paths)} images")
            
            for image_path in image_paths:
                processed += 1
                
                if processed % 50 == 0 or processed == total_images:
                    logger.info(f"    Progress: {processed}/{total_images} ({100*processed/total_images:.1f}%)")
                
                try:
                    # Run inference
                    if config['type'] == 'tf':
                        pred_class_idx, pred_class_name, probs = run_inference_tf_model(
                            config['model'], str(image_path)
                        )
                    else:
                        pred_class_idx, pred_class_name, probs = run_inference_tflite(
                            interpreter, str(image_path), input_details, output_details
                        )
                    
                    # Update confusion matrix
                    confusion_matrix[true_class_idx, pred_class_idx] += 1
                    
                    # Generate GradCAM only for the TensorFlow model (best quality) and every 10th image
                    if enable_explainability and config['type'] == 'tf' and processed % 10 == 0:
                        try:
                            heatmap = generate_gradcam_tf_model(config['model'], str(image_path))
                            if heatmap is not None:
                                output_filename = f"gradcam_{true_class_name}_{image_path.stem}.png"
                                output_path = os.path.join(explainability_dir, true_class_name, output_filename)
                                confidence = probs[pred_class_idx]
                                save_gradcam_visualization(
                                    str(image_path), heatmap, output_path,
                                    true_class_name, pred_class_name, confidence
                                )
                        except Exception as e:
                            logger.warning(f"    Could not generate GradCAM for {image_path}: {e}")
                    
                    # Store result
                    result = {
                        'image_path': str(image_path),
                        'true_class': true_class_name,
                        'predicted_class': pred_class_name,
                        'correct': true_class_name == pred_class_name,
                        'probabilities': {
                            'velutina': float(probs[0]),
                            'other_insect': float(probs[1])
                        }
                    }
                    results.append(result)
                    
                except Exception as e:
                    logger.error(f"    Error processing {image_path}: {e}")
                    results.append({
                        'image_path': str(image_path),
                        'true_class': true_class_name,
                        'predicted_class': 'ERROR',
                        'correct': False,
                        'error': str(e)
                    })
        
        # Write results
        results_file = os.path.join(test_output_dir, "results.txt")
        write_validation_results(results, results_file, config['display_name'])
        
        confusion_file = os.path.join(test_output_dir, "confusion_matrix.csv")
        write_confusion_matrix(confusion_matrix, confusion_file)
        
        # Calculate and log summary
        correct = sum(1 for r in results if r.get('correct', False))
        errors = sum(1 for r in results if r.get('predicted_class') == 'ERROR')
        accuracy = correct / (len(results) - errors) if (len(results) - errors) > 0 else 0
        
        logger.info(f"\n  {config['display_name']} Results:")
        logger.info(f"    Accuracy: {accuracy:.2%} ({correct}/{len(results) - errors})")
        logger.info(f"    Results saved to: {test_output_dir}")
        
        all_results[config['name']] = {
            'accuracy': accuracy,
            'correct': correct,
            'total': len(results) - errors,
            'errors': errors,
            'confusion_matrix': confusion_matrix,
            'output_dir': test_output_dir
        }
    
    # Print comparison summary
    logger.info("\n" + "=" * 60)
    logger.info("Final Validation Summary")
    logger.info("=" * 60)
    for name, result in all_results.items():
        logger.info(f"  {name}: {result['accuracy']:.2%} ({result['correct']}/{result['total']})")
    
    return all_results


def main():
    # Check venv
    check_venv()
    
    # Setup GPU for CUDA acceleration
    gpu_available = setup_gpu()
    
    args = parse_args()

    # Setup output directories
    print("\nSetting up output directories...")
    output_dirs = setup_output_directories(args.output)
    print(f"Output root: {args.output}")

    # Verify input directories exist (training and validation)
    print("\nVerifying training/validation directories...")
    for name, path in [
        ("velutina_train", args.velutina_train),
        ("velutina_val", args.velutina_val),
        ("other_train", args.other_train),
        ("other_val", args.other_val),
    ]:
        if not os.path.isdir(path):
            raise ValueError(f"Directory not found: {name} = {path}")
        print(f"  Found {name}: {path}")

    # Verify test directories exist (separate from training)
    print("\nVerifying test directories (not used in training)...")
    for name, path in [
        ("velutina_test", args.velutina_test),
        ("other_test", args.other_test),
    ]:
        if not os.path.isdir(path):
            raise ValueError(f"Directory not found: {name} = {path}")
        print(f"  Found {name}: {path}")

    # Prepare directory structure for ImageDataGenerator
    print("\nPreparing data structure...")
    temp_dir, train_dir, val_dir = prepare_directory_structure(
        args.velutina_train, args.velutina_val, args.other_train, args.other_val
    )

    enable_explainability = not args.no_explainability

    try:
        # Create data generators
        print("\nCreating data generators...")
        train_generator, val_generator = create_data_generators(
            train_dir, val_dir, args.batch_size
        )
        
        print(f"  Training samples: {train_generator.samples}")
        print(f"  Validation samples: {val_generator.samples}")
        print(f"  Class indices: {train_generator.class_indices}")

        # Build model
        print("\nBuilding model...")
        model, base_model = build_model()
        model = compile_model(model, args.learning_rate)
        model.summary()

        # Phase 1: Train with frozen base
        print("\n" + "=" * 60)
        print("Phase 1: Training with frozen MobileNetV2 base...")
        print("=" * 60)
        
        history1 = model.fit(
            train_generator,
            epochs=args.epochs,
            validation_data=val_generator,
            callbacks=get_callbacks(output_dirs, "phase1", args.leave_epochs),
            verbose=1,
        )

        # Phase 2: Fine-tune top layers of base model
        print("\n" + "=" * 60)
        print("Phase 2: Fine-tuning top layers...")
        print("=" * 60)
        
        # Unfreeze the top layers of MobileNetV2
        base_model.trainable = True
        
        # Freeze all layers except the last 30
        for layer in base_model.layers[:-30]:
            layer.trainable = False
        
        # Recompile with lower learning rate
        model = compile_model(model, args.fine_tune_lr)
        
        # Count trainable parameters
        trainable_params = sum(
            tf.keras.backend.count_params(w) for w in model.trainable_weights
        )
        print(f"Trainable parameters after unfreezing: {trainable_params:,}")
        
        history2 = model.fit(
            train_generator,
            epochs=args.fine_tune_epochs,
            validation_data=val_generator,
            callbacks=get_callbacks(output_dirs, "phase2", args.leave_epochs),
            verbose=1,
        )

        # Final evaluation
        print("\n" + "=" * 60)
        print("Final Evaluation:")
        print("=" * 60)
        
        val_generator.reset()
        results = model.evaluate(val_generator, verbose=1)
        print(f"\nFinal metrics:")
        final_metrics = {}
        for name, value in zip(model.metrics_names, results):
            print(f"  {name}: {value:.4f}")
            final_metrics[name] = value

        # Convert to TFLite
        tflite_paths = convert_to_tflite(model, output_dirs, val_generator)

        # Evaluate TFLite models
        print("\n" + "=" * 60)
        print("TFLite Model Evaluation:")
        print("=" * 60)
        
        for name, path in tflite_paths.items():
            evaluate_tflite_model(path, val_generator)

        # Save training summary
        save_training_summary(output_dirs, args, tflite_paths, final_metrics)

        # Run final validation on test data
        print("\n" + "=" * 60)
        print("Starting Final Validation on Test Data")
        print("=" * 60)
        print("NOTE: Test images are separate from training/validation data")
        
        validation_results = run_final_validation(
            model=model,
            tflite_paths=tflite_paths,
            velutina_test_path=args.velutina_test,
            other_test_path=args.other_test,
            output_base=args.output,
            enable_explainability=enable_explainability
        )

        print("\n" + "=" * 60)
        print("Training and Validation Complete!")
        print("=" * 60)
        print(f"\nAll output files saved to: {args.output}")
        print(f"  Models:          {output_dirs['models']}")
        print(f"  Logs:            {output_dirs['logs']}")
        print(f"  Checkpoints:     {output_dirs['checkpoints']}")
        print(f"\nTest Validation Results:")
        for model_name, result in validation_results.items():
            print(f"  test_{model_name}/: accuracy={result['accuracy']:.2%}")
        print(f"  (Explainability images in test_tensorflow/explainability/)")
        print("\nFor ESP32 deployment, use: velutina_classifier_int8.tflite")
        print("The model outputs a single value between 0-1:")
        print("  - 0.0 = confident 'other' insect")
        print("  - 1.0 = confident 'velutina'")

    finally:
        # Cleanup temporary directory
        print(f"\nCleaning up temporary directory: {temp_dir}")
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
