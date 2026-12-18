#!/usr/bin/env python3
"""
Asian Hornet Classifier Training Script

Trains an EfficientNetB5 model with Noisy Student weights to classify:
1. Asian hornet (highest precedence)
2. Other insect
3. No insect (lowest precedence)

Features:
- Class balancing for imbalanced datasets
- Grad-CAM++ explainability images
- Overfitting detection with visual/textual reporting
- Training history plots
- TensorFlow Lite Micro conversion
- Strict separation of training and verification data

Usage:
    python train_hornet_classifier.py --train /path/to/train/data --verify /path/to/verify/data

Both paths should contain subfolders: asian_hornet/, other_insect/, no_insect/
"""

import os
import sys
import json
import argparse
import warnings
from pathlib import Path
from datetime import datetime
from typing import Tuple, Dict, List, Optional

import numpy as np
import tensorflow as tf
import keras
from keras import layers, Model
from keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, Callback
)
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
from PIL import Image

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# =============================================================================
# CONFIGURATION
# =============================================================================

class Config:
    """Training configuration - modify these parameters as needed."""
    
    # These will be set from command line arguments
    TRAIN_DIR: Optional[Path] = None
    VERIFY_DIR: Optional[Path] = None
    
    # Class folder names (same structure for both train and verify)
    CLASS_FOLDERS = {
        "asian_hornet": "asian_hornet",    # Class 0 - highest precedence
        "other_insect": "other_insect",    # Class 1
        "no_insect": "no_insect"           # Class 2 - lowest precedence
    }
    
    # Output paths
    OUTPUT_DIR = Path("./output")
    MODEL_DIR = OUTPUT_DIR / "models"
    EXPLAINABILITY_DIR = OUTPUT_DIR / "explainability"
    PLOTS_DIR = OUTPUT_DIR / "plots"
    
    # Model parameters - Updated for EfficientNetB5 with 128x128 input
    INPUT_SIZE = (128, 128)
    INPUT_SHAPE = (128, 128, 3)
    NUM_CLASSES = 3
    
    # Training parameters
    BATCH_SIZE = 32
    EPOCHS = 10
    INITIAL_LR = 1e-3
    MIN_LR = 1e-7
    
    # Precedence thresholds for prediction
    ASIAN_HORNET_THRESHOLD = 0.3  # If P(asian_hornet) > threshold, predict asian_hornet
    OTHER_INSECT_THRESHOLD = 0.3  # If P(other_insect) > threshold, predict other_insect
    

    
    # Class names in order (index = class label)
    CLASS_NAMES = ["asian_hornet", "other_insect", "no_insect"]
    CLASS_LABELS = {
        0: "Asian hornet detected",
        1: "Other insect detected", 
        2: "No insect detected"
    }


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train Asian Hornet Classifier using EfficientNetB5",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
    python train_hornet_classifier.py --train ./data/train --verify ./data/verify

Both --train and --verify directories should contain subfolders:
    asian_hornet/   - Images containing Asian hornets
    other_insect/   - Images containing other insects
    no_insect/      - Images containing no insects
        """
    )
    
    parser.add_argument(
        "--train",
        type=str,
        required=True,
        help="Path to training data directory (required)"
    )
    
    parser.add_argument(
        "--verify",
        type=str,
        required=True,
        help="Path to verification data directory (required)"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        default="./output",
        help="Path to output directory (default: ./output)"
    )
    
    args = parser.parse_args()
    
    # Validate paths
    train_path = Path(args.train)
    verify_path = Path(args.verify)
    
    if not train_path.exists():
        parser.error(f"Training data path does not exist: {train_path}")
    
    if not verify_path.exists():
        parser.error(f"Verification data path does not exist: {verify_path}")
    
    # Check that train and verify are different directories
    if train_path.resolve() == verify_path.resolve():
        parser.error("Training and verification paths must be different directories!")
    
    # Check for class subfolders
    for class_name in Config.CLASS_NAMES:
        train_class_dir = train_path / class_name
        verify_class_dir = verify_path / class_name
        
        if not train_class_dir.exists():
            parser.error(f"Training class folder not found: {train_class_dir}")
        
        if not verify_class_dir.exists():
            parser.error(f"Verification class folder not found: {verify_class_dir}")
    
    return args


def setup_directories():
    """Create output directories if they don't exist."""
    Config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    Config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    Config.EXPLAINABILITY_DIR.mkdir(parents=True, exist_ok=True)
    Config.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Create class subdirs in explainability folder for both train and verify
    for split in ['train', 'verify']:
        for class_name in Config.CLASS_NAMES:
            (Config.EXPLAINABILITY_DIR / split / class_name).mkdir(parents=True, exist_ok=True)


# =============================================================================
# DATA LOADING AND PREPROCESSING
# =============================================================================

def load_images_from_directory(
    data_dir: Path, 
    dataset_name: str
) -> Tuple[List[str], List[int], Dict[int, int]]:
    """
    Load image paths and labels from a directory.
    
    Args:
        data_dir: Path to data directory with class subfolders
        dataset_name: Name for logging (e.g., "training", "verification")
    
    Returns:
        image_paths: List of image file paths
        labels: List of corresponding labels
        class_counts: Dictionary of class counts
    """
    print(f"\nLoading {dataset_name} data from: {data_dir}")
    
    image_paths = []
    labels = []
    class_counts = {i: 0 for i in range(Config.NUM_CLASSES)}
    
    for class_idx, class_name in enumerate(Config.CLASS_NAMES):
        class_folder = data_dir / Config.CLASS_FOLDERS[class_name]
        
        # Find all JPEG images
        for ext in ['*.jpg', '*.jpeg', '*.JPG', '*.JPEG', '*.png', '*.PNG']:
            for img_path in class_folder.glob(ext):
                image_paths.append(str(img_path))
                labels.append(class_idx)
                class_counts[class_idx] += 1
    
    print(f"  Class distribution:")
    for class_idx, class_name in enumerate(Config.CLASS_NAMES):
        print(f"    {class_name}: {class_counts[class_idx]} images")
    print(f"  Total: {len(image_paths)} images")
    
    return image_paths, labels, class_counts


def load_dataset() -> Tuple[tf.data.Dataset, tf.data.Dataset, Dict[int, float], List[str], List[str]]:
    """
    Load training and verification datasets.
    
    Training data is used 100% for training.
    Verification data is used for validation during training and final evaluation.
    
    Returns:
        train_ds: Training dataset
        verify_ds: Verification dataset (used as validation)
        class_weights: Dictionary of class weights for balancing (from training data)
        train_paths: List of training image paths (for explainability)
        verify_paths: List of verification image paths (for explainability)
    """
    print("\n" + "="*60)
    print("LOADING DATASETS")
    print("="*60)
    
    # Ensure paths are set (they should be set from command line args)
    assert Config.TRAIN_DIR is not None, "TRAIN_DIR not set"
    assert Config.VERIFY_DIR is not None, "VERIFY_DIR not set"
    
    # Load training data
    train_paths, train_labels, train_counts = load_images_from_directory(
        Config.TRAIN_DIR, "training"
    )
    
    # Load verification data
    verify_paths, verify_labels, verify_counts = load_images_from_directory(
        Config.VERIFY_DIR, "verification"
    )
    
    if len(train_paths) == 0:
        raise ValueError("No training images found!")
    
    if len(verify_paths) == 0:
        raise ValueError("No verification images found!")
    
    # Verify no overlap between train and verify paths
    train_set = set(Path(p).resolve() for p in train_paths)
    verify_set = set(Path(p).resolve() for p in verify_paths)
    overlap = train_set & verify_set
    
    if overlap:
        raise ValueError(
            f"CRITICAL: Found {len(overlap)} overlapping files between train and verify!\n"
            f"First few: {list(overlap)[:3]}"
        )
    
    print(f"\n  Data integrity check: PASSED (no overlap between train and verify)")
    
    # Compute class weights for balancing (from training data only)
    train_labels_array = np.array(train_labels)
    class_weights_array = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(train_labels_array),
        y=train_labels_array
    )
    class_weights = {i: w for i, w in enumerate(class_weights_array)}
    
    print(f"\nComputed class weights (from training data):")
    for class_idx, weight in class_weights.items():
        print(f"  {Config.CLASS_NAMES[class_idx]}: {weight:.4f}")
    
    # Create datasets
    print(f"\nCreating TensorFlow datasets...")
    train_ds = create_dataset(train_paths, train_labels, augment=True, shuffle=True)
    verify_ds = create_dataset(verify_paths, verify_labels, augment=False, shuffle=False)
    
    print(f"  Training batches: {train_ds.cardinality().numpy()}")
    print(f"  Verification batches: {verify_ds.cardinality().numpy()}")
    
    return train_ds, verify_ds, class_weights, train_paths, verify_paths


def load_and_preprocess_image(path: str, label: int) -> Tuple[tf.Tensor, int]:
    """Load and preprocess a single image."""
    # Read file
    img = tf.io.read_file(path)
    
    # Decode image (handle both JPEG and PNG)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    
    # Resize to target size
    img = tf.image.resize(img, Config.INPUT_SIZE)
    
    # Normalize and apply EfficientNet preprocessing
    img = tf.cast(img, tf.float32)
    img = keras.applications.efficientnet.preprocess_input(img)
    
    return img, label


def augment_image(image: tf.Tensor, label: int) -> Tuple[tf.Tensor, int]:
    """Apply data augmentation to an image."""
    # Random horizontal flip
    image = tf.image.random_flip_left_right(image)
    
    # Random brightness
    image = tf.image.random_brightness(image, max_delta=0.2)
    
    # Random contrast
    image = tf.image.random_contrast(image, lower=0.8, upper=1.2)
    
    # Random saturation
    image = tf.image.random_saturation(image, lower=0.8, upper=1.2)
    
    # Random rotation (90 degree increments)
    if tf.random.uniform([]) > 0.5:
        image = tf.image.rot90(image, k=tf.random.uniform([], 0, 4, dtype=tf.int32))
    
    return image, label


def create_dataset(
    paths: List[str], 
    labels: List[int], 
    augment: bool = False,
    shuffle: bool = False
) -> tf.data.Dataset:
    """Create a tf.data.Dataset from paths and labels."""
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(load_and_preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
    
    if augment:
        ds = ds.map(augment_image, num_parallel_calls=tf.data.AUTOTUNE)
    
    if shuffle:
        ds = ds.shuffle(buffer_size=1000)
    
    ds = ds.batch(Config.BATCH_SIZE)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    
    return ds


# =============================================================================
# MODEL BUILDING
# =============================================================================

def build_model() -> Tuple[Model, str]:
    """
    Build EfficientNetB5 model with pretrained weights.
    
    Note: EfficientNetB5 expects 456x456 input by default, but we're using 128x128.
    The model will adapt but may have reduced performance compared to larger inputs.
    
    Returns:
        model: The compiled model
        gradcam_layer_name: Name of the layer to use for Grad-CAM++
    """
    print("\n" + "="*60)
    print("BUILDING MODEL")
    print("="*60)
    
    # Load EfficientNetB5 with pretrained weights
    # Using pooling=None to keep the 4D conv output for Grad-CAM
    base_model = keras.applications.EfficientNetB5(
        include_top=False,
        weights='imagenet',
        input_shape=Config.INPUT_SHAPE,
        pooling=None  # Don't use built-in pooling - we'll add it ourselves
    )
    
    print("Note: Using EfficientNetB5 with ImageNet weights")
    print(f"      Input size: {Config.INPUT_SIZE[0]}x{Config.INPUT_SIZE[1]}")
    
    # Freeze base model initially
    base_model.trainable = False
    
    # Find the last conv layer name for Grad-CAM (before we wrap the model)
    gradcam_layer_name = None
    for layer in reversed(base_model.layers):
        if 'top_conv' in layer.name or 'conv' in layer.name.lower():
            gradcam_layer_name = layer.name
            print(f"Grad-CAM++ will use layer: {gradcam_layer_name}")
            break
    
    # Build classification head
    inputs = keras.Input(shape=Config.INPUT_SHAPE, name='input_image')
    
    # Get base model output (4D tensor: batch, height, width, channels)
    x = base_model(inputs, training=False)
    
    # Add a named layer for Grad-CAM access (this preserves the 4D spatial info)
    x = layers.Conv2D(x.shape[-1], (1, 1), padding='same', name='gradcam_target')(x)
    
    # Now apply global average pooling
    x = layers.GlobalAveragePooling2D(name='global_avg_pool')(x)
    
    # Classification head
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation='relu', name='dense_hidden')(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(Config.NUM_CLASSES, activation='softmax', name='predictions')(x)
    
    model = Model(inputs, outputs, name='hornet_classifier')
    
    print(f"\nModel summary:")
    print(f"  Base model: EfficientNetB5")
    print(f"  Input shape: {Config.INPUT_SHAPE}")
    print(f"  Output classes: {Config.NUM_CLASSES}")
    print(f"  Total parameters: {model.count_params():,}")
    print(f"  Grad-CAM target layer: gradcam_target")
    
    return model, 'gradcam_target'


def unfreeze_model(model: Model, num_layers_to_unfreeze: int = 30):
    """Unfreeze the top layers of the base model for fine-tuning."""
    # Find the base model (first layer after input)
    base_model = model.layers[1]
    base_model.trainable = True
    
    # Freeze all but the last num_layers_to_unfreeze layers
    for layer in base_model.layers[:-num_layers_to_unfreeze]:
        layer.trainable = False
    
    trainable_count = sum([np.prod(w.shape.as_list()) for w in model.trainable_weights])
    print(f"\nUnfroze top {num_layers_to_unfreeze} layers")
    print(f"Trainable parameters: {trainable_count:,}")


# =============================================================================
# GRAD-CAM++ IMPLEMENTATION
# =============================================================================

class GradCAMPlusPlus:
    """Grad-CAM++ implementation for CNN explainability."""
    
    def __init__(self, model: Model, layer_name: Optional[str] = None):
        """
        Initialize Grad-CAM++.
        
        Args:
            model: The trained model
            layer_name: Name of the convolutional layer to use (auto-detected if None)
        """
        self.model = model
        self.layer_name, self.target_layer = self._find_target_layer(layer_name)
        
        print(f"Grad-CAM++ using layer: {self.layer_name}")
        
        # Build gradient model
        self.grad_model = Model(
            inputs=model.inputs,
            outputs=[
                self.target_layer.output,
                model.output
            ]
        )
    
    def _find_target_layer(self, layer_name: Optional[str] = None) -> Tuple[str, layers.Layer]:
        """Find the last convolutional layer in the model."""
        
        print("Searching for target convolutional layer...")
        print(f"Model has {len(self.model.layers)} top-level layers")
        
        # If layer name specified, try to find it
        if layer_name:
            try:
                layer = self.model.get_layer(layer_name)
                print(f"Using specified layer: {layer_name}")
                return layer_name, layer
            except ValueError:
                print(f"Specified layer '{layer_name}' not found, auto-detecting...")
        
        # For EfficientNet wrapped in functional model, look inside the base model
        for layer in self.model.layers:
            layer_type = type(layer).__name__
            
            # Check if this is the EfficientNet base model
            if hasattr(layer, 'layers') and len(layer.layers) > 10:
                print(f"Found nested model: {layer.name} ({layer_type}) with {len(layer.layers)} layers")
                efficientnet_layers = layer.layers
                
                # First try to find 'top_conv' which is the last conv in EfficientNet
                for sublayer in reversed(efficientnet_layers):
                    if 'top_conv' in sublayer.name:
                        print(f"Found EfficientNet top_conv layer: {sublayer.name}")
                        return sublayer.name, sublayer
                
                # Fallback: find any conv layer from the end
                for sublayer in reversed(efficientnet_layers):
                    if 'conv' in sublayer.name.lower():
                        try:
                            output_shape = sublayer.output_shape
                            if isinstance(output_shape, tuple) and len(output_shape) == 4:
                                print(f"Found conv layer: {sublayer.name} with shape {output_shape}")
                                return sublayer.name, sublayer
                        except Exception:
                            continue
        
        # Fallback: search in top-level model layers for any layer with 4D output
        print("Searching top-level layers...")
        for layer in reversed(self.model.layers):
            try:
                output_shape = layer.output_shape
                if isinstance(output_shape, tuple) and len(output_shape) == 4:
                    print(f"Found 4D layer: {layer.name} with shape {output_shape}")
                    return layer.name, layer
            except:
                continue
        
        # List all layers for debugging
        print("\nAll model layers:")
        for i, layer in enumerate(self.model.layers):
            try:
                print(f"  {i}: {layer.name} - {type(layer).__name__} - {layer.output_shape}")
            except:
                print(f"  {i}: {layer.name} - {type(layer).__name__} - (shape unavailable)")
        
        raise ValueError("Could not find a suitable convolutional layer for Grad-CAM++")
    
    def compute_heatmap(
        self, 
        image: np.ndarray, 
        class_idx: Optional[int] = None  # type: ignore[assignment]
    ) -> np.ndarray:
        """
        Compute Grad-CAM++ heatmap for an image.
        
        Args:
            image: Input image (preprocessed)
            class_idx: Target class index (uses predicted class if None)
            
        Returns:
            Heatmap array normalized to [0, 1]
        """
        # Expand dims if needed
        if len(image.shape) == 3:
            image = np.expand_dims(image, axis=0)
        
        # Convert to tensor for gradient computation
        image_tensor = tf.cast(image, tf.float32)
        
        # Try Grad-CAM++ first, fall back to Grad-CAM if it fails
        try:
            return self._compute_gradcam_plusplus(image_tensor, class_idx)
        except Exception:
            return self._compute_gradcam(image_tensor, class_idx)
    
    def _compute_gradcam(
        self, 
        image: tf.Tensor, 
        class_idx: Optional[int] = None
    ) -> np.ndarray:
        """Standard Grad-CAM implementation (more stable)."""
        with tf.GradientTape() as tape:
            conv_outputs, predictions = self.grad_model(image)
            
            if class_idx is None:
                class_idx = int(tf.argmax(predictions[0]).numpy())
            
            class_output = predictions[:, class_idx]
        
        # Compute gradients
        grads = tape.gradient(class_output, conv_outputs)
        
        # Global average pooling of gradients
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        # Weight the conv outputs by the pooled gradients
        conv_outputs = conv_outputs[0]
        heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
        
        # Apply ReLU and normalize
        heatmap = tf.nn.relu(heatmap)
        heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-10)
        
        return heatmap.numpy()
    
    def _compute_gradcam_plusplus(
        self, 
        image: tf.Tensor, 
        class_idx: Optional[int] = None
    ) -> np.ndarray:
        """Grad-CAM++ implementation."""
        with tf.GradientTape(persistent=True) as tape:
            tape.watch(image)
            conv_outputs, predictions = self.grad_model(image)
            tape.watch(conv_outputs)
            
            if class_idx is None:
                class_idx = int(tf.argmax(predictions[0]).numpy())
            
            class_output = predictions[:, class_idx]
        
        # First derivative
        first_grads = tape.gradient(class_output, conv_outputs)
        del tape
        
        # Grad-CAM++ weights
        conv_outputs_val = conv_outputs[0]
        first_grads_val = first_grads[0]
        
        # Alpha computation (simplified Grad-CAM++)
        relu_grads = tf.nn.relu(first_grads_val)
        alpha_num = tf.square(relu_grads)
        alpha_denom = 2.0 * alpha_num + tf.reduce_sum(
            conv_outputs_val * tf.pow(relu_grads, 3), 
            axis=(0, 1), 
            keepdims=True
        ) + 1e-10
        alphas = alpha_num / alpha_denom
        
        # Weights
        weights = tf.reduce_sum(alphas * relu_grads, axis=(0, 1))
        
        # Generate heatmap
        heatmap = tf.reduce_sum(conv_outputs_val * weights, axis=-1)
        heatmap = tf.nn.relu(heatmap)
        
        # Normalize
        heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-10)
        
        return heatmap.numpy()
    
    def overlay_heatmap(
        self, 
        original_image: np.ndarray, 
        heatmap: np.ndarray, 
        alpha: float = 0.4
    ) -> np.ndarray:
        """
        Overlay heatmap on original image.
        
        Args:
            original_image: Original image (uint8, 0-255)
            heatmap: Computed heatmap
            alpha: Transparency of heatmap overlay
            
        Returns:
            Overlaid image
        """
        # Resize heatmap to image size
        heatmap_resized = tf.image.resize(
            heatmap[..., np.newaxis], 
            original_image.shape[:2]
        ).numpy().squeeze()
        
        # Convert to colormap (jet)
        heatmap_colored = plt.cm.jet(heatmap_resized)[:, :, :3]
        heatmap_colored = (heatmap_colored * 255).astype(np.uint8)
        
        # Ensure original image is uint8
        if original_image.max() <= 1.0:
            original_image = (original_image * 255).astype(np.uint8)
        
        # Overlay
        overlaid = (alpha * heatmap_colored + (1 - alpha) * original_image).astype(np.uint8)
        
        return overlaid


def generate_explainability_images(
    model: Model, 
    train_paths: List[str],
    verify_paths: List[str],
    gradcam: GradCAMPlusPlus
):
    """
    Generate Grad-CAM++ explainability images for all training and verification images.
    
    Args:
        model: Trained model
        train_paths: List of training image paths
        verify_paths: List of verification image paths
        gradcam: GradCAMPlusPlus instance
    """
    print("\n" + "="*60)
    print("GENERATING EXPLAINABILITY IMAGES")
    print("="*60)
    
    # Process both train and verify images
    datasets = [
        ("train", train_paths),
        ("verify", verify_paths)
    ]
    
    for split_name, image_paths in datasets:
        print(f"\nProcessing {split_name} images ({len(image_paths)} total)...")
        
        success_count = 0
        error_count = 0
        
        for idx, img_path in enumerate(image_paths):
            if idx % 100 == 0:
                print(f"  Processing {idx}/{len(image_paths)} images...")
            
            try:
                # Load original image
                original_img = np.array(Image.open(img_path).convert('RGB'))
                original_img = np.array(Image.fromarray(original_img).resize(Config.INPUT_SIZE))
                
                # Preprocess for model
                preprocessed = keras.applications.efficientnet.preprocess_input(
                    original_img.astype(np.float32)
                )
                
                # Compute heatmap
                heatmap = gradcam.compute_heatmap(preprocessed)
                
                # Create overlay
                overlay = gradcam.overlay_heatmap(original_img, heatmap)
                
                # Determine output path
                img_path_obj = Path(img_path)
                class_name = img_path_obj.parent.name
                
                # Ensure the class subdirectory exists
                output_dir = Config.EXPLAINABILITY_DIR / split_name / class_name
                output_dir.mkdir(parents=True, exist_ok=True)
                
                output_path = output_dir / img_path_obj.name
                
                # Save
                Image.fromarray(overlay).save(output_path)
                success_count += 1
                
            except Exception as e:
                error_count += 1
                if error_count <= 5:
                    print(f"  Error processing {img_path}: {e}")
                elif error_count == 6:
                    print("  (Suppressing further error messages...)")
        
        print(f"  {split_name}: Generated {success_count}/{len(image_paths)} explainability images")
        if error_count > 0:
            print(f"  {split_name}: {error_count} errors")
    
    print(f"\nExplainability images saved to: {Config.EXPLAINABILITY_DIR}")


# =============================================================================
# OVERFITTING DETECTION
# =============================================================================

def detect_overfitting(history: keras.callbacks.History, threshold: float = 0.1) -> bool:
    """
    Detect overfitting based on training history.

    Args:
        history: Training history from model.fit()
        threshold: Minimum difference between train and val accuracy to flag overfitting

    Returns:
        True if overfitting detected, False otherwise
    """
    try:
        # Get final accuracies
        final_train_acc = history.history['accuracy'][-1]
        final_val_acc = history.history['val_accuracy'][-1]

        # Check if training accuracy is significantly higher than validation
        acc_diff = final_train_acc - final_val_acc

        if acc_diff > threshold:
            print(f"Overfitting detected! Training accuracy ({final_train_acc:.2f}) significantly higher than validation accuracy ({final_val_acc:.2f})")
            print(f"Accuracy difference: {acc_diff:.4f}")
            return True
        else:
            print(f"No overfitting detected. Accuracy difference: {acc_diff:.4f}")
            return False
    except KeyError:
        print("Warning: Could not detect overfitting - accuracy metrics not available")
        return False


def plot_training_history(history: keras.callbacks.History, output_dir: Path):
    """
    Plot and save training history curves.

    Args:
        history: Training history from model.fit()
        output_dir: Directory to save plots
    """
    try:
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))

        # Loss
        ax1.plot(history.history['loss'], label='Training Loss')
        ax1.plot(history.history['val_loss'], label='Validation Loss')
        ax1.set_title('Model Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)

        # Accuracy
        ax2.plot(history.history['accuracy'], label='Training Accuracy')
        ax2.plot(history.history['val_accuracy'], label='Validation Accuracy')
        ax2.set_title('Model Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.legend()
        ax2.grid(True)

        # Loss difference
        if len(history.history['loss']) > 1:
            train_loss = np.array(history.history['loss'])
            val_loss = np.array(history.history['val_loss'])
            loss_diff = train_loss - val_loss
            ax3.plot(loss_diff, 'g-', label='Train - Val Loss')
            ax3.axhline(y=0, color='r', linestyle='--', alpha=0.5, label='No Overfitting')
            ax3.set_title('Loss Difference (Train - Validation)')
            ax3.set_xlabel('Epoch')
            ax3.set_ylabel('Loss Difference')
            ax3.legend()
            ax3.grid(True)

        # Accuracy difference
        if len(history.history['accuracy']) > 1:
            train_acc = np.array(history.history['accuracy'])
            val_acc = np.array(history.history['val_accuracy'])
            acc_diff = train_acc - val_acc
            ax4.plot(acc_diff, 'b-', label='Train - Val Accuracy')
            ax4.axhline(y=0, color='r', linestyle='--', alpha=0.5, label='No Overfitting')
            ax4.set_title('Accuracy Difference (Train - Validation)')
            ax4.set_xlabel('Epoch')
            ax4.set_ylabel('Accuracy Difference')
            ax4.legend()
            ax4.grid(True)

        plt.tight_layout()
        plot_path = output_dir / 'training_history.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"Saved training history plot to: {plot_path}")

    except Exception as e:
        print(f"Warning: Could not generate training history plot: {e}")


# =============================================================================








# =============================================================================
# PREDICTION WITH PRECEDENCE
# =============================================================================

def predict_with_precedence(
    model: Model, 
    image: np.ndarray,
    asian_hornet_threshold: float = Config.ASIAN_HORNET_THRESHOLD,
    other_insect_threshold: float = Config.OTHER_INSECT_THRESHOLD
) -> Tuple[int, str, np.ndarray]:
    """
    Make prediction with class precedence.
    
    Precedence order:
    1. Asian hornet (if probability > threshold)
    2. Other insect (if probability > threshold) 
    3. No insect (default)
    
    Args:
        model: Trained model
        image: Preprocessed input image
        asian_hornet_threshold: Threshold for asian hornet detection
        other_insect_threshold: Threshold for other insect detection
        
    Returns:
        Tuple of (class_index, label_string, probabilities)
    """
    # Ensure batch dimension
    if len(image.shape) == 3:
        image = np.expand_dims(image, axis=0)
    
    # Get predictions
    probs = model.predict(image, verbose=0)[0]
    
    # Apply precedence logic
    if probs[0] > asian_hornet_threshold:  # Asian hornet
        predicted_class = 0
    elif probs[1] > other_insect_threshold:  # Other insect
        predicted_class = 1
    else:  # No insect
        predicted_class = 2
    
    return predicted_class, Config.CLASS_LABELS[predicted_class], probs


# =============================================================================
# TENSORFLOW LITE MICRO CONVERSION
# =============================================================================

def convert_to_tflite_micro(model: Model, train_paths: List[str]):
    """
    Convert model to TensorFlow Lite Micro format.
    
    Args:
        model: Trained Keras model
        train_paths: Training image paths for representative dataset
    """
    print("\n" + "="*60)
    print("CONVERTING TO TENSORFLOW LITE MICRO")
    print("="*60)
    
    # Save the full Keras model first
    keras_model_path = Config.MODEL_DIR / 'hornet_classifier_full.keras'
    model.save(keras_model_path)
    print(f"Saved Keras model to: {keras_model_path}")
    
    # Create TFLite converter
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    
    # Basic TFLite conversion (float32)
    tflite_model_float = converter.convert()
    tflite_float_path = Config.MODEL_DIR / 'hornet_classifier_float32.tflite'
    with open(tflite_float_path, 'wb') as f:
        f.write(tflite_model_float)
    print(f"Saved float32 TFLite model to: {tflite_float_path}")
    print(f"  Size: {len(tflite_model_float) / 1024 / 1024:.2f} MB")
    
    # Create representative dataset generator for quantization
    def representative_dataset_gen():
        for img_path in train_paths[:100]:  # Use subset for calibration
            try:
                img = np.array(Image.open(img_path).convert('RGB'))
                img = np.array(Image.fromarray(img).resize(Config.INPUT_SIZE))
                img = keras.applications.efficientnet.preprocess_input(
                    img.astype(np.float32)
                )
                yield [np.expand_dims(img, axis=0)]
            except:
                continue
    
    # Quantized conversion for microcontrollers (int8)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset_gen
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    
    try:
        tflite_model_quant = converter.convert()
        tflite_quant_path = Config.MODEL_DIR / 'hornet_classifier_int8.tflite'
        with open(tflite_quant_path, 'wb') as f:
            f.write(tflite_model_quant)
        print(f"Saved int8 quantized TFLite model to: {tflite_quant_path}")
        print(f"  Size: {len(tflite_model_quant) / 1024 / 1024:.2f} MB")
    except Exception as e:
        print(f"Warning: Full int8 quantization failed: {e}")
        print("Falling back to dynamic range quantization...")
        
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_model_quant = converter.convert()
        tflite_quant_path = Config.MODEL_DIR / 'hornet_classifier_quantized.tflite'
        with open(tflite_quant_path, 'wb') as f:
            f.write(tflite_model_quant)
        print(f"Saved dynamically quantized TFLite model to: {tflite_quant_path}")
        print(f"  Size: {len(tflite_model_quant) / 1024 / 1024:.2f} MB")
    
    # Generate C header file for embedding in microcontroller code
    generate_c_header(tflite_model_quant, 'hornet_classifier_model')
    
    print("\nTFLite Micro conversion complete!")


def generate_c_header(tflite_model: bytes, model_name: str):
    """
    Generate a C header file for embedding the model in microcontroller code.
    
    Args:
        tflite_model: TFLite model bytes
        model_name: Name for the model array
    """
    header_path = Config.MODEL_DIR / f'{model_name}.h'
    
    with open(header_path, 'w') as f:
        f.write(f"// Auto-generated TFLite Micro model header\n")
        f.write(f"// Generated: {datetime.now().isoformat()}\n")
        f.write(f"// Model size: {len(tflite_model)} bytes\n\n")
        f.write(f"#ifndef {model_name.upper()}_H\n")
        f.write(f"#define {model_name.upper()}_H\n\n")
        f.write(f"const unsigned int {model_name}_len = {len(tflite_model)};\n")
        f.write(f"alignas(8) const unsigned char {model_name}[] = {{\n")
        
        # Write hex bytes
        for i, byte in enumerate(tflite_model):
            if i % 12 == 0:
                f.write("  ")
            f.write(f"0x{byte:02x}, ")
            if i % 12 == 11:
                f.write("\n")
        
        f.write("\n};\n\n")
        f.write(f"#endif // {model_name.upper()}_H\n")
    
    print(f"Generated C header file: {header_path}")


# =============================================================================
# MAIN TRAINING FUNCTION
# =============================================================================

def train():
    """Main training function."""
    print("\n" + "="*60)
    print("ASIAN HORNET CLASSIFIER TRAINING")
    print("="*60)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"\nConfiguration:")
    print(f"  Model: EfficientNetB5")
    print(f"  Input size: {Config.INPUT_SIZE[0]}x{Config.INPUT_SIZE[1]}")
    print(f"  Training data: {Config.TRAIN_DIR}")
    print(f"  Verification data: {Config.VERIFY_DIR}")
    
    # Setup
    setup_directories()
    tf.random.set_seed(42)
    np.random.seed(42)
    
    # Load data
    train_ds, verify_ds, class_weights, train_paths, verify_paths = load_dataset()
    
    # Build model
    model, gradcam_layer_name = build_model()
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=Config.INITIAL_LR),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Callbacks
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=Config.MIN_LR,
            verbose=1
        ),
        ModelCheckpoint(
            str(Config.MODEL_DIR / 'best_model.keras'),
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        )
    ]
    
    # Phase 1: Train with frozen base
    print("\n" + "="*60)
    print("PHASE 1: TRAINING WITH FROZEN BASE")
    print("="*60)
    
    history1 = model.fit(
        train_ds,
        validation_data=verify_ds,  # Using verify data for validation
        epochs=10,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1
    )
    
    # Phase 2: Fine-tune with unfrozen top layers
    print("\n" + "="*60)
    print("PHASE 2: FINE-TUNING")
    print("="*60)
    
    unfreeze_model(model, num_layers_to_unfreeze=30)
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=Config.INITIAL_LR / 10),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    history2 = model.fit(
        train_ds,
        validation_data=verify_ds,  # Using verify data for validation
        epochs=Config.EPOCHS,
        initial_epoch=len(history1.history['loss']),
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1
    )

    # Combine training histories for analysis
    combined_history = keras.callbacks.History()
    for key in history1.history.keys():
        combined_history.history[key] = history1.history[key] + history2.history.get(key, [])

    # Detect overfitting
    overfitting_detected = detect_overfitting(combined_history)

    # Plot training history
    plot_training_history(combined_history, Config.PLOTS_DIR)


    # Load best model for final operations
    best_model_path = Config.MODEL_DIR / 'best_model.keras'
    if best_model_path.exists():
        model = keras.models.load_model(best_model_path)
        print(f"\nLoaded best model from: {best_model_path}")
    
    # Final evaluation on verification data
    print("\n" + "="*60)
    print("FINAL EVALUATION ON VERIFICATION DATA")
    print("="*60)
    
    eval_results = model.evaluate(verify_ds, verbose=1)
    # model.evaluate returns [loss, accuracy] when metrics=['accuracy']
    verify_loss = float(eval_results[0]) if isinstance(eval_results, list) else float(eval_results)
    verify_acc = float(eval_results[1]) if isinstance(eval_results, list) and len(eval_results) > 1 else 0.0
    print(f"\nFinal verification results:")
    print(f"  Loss: {verify_loss:.4f}")
    print(f"  Accuracy: {verify_acc:.2%}")
    
    # Generate explainability images for both train and verify
    try:
        print("\n" + "="*60)
        print("INITIALIZING GRAD-CAM++")
        print("="*60)
        gradcam = GradCAMPlusPlus(model, layer_name='gradcam_target')
        generate_explainability_images(model, train_paths, verify_paths, gradcam)
    except Exception as e:
        import traceback
        print(f"\nERROR: Could not generate explainability images!")
        print(f"Exception: {e}")
        print("\nFull traceback:")
        traceback.print_exc()
        print("\nContinuing with TFLite conversion...")
    
    # Convert to TFLite Micro
    convert_to_tflite_micro(model, train_paths)
    
    # Save training config and results
    results = {
        'config': {
            'model': 'EfficientNetB5',
            'input_size': Config.INPUT_SIZE,
            'num_classes': Config.NUM_CLASSES,
            'batch_size': Config.BATCH_SIZE,
            'epochs_trained': len(history1.history['loss']) + len(history2.history.get('loss', [])),
            'class_names': Config.CLASS_NAMES,
            'class_labels': Config.CLASS_LABELS,
            'thresholds': {
                'asian_hornet': Config.ASIAN_HORNET_THRESHOLD,
                'other_insect': Config.OTHER_INSECT_THRESHOLD
            },
            'train_dir': str(Config.TRAIN_DIR),
            'verify_dir': str(Config.VERIFY_DIR)
        },
        'training_results': {
            'final_train_loss': float(history2.history.get('loss', history1.history['loss'])[-1]),
            'final_verify_loss': float(history2.history.get('val_loss', history1.history['val_loss'])[-1]),
            'final_train_accuracy': float(history2.history.get('accuracy', history1.history['accuracy'])[-1]),
            'final_verify_accuracy': float(history2.history.get('val_accuracy', history1.history['val_accuracy'])[-1]),
        },
        'final_evaluation': {
            'verify_loss': float(verify_loss),
            'verify_accuracy': float(verify_acc)
        },
        'data_stats': {
            'train_images': len(train_paths),
            'verify_images': len(verify_paths)
        }
    }
    
    results_path = Config.OUTPUT_DIR / 'training_results.json'
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved training results to: {results_path}")
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print("="*60)
    print(f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"\nOutput files:")
    print(f"  - Keras model: {Config.MODEL_DIR / 'best_model.keras'}")
    print(f"  - TFLite models: {Config.MODEL_DIR}")
    print(f"  - Explainability images: {Config.EXPLAINABILITY_DIR}")
    print(f"  - Training plots: {Config.PLOTS_DIR}")
    print(f"  - Results JSON: {results_path}")
    
    return model, results


# =============================================================================
# INFERENCE EXAMPLE
# =============================================================================

def inference_example():
    """Example of how to use the trained model for inference."""
    print("\n" + "="*60)
    print("INFERENCE EXAMPLE")
    print("="*60)
    
    example_code = '''
# Load and preprocess image
from PIL import Image
import numpy as np
import tensorflow as tf

# Load model
model = tf.keras.models.load_model('./output/models/best_model.keras')

def predict_image(model, image_path):
    # Load image
    img = Image.open(image_path).convert('RGB')
    img = img.resize((128, 128))  # Updated size for EfficientNetB5
    img = np.array(img)
    
    # Preprocess
    img = keras.applications.efficientnet.preprocess_input(img.astype(np.float32))
    img = np.expand_dims(img, axis=0)
    
    # Predict with precedence
    probs = model.predict(img)[0]
    
    # Apply precedence logic
    ASIAN_HORNET_THRESHOLD = 0.3
    OTHER_INSECT_THRESHOLD = 0.3
    
    if probs[0] > ASIAN_HORNET_THRESHOLD:
        result = "Asian hornet detected"
    elif probs[1] > OTHER_INSECT_THRESHOLD:
        result = "Other insect detected"
    else:
        result = "No insect detected"
    
    return result, probs

# Usage
result, probabilities = predict_image(model, "path/to/image.jpg")
print(f"Result: {result}")
print(f"Probabilities: Asian hornet={probabilities[0]:.2%}, Other={probabilities[1]:.2%}, None={probabilities[2]:.2%}")
'''
    print(example_code)


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    # Parse command line arguments
    args = parse_arguments()
    
    # Set configuration from arguments
    Config.TRAIN_DIR = Path(args.train)
    Config.VERIFY_DIR = Path(args.verify)
    Config.OUTPUT_DIR = Path(args.output)
    Config.MODEL_DIR = Config.OUTPUT_DIR / "models"
    Config.EXPLAINABILITY_DIR = Config.OUTPUT_DIR / "explainability"
    Config.PLOTS_DIR = Config.OUTPUT_DIR / "plots"
    
    # Run training
    model, results = train()
    inference_example()
