#!/usr/bin/env python3
"""
Vespa Velutina Binary Classifier Training Script - Kaggle Version

Adapted for Kaggle notebook environment with dataset structure:
/kaggle/input/6k-velutina-dataset/{train,val}/images/{apis_mellifera,other,vespa_crabro,vespa_velutina,vespula}

Class mapping:
- vespa_velutina folder -> class 0 (velutina)
- All other folders (apis_mellifera, other, vespa_crabro, vespula) -> class 1 (other)

PURPOSE-BUILT LIGHTWEIGHT CNN for binary insect classification.
Designed specifically for:
- 128x128 RGB images
- Single insect on homogeneous background
- Binary classification (velutina vs other)
- ESP32 deployment with 4MB PSRAM (target: <500KB int8)

Key Design Decisions:
1. Simple 5-layer CNN instead of MobileNetV3 (overkill for this task)
2. ~100-300K parameters vs 1.5M+ (much less prone to overfitting)
3. Strong regularization: BatchNorm + Dropout + L2
4. Built-in overfitting detection with automatic early stopping
5. Designed for int8 quantization from the start

Target: ESP32-compatible TFLite model (< 500KB int8)
"""

import os
import sys
import json
import warnings
from pathlib import Path
from datetime import datetime
from typing import Tuple, Dict, List, Optional
from collections import Counter

import shutil
import numpy as np
import tensorflow as tf
import keras
from keras import layers, Model
from keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, Callback, LearningRateScheduler
)
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
from PIL import Image

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'


# =============================================================================
# KAGGLE-SPECIFIC PATHS
# =============================================================================

# Kaggle dataset structure
KAGGLE_INPUT_DIR = Path("/kaggle/input/6k-velutina-dataset")
KAGGLE_TRAIN_DIR = KAGGLE_INPUT_DIR / "train" / "images"
KAGGLE_VAL_DIR = KAGGLE_INPUT_DIR / "val" / "images"

# Folder that contains velutina images
VELUTINA_FOLDER_NAME = "vespa_velutina"

# All other folders are treated as "other" class
OTHER_FOLDER_NAMES = ["apis_mellifera", "other", "vespa_crabro", "vespula"]

# Kaggle output directory (writable)
KAGGLE_OUTPUT_DIR = Path("/kaggle/working/output_v3")


# =============================================================================
# CUDA/GPU CONFIGURATION
# =============================================================================

def setup_gpu():
    """Configure GPU/CUDA settings for training."""
    print("\n" + "="*60)
    print("GPU CONFIGURATION")
    print("="*60)
    
    gpus = tf.config.list_physical_devices('GPU')
    
    if gpus:
        print(f"Found {len(gpus)} GPU(s):")
        for i, gpu in enumerate(gpus):
            print(f"  [{i}] {gpu.name}")
        
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print("  Memory growth enabled for all GPUs")
            
            if tf.test.is_built_with_cuda():
                print(f"  TensorFlow built with CUDA: Yes")
            else:
                print(f"  TensorFlow built with CUDA: No")
            
            print(f"  Using GPU for training")
            return True
            
        except RuntimeError as e:
            print(f"  GPU configuration error: {e}")
            return False
    else:
        print("No GPU found. Training will use CPU.")
        return False


# =============================================================================
# CONFIGURATION
# =============================================================================

class Config:
    """Training configuration - Lightweight CNN V3 for Kaggle."""
    
    # Data paths - Kaggle structure
    TRAIN_IMAGES_DIR: Path = KAGGLE_TRAIN_DIR
    VAL_IMAGES_DIR: Path = KAGGLE_VAL_DIR
    
    # Output paths - Kaggle working directory
    OUTPUT_DIR = KAGGLE_OUTPUT_DIR
    MODEL_DIR = OUTPUT_DIR / "models"
    EXPLAINABILITY_DIR = OUTPUT_DIR / "explainability"
    PLOTS_DIR = OUTPUT_DIR / "plots"
    
    # Model parameters - 128x128 for ESP32 compatibility
    INPUT_SIZE = (128, 128)
    INPUT_SHAPE = (128, 128, 3)
    NUM_CLASSES = 2
    
    # Training parameters - optimized for lightweight CNN
    BATCH_SIZE = 64  # Larger batch for more stable gradients
    EPOCHS = 50  # More epochs, rely on early stopping
    INITIAL_LR = 1e-3  # Higher LR for training from scratch
    MIN_LR = 1e-6
    
    # Regularization
    DROPOUT_RATE = 0.5
    L2_REG = 1e-4  # Moderate L2, model is already small
    LABEL_SMOOTHING = 0.1
    
    # Focal loss parameters (helps with hard examples)
    FOCAL_ALPHA = 0.25  # Balance factor
    FOCAL_GAMMA = 2.0   # Focusing parameter
    
    # Overfitting detection thresholds
    OVERFIT_GAP_WARNING = 0.05   # Warn if train_acc - val_acc > 5%
    OVERFIT_GAP_CRITICAL = 0.15  # Stop if train_acc - val_acc > 15%
    
    # Detection threshold
    VELUTINA_THRESHOLD = 0.5
    
    # Class configuration
    CLASS_NAMES = ["velutina", "other"]
    CLASS_LABELS = {
        0: "Vespa velutina detected",
        1: "Other insect detected"
    }
    
    # Explainability
    EXPLAINABILITY_FREQUENCY = 100
    
    # ESP32 constraints
    MAX_MODEL_SIZE_KB = 500  # Target max size for int8 model


def setup_directories():
    """Create output directories in Kaggle working directory."""
    Config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    Config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    Config.EXPLAINABILITY_DIR.mkdir(parents=True, exist_ok=True)
    Config.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    
    for split in ['train', 'val']:
        for class_name in Config.CLASS_NAMES:
            (Config.EXPLAINABILITY_DIR / split / class_name).mkdir(parents=True, exist_ok=True)


# =============================================================================
# FOCAL LOSS IMPLEMENTATION
# =============================================================================

class SparseCategoricalFocalLoss(keras.losses.Loss):
    """
    Focal Loss for multi-class classification with integer labels.
    
    Focal loss helps with hard examples by down-weighting easy examples.
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """
    
    def __init__(
        self, 
        gamma: float = 2.0, 
        alpha: float = 0.25,
        label_smoothing: float = 0.0,
        from_logits: bool = False,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.gamma = gamma
        self.alpha = alpha
        self.label_smoothing = label_smoothing
        self.from_logits = from_logits
    
    def call(self, y_true, y_pred):
        # Convert sparse labels to one-hot
        y_true = tf.cast(y_true, tf.int32)
        y_true = tf.squeeze(y_true)  # Remove extra dimensions
        num_classes = tf.shape(y_pred)[-1]
        y_true_one_hot = tf.one_hot(y_true, num_classes)
        
        # Apply label smoothing
        if self.label_smoothing > 0:
            y_true_one_hot = y_true_one_hot * (1 - self.label_smoothing) + \
                           self.label_smoothing / tf.cast(num_classes, tf.float32)
        
        # Convert logits to probabilities if needed
        if self.from_logits:
            y_pred = tf.nn.softmax(y_pred)
        
        # Clip predictions to prevent log(0)
        y_pred = tf.clip_by_value(y_pred, keras.backend.epsilon(), 1 - keras.backend.epsilon())
        
        # Calculate focal loss
        cross_entropy = -y_true_one_hot * tf.math.log(y_pred)
        
        # Focal weight: (1 - p_t)^gamma
        p_t = tf.reduce_sum(y_true_one_hot * y_pred, axis=-1, keepdims=True)
        focal_weight = tf.pow(1 - p_t, self.gamma)
        
        # Alpha weighting
        alpha_weight = y_true_one_hot * self.alpha + (1 - y_true_one_hot) * (1 - self.alpha)
        
        # Combined focal loss
        focal_loss = alpha_weight * focal_weight * cross_entropy
        
        return tf.reduce_mean(tf.reduce_sum(focal_loss, axis=-1))
    
    def get_config(self):
        config = super().get_config()
        config.update({
            "gamma": self.gamma,
            "alpha": self.alpha,
            "label_smoothing": self.label_smoothing,
            "from_logits": self.from_logits
        })
        return config


# =============================================================================
# KAGGLE-SPECIFIC DATA LOADING
# =============================================================================

def load_images_from_kaggle_folders(
    base_dir: Path, 
    folder_names: List[str],
    class_label: int,
    dataset_name: str
) -> Tuple[List[str], List[int], int]:
    """
    Load image paths from multiple Kaggle folders.
    
    Supports PNG, JPG, JPEG images.
    
    Args:
        base_dir: Base directory containing class folders (e.g., /kaggle/input/.../train/images)
        folder_names: List of folder names to load from
        class_label: Class label to assign (0 for velutina, 1 for other)
        dataset_name: Name for logging
    
    Returns:
        Tuple of (image_paths, labels, count)
    """
    print(f"\nLoading {dataset_name} data from: {base_dir}")
    
    image_paths = []
    labels = []
    
    for folder_name in folder_names:
        folder_path = base_dir / folder_name
        
        if not folder_path.exists():
            print(f"  WARNING: Folder not found: {folder_path}")
            continue
        
        # Support multiple image formats
        folder_images = []
        for ext in ['*.png', '*.PNG', '*.jpg', '*.JPG', '*.jpeg', '*.JPEG']:
            folder_images.extend(folder_path.glob(ext))
        
        print(f"  {folder_name}: {len(folder_images)} images")
        
        for img_path in folder_images:
            image_paths.append(str(img_path))
            labels.append(class_label)
    
    class_name = Config.CLASS_NAMES[class_label]
    print(f"  Total loaded for class '{class_name}': {len(image_paths)} images")
    
    return image_paths, labels, len(image_paths)


def load_dataset() -> Tuple[tf.data.Dataset, tf.data.Dataset, Dict[int, float], 
                           List[str], List[str], List[int], List[int]]:
    """
    Load training and validation datasets from Kaggle folder structure.
    
    Kaggle structure:
    /kaggle/input/6k-velutina-dataset/{train,val}/images/{apis_mellifera,other,vespa_crabro,vespa_velutina,vespula}
    
    - vespa_velutina -> class 0 (velutina)
    - apis_mellifera, other, vespa_crabro, vespula -> class 1 (other)
    """
    print("\n" + "="*60)
    print("LOADING KAGGLE DATASETS")
    print("="*60)
    print(f"Dataset path: {KAGGLE_INPUT_DIR}")
    print(f"Train images: {KAGGLE_TRAIN_DIR}")
    print(f"Val images:   {KAGGLE_VAL_DIR}")
    
    # Load velutina training data (class 0)
    velutina_train_paths, velutina_train_labels, velutina_train_count = load_images_from_kaggle_folders(
        KAGGLE_TRAIN_DIR, 
        [VELUTINA_FOLDER_NAME], 
        class_label=0, 
        dataset_name="velutina training"
    )
    
    # Load other insects training data (class 1)
    other_train_paths, other_train_labels, other_train_count = load_images_from_kaggle_folders(
        KAGGLE_TRAIN_DIR, 
        OTHER_FOLDER_NAMES, 
        class_label=1, 
        dataset_name="other insects training"
    )
    
    train_paths = velutina_train_paths + other_train_paths
    train_labels = velutina_train_labels + other_train_labels
    
    # Load velutina validation data (class 0)
    velutina_val_paths, velutina_val_labels, velutina_val_count = load_images_from_kaggle_folders(
        KAGGLE_VAL_DIR, 
        [VELUTINA_FOLDER_NAME], 
        class_label=0, 
        dataset_name="velutina validation"
    )
    
    # Load other insects validation data (class 1)
    other_val_paths, other_val_labels, other_val_count = load_images_from_kaggle_folders(
        KAGGLE_VAL_DIR, 
        OTHER_FOLDER_NAMES, 
        class_label=1, 
        dataset_name="other insects validation"
    )
    
    val_paths = velutina_val_paths + other_val_paths
    val_labels = velutina_val_labels + other_val_labels
    
    print(f"\n  Training data summary:")
    print(f"    Velutina: {velutina_train_count} images")
    print(f"    Other:    {other_train_count} images")
    print(f"    Total:    {len(train_paths)} images")
    print(f"    Ratio:    {velutina_train_count/max(other_train_count,1):.2f}:1")
    
    print(f"\n  Validation data summary:")
    print(f"    Velutina: {velutina_val_count} images")
    print(f"    Other:    {other_val_count} images")
    print(f"    Total:    {len(val_paths)} images")
    
    if len(train_paths) == 0 or len(val_paths) == 0:
        raise ValueError("No images found! Check that the Kaggle dataset is mounted correctly.")
    
    # Verify no overlap
    train_set = set(Path(p).resolve() for p in train_paths)
    val_set = set(Path(p).resolve() for p in val_paths)
    overlap = train_set & val_set
    
    if overlap:
        raise ValueError(f"Found {len(overlap)} overlapping files!")
    
    print(f"\n  Data integrity check: PASSED")
    
    # Compute class weights
    train_labels_array = np.array(train_labels)
    class_weights_array = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(train_labels_array),
        y=train_labels_array
    )
    class_weights = {i: w for i, w in enumerate(class_weights_array)}
    
    print(f"\nClass weights:")
    for class_idx, weight in class_weights.items():
        print(f"  {Config.CLASS_NAMES[class_idx]}: {weight:.4f}")
    
    # Create datasets
    train_ds = create_dataset(train_paths, train_labels, augment=True, shuffle=True)
    val_ds = create_dataset(val_paths, val_labels, augment=False, shuffle=False)
    
    print(f"\n  Training batches: {train_ds.cardinality().numpy()}")
    print(f"  Validation batches: {val_ds.cardinality().numpy()}")
    
    return train_ds, val_ds, class_weights, train_paths, val_paths, train_labels, val_labels


def load_and_preprocess_image(path: str, label: int) -> Tuple[tf.Tensor, int]:
    """Load and preprocess a single image."""
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, Config.INPUT_SIZE)
    img = tf.cast(img, tf.float32)
    img = (img / 127.5) - 1.0
    return img, label


def augment_image(image: tf.Tensor, label: int) -> Tuple[tf.Tensor, int]:
    """Apply data augmentation."""
    # Standard augmentations
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)
    image = tf.image.random_brightness(image, max_delta=0.2)
    image = tf.image.random_contrast(image, lower=0.8, upper=1.2)
    image = tf.image.random_saturation(image, lower=0.8, upper=1.2)
    image = tf.image.random_hue(image, max_delta=0.05)
    
    # Random rotation
    if tf.random.uniform([]) > 0.5:
        image = tf.image.rot90(image, k=tf.random.uniform([], 0, 4, dtype=tf.int32))
    
    image = tf.clip_by_value(image, -1.0, 1.0)
    return image, label


def create_dataset(
    paths: List[str], 
    labels: List[int], 
    augment: bool = False,
    shuffle: bool = False
) -> tf.data.Dataset:
    """Create a tf.data.Dataset."""
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(load_and_preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
    
    if augment:
        ds = ds.map(augment_image, num_parallel_calls=tf.data.AUTOTUNE)
    
    if shuffle:
        ds = ds.shuffle(buffer_size=2000)
    
    ds = ds.batch(Config.BATCH_SIZE)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    
    return ds


# =============================================================================
# LIGHTWEIGHT CNN FOR BINARY INSECT CLASSIFICATION
# =============================================================================

def conv_block(x, filters: int, kernel_size: int = 3, stride: int = 1, name: str = ''):
    """
    Standard convolution block: Conv2D -> BatchNorm -> ReLU
    """
    x = layers.Conv2D(
        filters, kernel_size,
        strides=stride,
        padding='same',
        use_bias=False,
        kernel_regularizer=keras.regularizers.l2(Config.L2_REG),
        name=f'{name}_conv'
    )(x)
    x = layers.BatchNormalization(name=f'{name}_bn')(x)
    x = layers.ReLU(name=f'{name}_relu')(x)
    return x


def build_lightweight_cnn(input_shape: Tuple[int, int, int]) -> Model:
    """
    Build a lightweight CNN optimized for binary insect classification.
    
    Architecture:
        Input: 128x128x3
        -> Conv Block 1: 32 filters, stride 2 -> 64x64x32
        -> Conv Block 2: 64 filters, stride 2 -> 32x32x64
        -> Conv Block 3: 128 filters, stride 2 -> 16x16x128
        -> Conv Block 4: 128 filters, stride 2 -> 8x8x128
        -> Conv Block 5: 256 filters, stride 2 -> 4x4x256 (gradcam_target)
        -> GlobalAveragePooling -> 256
        -> Dropout(0.5)
        -> Dense 64, ReLU
        -> Dropout(0.3)
        -> Dense 2, Softmax
    
    Estimated parameters: ~250K
    Estimated int8 size: ~250KB
    """
    inputs = keras.Input(shape=input_shape, name='input_image')
    
    # Block 1: 128x128x3 -> 64x64x32
    x = conv_block(inputs, filters=32, kernel_size=3, stride=2, name='block1')
    
    # Block 2: 64x64x32 -> 32x32x64
    x = conv_block(x, filters=64, kernel_size=3, stride=2, name='block2')
    
    # Block 3: 32x32x64 -> 16x16x128
    x = conv_block(x, filters=128, kernel_size=3, stride=2, name='block3')
    
    # Block 4: 16x16x128 -> 8x8x128
    x = conv_block(x, filters=128, kernel_size=3, stride=2, name='block4')
    
    # Block 5: 8x8x128 -> 4x4x256 (this is the gradcam target)
    x = conv_block(x, filters=256, kernel_size=3, stride=2, name='block5_gradcam_target')
    
    # Global pooling to flatten spatial dimensions
    x = layers.GlobalAveragePooling2D(name='global_avg_pool')(x)
    
    # Classification head with strong regularization
    x = layers.Dropout(Config.DROPOUT_RATE, name='dropout1')(x)
    
    x = layers.Dense(
        64,
        activation='relu',
        kernel_regularizer=keras.regularizers.l2(Config.L2_REG),
        name='dense_hidden'
    )(x)
    
    x = layers.Dropout(0.3, name='dropout2')(x)
    
    outputs = layers.Dense(
        Config.NUM_CLASSES,
        activation='softmax',
        kernel_regularizer=keras.regularizers.l2(Config.L2_REG),
        name='predictions'
    )(x)
    
    model = Model(inputs, outputs, name='insect_classifier_lightweight')
    return model


def estimate_model_size(model: Model) -> Dict[str, float]:
    """Estimate model size for different quantization levels."""
    total_params = model.count_params()
    
    float32_size_kb = (total_params * 4) / 1024
    float16_size_kb = (total_params * 2) / 1024
    int8_size_kb = (total_params * 1.1) / 1024
    
    return {
        'float32_kb': float32_size_kb,
        'float16_kb': float16_size_kb,
        'int8_kb': int8_size_kb,
        'total_params': total_params
    }


# =============================================================================
# MODEL BUILDING
# =============================================================================

def build_model() -> Tuple[Model, str]:
    """Build lightweight CNN for binary insect classification."""
    print("\n" + "="*60)
    print("BUILDING MODEL (Kaggle - Lightweight CNN)")
    print("="*60)
    
    model = build_lightweight_cnn(Config.INPUT_SHAPE)
    
    sizes = estimate_model_size(model)
    
    print(f"\nModel Architecture: Lightweight CNN")
    print(f"  Input shape: {Config.INPUT_SHAPE}")
    print(f"  Output classes: {Config.NUM_CLASSES}")
    print(f"  Total parameters: {sizes['total_params']:,}")
    print(f"\nEstimated model sizes:")
    print(f"  Float32: {sizes['float32_kb']:.1f} KB")
    print(f"  Float16: {sizes['float16_kb']:.1f} KB")
    print(f"  Int8:    {sizes['int8_kb']:.1f} KB")
    
    if sizes['int8_kb'] <= Config.MAX_MODEL_SIZE_KB:
        print(f"\n  ESP32 Compatible: YES (target: <{Config.MAX_MODEL_SIZE_KB} KB)")
    else:
        print(f"\n  WARNING: Model may be too large for ESP32!")
    
    print(f"\nRegularization:")
    print(f"  Dropout rate: {Config.DROPOUT_RATE}")
    print(f"  L2 regularization: {Config.L2_REG}")
    print(f"  Label smoothing: {Config.LABEL_SMOOTHING}")
    
    gradcam_layer_name = 'block5_gradcam_target_conv'
    
    return model, gradcam_layer_name


# =============================================================================
# OVERFITTING DETECTION AND DIAGNOSTIC CALLBACKS
# =============================================================================

class OverfittingDetector(Callback):
    """Early detection and prevention of overfitting."""
    
    def __init__(self, 
                 warning_threshold: float = 0.05,
                 critical_threshold: float = 0.15,
                 patience: int = 5):
        super().__init__()
        self.warning_threshold = warning_threshold
        self.critical_threshold = critical_threshold
        self.patience = patience
        self.critical_count = 0
        self.history = []
    
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        
        train_acc = logs.get('accuracy', 0)
        val_acc = logs.get('val_accuracy', 0)
        train_loss = logs.get('loss', 0)
        val_loss = logs.get('val_loss', 0)
        
        gap = train_acc - val_acc
        loss_ratio = val_loss / (train_loss + 1e-10)
        
        self.history.append({
            'epoch': epoch,
            'train_acc': train_acc,
            'val_acc': val_acc,
            'gap': gap,
            'loss_ratio': loss_ratio
        })
        
        if gap < self.warning_threshold:
            status = "OK"
            status_icon = "[OK]"
        elif gap < self.critical_threshold:
            status = "WARNING"
            status_icon = "[WARN]"
        else:
            status = "CRITICAL"
            status_icon = "[CRIT]"
            self.critical_count += 1
        
        print(f"\n  [OVERFIT CHECK] Epoch {epoch + 1}: {status_icon} {status}")
        print(f"    Train acc: {train_acc:.2%} | Val acc: {val_acc:.2%}")
        print(f"    Generalization gap: {gap:.2%} (warn>{self.warning_threshold:.0%}, crit>{self.critical_threshold:.0%})")
        print(f"    Loss ratio (val/train): {loss_ratio:.2f} (>1.5 = overfitting)")
        
        if self.critical_count >= self.patience:
            print(f"\n  STOPPING: Critical overfitting detected for {self.patience} consecutive epochs!")
            self.model.stop_training = True


class DiagnosticCallback(Callback):
    """Callback to diagnose training issues early."""
    
    def __init__(self, val_ds, class_names):
        super().__init__()
        self.val_ds = val_ds
        self.class_names = class_names
        self.prediction_history = []
    
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        
        y_true = []
        y_pred = []
        y_prob = []
        
        for batch_x, batch_y in self.val_ds:
            preds = self.model.predict(batch_x, verbose=0)
            y_prob.extend(preds.tolist())
            y_pred.extend(np.argmax(preds, axis=1).tolist())
            y_true.extend(batch_y.numpy().tolist())
        
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        y_prob = np.array(y_prob)
        
        pred_counts = Counter(y_pred)
        total = len(y_pred)
        
        print(f"\n  [CLASS BALANCE] Epoch {epoch + 1}:")
        print(f"    Predictions: velutina={pred_counts.get(0, 0)} ({pred_counts.get(0, 0)/total*100:.1f}%), "
              f"other={pred_counts.get(1, 0)} ({pred_counts.get(1, 0)/total*100:.1f}%)")
        
        velutina_probs = y_prob[:, 0]
        print(f"    Velutina confidence: min={velutina_probs.min():.3f}, "
              f"max={velutina_probs.max():.3f}, mean={velutina_probs.mean():.3f}")
        
        for class_idx in range(len(self.class_names)):
            mask = y_true == class_idx
            if mask.sum() > 0:
                class_acc = (y_pred[mask] == class_idx).mean()
                print(f"    {self.class_names[class_idx]} accuracy: {class_acc:.2%}")
        
        if pred_counts.get(0, 0) == 0 or pred_counts.get(1, 0) == 0:
            print(f"    WARNING: Class collapse detected! Model predicting only one class.")
        
        self.prediction_history.append({
            'epoch': epoch,
            'pred_counts': dict(pred_counts),
            'mean_velutina_prob': float(velutina_probs.mean())
        })


class ConfidenceHistogramCallback(Callback):
    """Save confidence histograms periodically."""
    
    def __init__(self, val_ds, output_dir, frequency=5):
        super().__init__()
        self.val_ds = val_ds
        self.output_dir = Path(output_dir)
        self.frequency = frequency
    
    def on_epoch_end(self, epoch, logs=None):
        if (epoch + 1) % self.frequency != 0:
            return
        
        y_true = []
        y_prob = []
        
        for batch_x, batch_y in self.val_ds:
            preds = self.model.predict(batch_x, verbose=0)
            y_prob.extend(preds[:, 0].tolist())
            y_true.extend(batch_y.numpy().tolist())
        
        y_true = np.array(y_true)
        y_prob = np.array(y_prob)
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        velutina_probs = y_prob[y_true == 0]
        axes[0].hist(velutina_probs, bins=50, alpha=0.7, color='green')
        axes[0].axvline(x=0.5, color='red', linestyle='--', label='Threshold')
        axes[0].set_title(f'Epoch {epoch+1}: Velutina samples\n(should be >0.5)')
        axes[0].set_xlabel('P(velutina)')
        axes[0].set_ylabel('Count')
        axes[0].legend()
        
        other_probs = y_prob[y_true == 1]
        axes[1].hist(other_probs, bins=50, alpha=0.7, color='blue')
        axes[1].axvline(x=0.5, color='red', linestyle='--', label='Threshold')
        axes[1].set_title(f'Epoch {epoch+1}: Other samples\n(should be <0.5)')
        axes[1].set_xlabel('P(velutina)')
        axes[1].set_ylabel('Count')
        axes[1].legend()
        
        plt.tight_layout()
        plt.savefig(self.output_dir / f'confidence_histogram_epoch{epoch+1:02d}.png', dpi=150)
        plt.close()


# =============================================================================
# TRAINING HISTORY AND PLOTS
# =============================================================================

def plot_training_history(history: keras.callbacks.History, output_dir: Path):
    """Plot training history with additional diagnostics."""
    try:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        axes[0, 0].plot(history.history['loss'], label='Training Loss', linewidth=2)
        axes[0, 0].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
        axes[0, 0].set_title('Model Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
        axes[0, 1].plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
        axes[0, 1].axhline(y=0.5, color='red', linestyle='--', alpha=0.5, label='Random (50%)')
        axes[0, 1].set_title('Model Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        train_acc = np.array(history.history['accuracy'])
        val_acc = np.array(history.history['val_accuracy'])
        gap = train_acc - val_acc
        axes[1, 0].plot(gap, 'purple', linewidth=2)
        axes[1, 0].axhline(y=0, color='green', linestyle='--', alpha=0.5, label='No gap')
        axes[1, 0].axhline(y=0.1, color='orange', linestyle='--', alpha=0.5, label='Warning (10%)')
        axes[1, 0].axhline(y=0.2, color='red', linestyle='--', alpha=0.5, label='Severe (20%)')
        axes[1, 0].fill_between(range(len(gap)), 0, gap, alpha=0.3, color='purple')
        axes[1, 0].set_title('Generalization Gap (Train - Val Accuracy)')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Gap')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        if 'lr' in history.history:
            axes[1, 1].plot(history.history['lr'], 'green', linewidth=2)
            axes[1, 1].set_title('Learning Rate')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('LR')
            axes[1, 1].set_yscale('log')
            axes[1, 1].grid(True, alpha=0.3)
        else:
            train_loss = np.array(history.history['loss'])
            val_loss = np.array(history.history['val_loss'])
            ratio = val_loss / (train_loss + 1e-10)
            axes[1, 1].plot(ratio, 'orange', linewidth=2)
            axes[1, 1].axhline(y=1, color='green', linestyle='--', alpha=0.5, label='Equal')
            axes[1, 1].set_title('Val/Train Loss Ratio (lower=overfitting)')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Ratio')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_dir / 'training_history_kaggle.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved training history plot to: {output_dir / 'training_history_kaggle.png'}")
        
    except Exception as e:
        print(f"Warning: Could not generate plot: {e}")


def generate_confusion_matrix(model, val_ds, output_dir: Path):
    """Generate and save confusion matrix."""
    y_true = []
    y_pred = []
    
    for batch_x, batch_y in val_ds:
        preds = model.predict(batch_x, verbose=0)
        y_pred.extend(np.argmax(preds, axis=1).tolist())
        y_true.extend(batch_y.numpy().tolist())
    
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    
    ax.set(xticks=[0, 1], yticks=[0, 1],
           xticklabels=Config.CLASS_NAMES, yticklabels=Config.CLASS_NAMES,
           ylabel='True label', xlabel='Predicted label',
           title='Confusion Matrix')
    
    thresh = cm.max() / 2.
    for i in range(2):
        for j in range(2):
            ax.text(j, i, format(cm[i, j], 'd'),
                   ha="center", va="center",
                   color="white" if cm[i, j] > thresh else "black",
                   fontsize=14)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'confusion_matrix.png', dpi=150)
    plt.close()
    
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=Config.CLASS_NAMES))
    
    return cm


# =============================================================================
# GRAD-CAM++
# =============================================================================

class GradCAMPlusPlus:
    """Grad-CAM++ implementation."""
    
    def __init__(self, model: Model, layer_name: Optional[str] = None):
        self.model = model
        self.layer_name = layer_name or 'gradcam_target'
        
        try:
            self.target_layer = model.get_layer(self.layer_name)
        except ValueError:
            for layer in reversed(model.layers):
                if isinstance(layer, layers.Conv2D):
                    self.target_layer = layer
                    self.layer_name = layer.name
                    break
        
        self.grad_model = Model(
            inputs=model.inputs,
            outputs=[self.target_layer.output, model.output]
        )
    
    def compute_heatmap(self, image: np.ndarray, class_idx: Optional[int] = None) -> np.ndarray:
        if len(image.shape) == 3:
            image = np.expand_dims(image, axis=0)
        
        image_tensor = tf.cast(image, tf.float32)
        
        with tf.GradientTape() as tape:
            conv_outputs, predictions = self.grad_model(image_tensor)
            
            if class_idx is None:
                class_idx = int(tf.argmax(predictions[0]).numpy())
            
            class_output = predictions[:, class_idx]
        
        grads = tape.gradient(class_output, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        conv_outputs = conv_outputs[0]
        heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
        heatmap = tf.nn.relu(heatmap)
        heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-10)
        
        return heatmap.numpy()
    
    def overlay_heatmap(self, original_image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
        heatmap_resized = tf.image.resize(
            heatmap[..., np.newaxis], 
            original_image.shape[:2]
        ).numpy().squeeze()
        
        heatmap_colored = plt.cm.jet(heatmap_resized)[:, :, :3]
        heatmap_colored = (heatmap_colored * 255).astype(np.uint8)
        
        if original_image.max() <= 1.0:
            original_image = (original_image * 255).astype(np.uint8)
        
        overlaid = (alpha * heatmap_colored + (1 - alpha) * original_image).astype(np.uint8)
        return overlaid


def generate_explainability_images(model, train_paths, val_paths, train_labels, val_labels, gradcam):
    """Generate Grad-CAM++ images."""
    print("\n" + "="*60)
    print("GENERATING EXPLAINABILITY IMAGES")
    print("="*60)
    
    datasets = [("train", train_paths, train_labels), ("val", val_paths, val_labels)]
    
    for split_name, image_paths, labels in datasets:
        total = len(range(0, len(image_paths), Config.EXPLAINABILITY_FREQUENCY))
        print(f"\nProcessing {split_name}: {total} images...")
        
        success = 0
        for idx, (img_path, label) in enumerate(zip(image_paths, labels)):
            if idx % Config.EXPLAINABILITY_FREQUENCY != 0:
                continue
            
            try:
                original_img = np.array(Image.open(img_path).convert('RGB'))
                original_img = np.array(Image.fromarray(original_img).resize(Config.INPUT_SIZE))
                preprocessed = (original_img.astype(np.float32) / 127.5) - 1.0
                
                heatmap = gradcam.compute_heatmap(preprocessed)
                overlay = gradcam.overlay_heatmap(original_img, heatmap)
                
                class_name = Config.CLASS_NAMES[label]
                output_dir = Config.EXPLAINABILITY_DIR / split_name / class_name
                output_path = output_dir / Path(img_path).name
                
                Image.fromarray(overlay).save(output_path)
                success += 1
            except Exception as e:
                pass
        
        print(f"  Generated {success} images")


# =============================================================================
# TFLITE CONVERSION
# =============================================================================

def convert_to_tflite_micro(model: Model, train_paths: List[str]):
    """Convert to TFLite with int8 quantization."""
    print("\n" + "="*60)
    print("CONVERTING TO TENSORFLOW LITE MICRO")
    print("="*60)
    
    keras_model_path = Config.MODEL_DIR / 'hornet_classifier_kaggle.keras'
    model.save(keras_model_path)
    print(f"Saved Keras model: {keras_model_path}")
    
    # Float32 version
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_float = converter.convert()
    tflite_float_path = Config.MODEL_DIR / 'hornet_classifier_kaggle_float32.tflite'
    with open(tflite_float_path, 'wb') as f:
        f.write(tflite_float)
    print(f"Float32 TFLite: {len(tflite_float)/1024/1024:.2f} MB")
    
    # Int8 version
    def representative_dataset_gen():
        for img_path in train_paths[:200]:
            try:
                img = np.array(Image.open(img_path).convert('RGB'))
                img = np.array(Image.fromarray(img).resize(Config.INPUT_SIZE))
                img = (img.astype(np.float32) / 127.5) - 1.0
                yield [np.expand_dims(img, axis=0)]
            except:
                continue
    
    print("Performing int8 quantization...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset_gen
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    
    try:
        tflite_int8 = converter.convert()
        tflite_int8_path = Config.MODEL_DIR / 'hornet_classifier_kaggle_int8.tflite'
        with open(tflite_int8_path, 'wb') as f:
            f.write(tflite_int8)
        int8_size = len(tflite_int8) / 1024 / 1024
        print(f"Int8 TFLite: {int8_size:.2f} MB")
        
        if int8_size <= 4.0:
            print(f"SUCCESS: Model under 4MB target!")
        
        # Generate C header
        generate_c_header(tflite_int8, 'hornet_classifier_kaggle_model')
        
    except Exception as e:
        print(f"Int8 quantization failed: {e}")


def generate_c_header(tflite_model: bytes, model_name: str):
    """Generate C header for ESP32."""
    header_path = Config.MODEL_DIR / f'{model_name}.h'
    
    with open(header_path, 'w') as f:
        f.write(f"// Auto-generated TFLite Micro model - Kaggle Version\n")
        f.write(f"// Generated: {datetime.now().isoformat()}\n")
        f.write(f"// Size: {len(tflite_model)} bytes\n\n")
        f.write(f"#ifndef {model_name.upper()}_H\n")
        f.write(f"#define {model_name.upper()}_H\n\n")
        f.write(f"const unsigned int {model_name}_len = {len(tflite_model)};\n")
        f.write(f"alignas(8) const unsigned char {model_name}[] = {{\n")
        
        for i, byte in enumerate(tflite_model):
            if i % 12 == 0:
                f.write("  ")
            f.write(f"0x{byte:02x}, ")
            if i % 12 == 11:
                f.write("\n")
        
        f.write("\n};\n\n")
        f.write(f"#endif\n")
    
    print(f"Generated C header: {header_path}")


# =============================================================================
# MAIN TRAINING FUNCTION
# =============================================================================

def train(focal_gamma: float = 2.0):
    """
    Main training function - Kaggle Version.
    
    No command line arguments - uses predefined Kaggle paths.
    """
    print("\n" + "="*60)
    print("VESPA VELUTINA CLASSIFIER - KAGGLE VERSION")
    print("="*60)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    print(f"\nKaggle Dataset Configuration:")
    print(f"  Input path: {KAGGLE_INPUT_DIR}")
    print(f"  Train path: {KAGGLE_TRAIN_DIR}")
    print(f"  Val path:   {KAGGLE_VAL_DIR}")
    print(f"  Velutina folder: {VELUTINA_FOLDER_NAME}")
    print(f"  Other folders:   {OTHER_FOLDER_NAMES}")
    print(f"  Output path: {KAGGLE_OUTPUT_DIR}")
    
    print(f"\nModel Design:")
    print(f"  - Lightweight CNN (~250K params)")
    print(f"  - Training from scratch")
    print(f"  - Built-in overfitting detection")
    print(f"  - ESP32 optimized (<500KB int8)")
    
    print(f"\nTraining Configuration:")
    print(f"  - Focal loss (gamma={focal_gamma})")
    print(f"  - Dropout: {Config.DROPOUT_RATE}")
    print(f"  - L2 regularization: {Config.L2_REG}")
    print(f"  - Label smoothing: {Config.LABEL_SMOOTHING}")
    print(f"  - Batch size: {Config.BATCH_SIZE}")
    print(f"  - Initial LR: {Config.INITIAL_LR}")
    
    setup_gpu()
    setup_directories()
    tf.random.set_seed(42)
    np.random.seed(42)
    
    # Load data
    train_ds, val_ds, class_weights, train_paths, val_paths, train_labels, val_labels = load_dataset()
    
    # Build model
    model, gradcam_layer_name = build_model()
    
    # Compile with focal loss
    focal_loss = SparseCategoricalFocalLoss(
        gamma=focal_gamma,
        alpha=Config.FOCAL_ALPHA,
        label_smoothing=Config.LABEL_SMOOTHING
    )
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=Config.INITIAL_LR),
        loss=focal_loss,
        metrics=['accuracy']
    )
    
    # Callbacks
    callbacks = [
        OverfittingDetector(
            warning_threshold=Config.OVERFIT_GAP_WARNING,
            critical_threshold=Config.OVERFIT_GAP_CRITICAL,
            patience=5
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=4,
            min_lr=Config.MIN_LR,
            verbose=1
        ),
        ModelCheckpoint(
            str(Config.MODEL_DIR / 'best_model_kaggle.keras'),
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        DiagnosticCallback(val_ds, Config.CLASS_NAMES),
        ConfidenceHistogramCallback(val_ds, Config.PLOTS_DIR, frequency=5)
    ]
    
    # Training
    print("\n" + "="*60)
    print("TRAINING LIGHTWEIGHT CNN")
    print("="*60)
    
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=Config.EPOCHS,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1
    )
    
    # Load best model
    best_model_path = Config.MODEL_DIR / 'best_model_kaggle.keras'
    if best_model_path.exists():
        model = keras.models.load_model(best_model_path, custom_objects={
            'SparseCategoricalFocalLoss': SparseCategoricalFocalLoss
        })
        print(f"\nLoaded best model from: {best_model_path}")
    
    # Final evaluation
    print("\n" + "="*60)
    print("FINAL EVALUATION")
    print("="*60)
    
    eval_results = model.evaluate(val_ds, verbose=1)
    val_loss = float(eval_results[0])
    val_acc = float(eval_results[1])
    
    print(f"\nFinal validation:")
    print(f"  Loss: {val_loss:.4f}")
    print(f"  Accuracy: {val_acc:.2%}")
    
    final_train_acc = history.history['accuracy'][-1]
    final_gap = final_train_acc - val_acc
    print(f"\nOverfitting Assessment:")
    print(f"  Final train accuracy: {final_train_acc:.2%}")
    print(f"  Final val accuracy:   {val_acc:.2%}")
    print(f"  Generalization gap:   {final_gap:.2%}")
    if final_gap < 0.05:
        print(f"  Status: GOOD - Model generalizes well")
    elif final_gap < 0.15:
        print(f"  Status: ACCEPTABLE - Some overfitting but usable")
    else:
        print(f"  Status: WARNING - Significant overfitting detected")
    
    # Generate confusion matrix
    cm = generate_confusion_matrix(model, val_ds, Config.PLOTS_DIR)
    
    # Plot history
    plot_training_history(history, Config.PLOTS_DIR)
    
    # Explainability images
    try:
        gradcam = GradCAMPlusPlus(model, layer_name=gradcam_layer_name)
        generate_explainability_images(model, train_paths, val_paths, train_labels, val_labels, gradcam)
    except Exception as e:
        print(f"Could not generate explainability images: {e}")
    
    # Convert to TFLite
    convert_to_tflite_micro(model, train_paths)
    
    # Save results
    sizes = estimate_model_size(model)
    results = {
        'version': 'Kaggle',
        'kaggle_config': {
            'input_dir': str(KAGGLE_INPUT_DIR),
            'velutina_folder': VELUTINA_FOLDER_NAME,
            'other_folders': OTHER_FOLDER_NAMES
        },
        'config': {
            'model': 'Lightweight CNN',
            'input_size': Config.INPUT_SIZE,
            'focal_gamma': focal_gamma,
            'dropout': Config.DROPOUT_RATE,
            'l2_reg': Config.L2_REG,
            'label_smoothing': Config.LABEL_SMOOTHING,
            'batch_size': Config.BATCH_SIZE
        },
        'model_size': {
            'parameters': sizes['total_params'],
            'float32_kb': sizes['float32_kb'],
            'int8_kb_estimated': sizes['int8_kb']
        },
        'training_results': {
            'epochs_trained': len(history.history['loss']),
            'final_train_loss': float(history.history['loss'][-1]),
            'final_val_loss': float(history.history['val_loss'][-1]),
            'final_train_accuracy': float(history.history['accuracy'][-1]),
            'final_val_accuracy': float(history.history['val_accuracy'][-1]),
            'generalization_gap': final_gap
        },
        'final_evaluation': {
            'val_loss': val_loss,
            'val_accuracy': val_acc
        },
        'confusion_matrix': cm.tolist(),
        'data_stats': {
            'train_images': len(train_paths),
            'val_images': len(val_paths)
        },
        'overfitting_assessment': {
            'gap': final_gap,
            'status': 'good' if final_gap < 0.05 else ('acceptable' if final_gap < 0.15 else 'warning')
        }
    }
    
    results_path = Config.OUTPUT_DIR / 'training_results_kaggle.json'
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print("="*60)
    print(f"Output directory: {Config.OUTPUT_DIR}")
    print(f"Model parameters: {sizes['total_params']:,}")
    print(f"Estimated int8 size: {sizes['int8_kb']:.1f} KB")
    print(f"\nTo download models, look in: {Config.MODEL_DIR}")
    
    return model, results


# =============================================================================
# MAIN - KAGGLE VERSION (no command line arguments)
# =============================================================================

if __name__ == "__main__":
    # Direct execution for Kaggle notebooks
    # Simply run: python train_model_kaggle.py
    # Or in a Kaggle notebook cell: %run train_model_kaggle.py
    
    model, results = train(focal_gamma=2.0)
