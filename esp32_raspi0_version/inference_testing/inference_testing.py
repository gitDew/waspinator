# Load and preprocess image
from PIL import Image
import numpy as np
import tensorflow as tf
import argparse
import os


def predict_image(model, image_path):
    # Load image
    img = Image.open(image_path).convert('RGB')
    img = img.resize((128, 128))
    img = np.array(img)
    
    # Preprocess (MobileNetV3 uses [-1, 1] range)
    img = (img.astype(np.float32) / 127.5) - 1.0
    img = np.expand_dims(img, axis=0)
    
    # Predict with precedence
    probs = model.predict(img, verbose=0)[0]
    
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


def get_image_paths(input_path):
    """
    Returns a list of image paths.
    If input_path is a .txt file, reads image paths from it (one per line).
    Otherwise, treats input_path as a single image path.
    """
    if input_path.endswith('.txt'):
        with open(input_path, 'r') as f:
            paths = [line.strip() for line in f if line.strip()]
        return paths
    else:
        return [input_path]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test image classification for Asian hornet detection")
    parser.add_argument("input", help="Path to an image file or a .txt file containing image paths (one per line)")
    parser.add_argument("--model", default="./best_model.keras", help="Path to the model file (default: ./best_model.keras)")
    args = parser.parse_args()

    # Load model
    model = tf.keras.models.load_model(args.model)

    # Get list of image paths
    image_paths = get_image_paths(args.input)
    
    print(f"Processing {len(image_paths)} image(s)...\n")
    
    # Run prediction for each image
    for image_path in image_paths:
        if not os.path.exists(image_path):
            print(f"[ERROR] File not found: {image_path}")
            print("-" * 50)
            continue
            
        result, probabilities = predict_image(model, image_path)
        print(f"Image: {image_path}")
        print(f"Result: {result}")
        print(f"Probabilities: Asian hornet={probabilities[0]:.2%}, Other={probabilities[1]:.2%}, None={probabilities[2]:.2%}")
        print("-" * 50)

