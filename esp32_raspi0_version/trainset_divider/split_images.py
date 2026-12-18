#!/usr/bin/env python3
"""
Script to split images from a source directory into train, validation, and test directories
based on specified percentages.
"""

import argparse
import os
import random
import shutil
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Split images into train, validation, and test sets."
    )
    parser.add_argument(
        "--source", required=True, help="Path to the source directory containing images"
    )
    parser.add_argument(
        "--traindir", required=True, help="Path to the training destination directory"
    )
    parser.add_argument(
        "--valdir", required=True, help="Path to the validation destination directory"
    )
    parser.add_argument(
        "--testdir", required=True, help="Path to the test destination directory"
    )
    parser.add_argument(
        "--trainperc",
        required=True,
        type=int,
        help="Percentage of images for training (0-100)",
    )
    parser.add_argument(
        "--valperc",
        required=True,
        type=int,
        help="Percentage of images for validation (0-100)",
    )
    parser.add_argument(
        "--testperc",
        required=True,
        type=int,
        help="Percentage of images for test (0-100)",
    )
    return parser.parse_args()


def validate_percentages(trainperc, valperc, testperc):
    """Validate that percentages are in range and sum to 100."""
    for name, value in [("trainperc", trainperc), ("valperc", valperc), ("testperc", testperc)]:
        if not 0 <= value <= 100:
            print(f"Error: {name} must be between 0 and 100, got {value}", file=sys.stderr)
            sys.exit(1)

    total = trainperc + valperc + testperc
    if total != 100:
        print(
            f"Error: Percentages must sum to 100, got {trainperc} + {valperc} + {testperc} = {total}",
            file=sys.stderr,
        )
        sys.exit(1)


def get_image_files(source_dir):
    """Get list of .jpg and .png files in the source directory (non-recursive)."""
    image_extensions = {".jpg", ".jpeg", ".png"}
    images = []

    for entry in os.scandir(source_dir):
        if entry.is_file():
            ext = Path(entry.name).suffix.lower()
            if ext in image_extensions:
                images.append(entry.path)

    return images


def split_images(images, trainperc, valperc, testperc):
    """Split images into train, val, and test sets based on percentages."""
    total = len(images)

    train_count = int(total * trainperc / 100)
    val_count = int(total * valperc / 100)
    # test_count gets the remainder to ensure all images are distributed
    test_count = total - train_count - val_count

    train_images = images[:train_count]
    val_images = images[train_count : train_count + val_count]
    test_images = images[train_count + val_count :]

    return train_images, val_images, test_images


def move_images(images, dest_dir, label):
    """Move images to the destination directory."""
    for img_path in images:
        filename = os.path.basename(img_path)
        dest_path = os.path.join(dest_dir, filename)
        shutil.move(img_path, dest_path)

    print(f"Moved {len(images)} images to {label} ({dest_dir})")


def main():
    args = parse_args()

    # Validate percentages
    validate_percentages(args.trainperc, args.valperc, args.testperc)

    # Check source directory exists
    if not os.path.isdir(args.source):
        print(f"Error: Source directory does not exist: {args.source}", file=sys.stderr)
        sys.exit(1)

    # Create destination directories if they don't exist
    for dir_path in [args.traindir, args.valdir, args.testdir]:
        os.makedirs(dir_path, exist_ok=True)

    # Get image files
    images = get_image_files(args.source)

    if not images:
        print(f"Warning: No .jpg or .png images found in {args.source}", file=sys.stderr)
        sys.exit(0)

    print(f"Found {len(images)} images in source directory")

    # Shuffle images randomly
    random.shuffle(images)

    # Split images
    train_images, val_images, test_images = split_images(
        images, args.trainperc, args.valperc, args.testperc
    )

    # Move images to destination directories
    move_images(train_images, args.traindir, "train")
    move_images(val_images, args.valdir, "validation")
    move_images(test_images, args.testdir, "test")

    print("Done!")


if __name__ == "__main__":
    main()
