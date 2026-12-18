#!/usr/bin/env python3
"""
Generate composite images by placing insect images on background images.
Multithreaded version using 5 parallel threads.
"""

import argparse
import logging
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

from PIL import Image


# Thread-safe counter for progress tracking
class ProgressCounter:
    def __init__(self, total):
        self.current = 0
        self.total = total
        self.lock = Lock()
    
    def increment(self):
        with self.lock:
            self.current += 1
            return self.current


def setup_logging():
    """Configure logging with timestamp and level."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Generate composite images with insects placed on backgrounds (multithreaded)'
    )
    parser.add_argument(
        '--backgrounds',
        required=True,
        help='Path to directory containing background PNG images'
    )
    parser.add_argument(
        '--insects',
        required=True,
        help='Path to directory containing insect PNG images (with transparent background)'
    )
    parser.add_argument(
        '--rounds',
        required=True,
        type=int,
        metavar='N',
        help='Number of rounds per background/insect combination (1-1000)'
    )
    parser.add_argument(
        '--output',
        required=True,
        help='Path to output directory for generated images'
    )
    parser.add_argument(
        '--threads',
        type=int,
        default=5,
        help='Number of parallel threads (default: 5)'
    )
    return parser.parse_args()


def validate_rounds(rounds, logger):
    """Validate that rounds is within acceptable range."""
    if rounds < 1 or rounds > 1000:
        logger.error(f"Rounds must be between 1 and 1000, got: {rounds}")
        sys.exit(1)


def get_png_files(directory):
    """Get all PNG files from a directory."""
    path = Path(directory)
    # Handle both lowercase and uppercase extensions
    files = list(path.glob('*.png')) + list(path.glob('*.PNG'))
    # Remove duplicates (in case filesystem is case-insensitive)
    return list(set(files))


def process_single_image(task):
    """
    Process a single background/insect/round combination.
    This function is designed to be run in a thread.
    """
    bg_path, insect_path, round_num, output_dir, progress_counter, logger = task
    
    bg_name = bg_path.stem
    insect_name = insect_path.stem
    
    # Load images (each thread loads its own copy)
    background = Image.open(bg_path).convert('RGBA')
    original_insect = Image.open(insect_path).convert('RGBA')
    
    bg_width, bg_height = background.size
    orig_width, orig_height = original_insect.size
    
    # Random rotation between 1-360 degrees
    angle = random.randint(1, 360)
    # expand=True ensures the entire rotated image fits without clipping
    rotated_insect = original_insect.rotate(
        angle,
        expand=True,
        resample=Image.BICUBIC
    )

    # Random scale between 65% and 90% of original insect image size
    # Resize AFTER rotation to ensure final size is relative to original
    scale = random.uniform(0.65, 0.90)
    new_width = int(orig_width * scale)
    new_height = int(orig_height * scale)

    # Resize rotated insect (preserve aspect ratio by scaling both dimensions equally)
    rotated_insect = rotated_insect.resize(
        (new_width, new_height),
        Image.LANCZOS
    )

    rot_width, rot_height = rotated_insect.size

    # Check if insect is larger than background
    if rot_width > bg_width or rot_height > bg_height:
        error_msg = (
            f"Insect '{insect_name}' after transformation "
            f"(size: {rot_width}x{rot_height}) is larger than "
            f"background '{bg_name}' ({bg_width}x{bg_height}). "
            f"Scale: {scale:.2f}, Rotation: {angle} degrees"
        )
        return False, error_msg

    # Calculate random position
    # Allow up to 10% of insect to be off-screen (90% must remain visible)
    margin_x = int(rot_width * 0.1)
    margin_y = int(rot_height * 0.1)

    min_x = -margin_x
    max_x = bg_width - rot_width + margin_x
    min_y = -margin_y
    max_y = bg_height - rot_height + margin_y

    # Ensure valid range (in case insect is close to background size)
    if min_x > max_x:
        min_x = max_x = (bg_width - rot_width) // 2
    if min_y > max_y:
        min_y = max_y = (bg_height - rot_height) // 2

    x = random.randint(min_x, max_x)
    y = random.randint(min_y, max_y)

    # Create composite image (copy background and paste insect on top)
    composite = background.copy()
    # Use rotated_insect as mask to handle transparency
    composite.paste(rotated_insect, (x, y), rotated_insect)

    # Keep as RGBA for PNG output to preserve quality
    final_image = composite

    # Generate output filename
    output_filename = f"{bg_name}_{insect_name}_round{round_num}.png"
    output_path = Path(output_dir) / output_filename

    # Save the image
    final_image.save(output_path, 'PNG')

    # Update and get progress
    current = progress_counter.increment()
    total = progress_counter.total
    
    return True, (current, total, bg_name, insect_name, round_num)


def generate_images(backgrounds_dir, insects_dir, rounds, output_dir, num_threads, logger):
    """Generate composite images for all background/insect combinations using multiple threads."""
    # Get all PNG files
    background_files = sorted(get_png_files(backgrounds_dir))
    insect_files = sorted(get_png_files(insects_dir))

    if not background_files:
        logger.error(f"No PNG files found in backgrounds directory: {backgrounds_dir}")
        sys.exit(1)

    if not insect_files:
        logger.error(f"No PNG files found in insects directory: {insects_dir}")
        sys.exit(1)

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    total_images = len(background_files) * len(insect_files) * rounds
    progress_counter = ProgressCounter(total_images)

    logger.info(f"Found {len(background_files)} background(s) and {len(insect_files)} insect(s)")
    logger.info(f"Will generate {total_images} images ({rounds} round(s) each)")
    logger.info(f"Using {num_threads} parallel threads")

    # Build list of all tasks
    tasks = []
    for bg_path in background_files:
        for insect_path in insect_files:
            for round_num in range(1, rounds + 1):
                tasks.append((bg_path, insect_path, round_num, output_dir, progress_counter, logger))

    # Process tasks using ThreadPoolExecutor
    completed_count = 0
    last_logged_percent = -10  # To log at 0%, 10%, 20%, etc.
    
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        # Submit all tasks
        future_to_task = {executor.submit(process_single_image, task): task for task in tasks}
        
        for future in as_completed(future_to_task):
            success, result = future.result()
            
            if not success:
                # result is an error message
                logger.error(result)
                sys.exit(1)
            
            # result is (current, total, bg_name, insect_name, round_num)
            current, total, bg_name, insect_name, round_num = result
            completed_count += 1
            
            # Log progress every 10%
            percent = int(100 * current / total)
            if percent >= last_logged_percent + 10:
                logger.info(
                    f"Progress: {current}/{total} ({percent}%) - "
                    f"Latest: {bg_name}_{insect_name}_round{round_num}.png"
                )
                last_logged_percent = (percent // 10) * 10

    logger.info(f"Successfully generated {total_images} images in '{output_dir}'")


def main():
    """Main entry point."""
    logger = setup_logging()
    args = parse_args()

    # Validate rounds parameter
    validate_rounds(args.rounds, logger)

    # Validate input directories exist
    if not os.path.isdir(args.backgrounds):
        logger.error(f"Backgrounds directory does not exist: {args.backgrounds}")
        sys.exit(1)

    if not os.path.isdir(args.insects):
        logger.error(f"Insects directory does not exist: {args.insects}")
        sys.exit(1)

    logger.info("=" * 60)
    logger.info("Starting image generation (multithreaded)")
    logger.info("=" * 60)
    logger.info(f"Backgrounds directory: {args.backgrounds}")
    logger.info(f"Insects directory: {args.insects}")
    logger.info(f"Rounds: {args.rounds}")
    logger.info(f"Output directory: {args.output}")
    logger.info(f"Threads: {args.threads}")
    logger.info("=" * 60)

    generate_images(
        args.backgrounds,
        args.insects,
        args.rounds,
        args.output,
        args.threads,
        logger
    )

    logger.info("=" * 60)
    logger.info("Image generation completed successfully")
    logger.info("=" * 60)


if __name__ == '__main__':
    main()
