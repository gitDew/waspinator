import argparse
import os
from PIL import Image
import logging

def main():
    parser = argparse.ArgumentParser(description='Convert images to JPEG')
    parser.add_argument('--input', required=True, help='Base path to search for images')
    args = parser.parse_args()

    base_path = args.input

    # Set up logging
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    # Supported image extensions (excluding JPEG)
    image_extensions = {'.png', '.bmp', '.tiff', '.tif', '.gif', '.webp', '.ico', '.ppm', '.pgm', '.pbm', '.pnm', '.jpe', '.jp2', '.j2k', '.jpf', '.jpx', '.j2c', '.fli', '.flc', '.emf', '.wmf', '.xbm', '.xpm'}

    for root, dirs, files in os.walk(base_path):
        for file in files:
            ext = os.path.splitext(file)[1].lower()
            if ext in image_extensions or ext == '.jpeg':
                filepath = os.path.join(root, file)
                logging.info(f"Found image file: {filepath}")
                try:
                    with Image.open(filepath) as img:
                        if img.format == 'JPEG':
                            if ext != '.jpg':
                                new_filepath = os.path.splitext(filepath)[0] + '.jpg'
                                logging.info(f"Renaming to .jpg: {filepath} -> {new_filepath}")
                                os.rename(filepath, new_filepath)
                        else:
                            # Convert to JPEG
                            new_filepath = os.path.splitext(filepath)[0] + '.jpg'
                            logging.info(f"Converting to JPEG: {filepath} -> {new_filepath}")
                            img.convert('RGB').save(new_filepath, 'JPEG')
                            # Delete original
                            os.remove(filepath)
                except Exception as e:
                    logging.error(f"Failed to convert {filepath}: {e}")

if __name__ == '__main__':
    main()