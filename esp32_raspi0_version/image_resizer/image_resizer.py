"""
Image Resizer with AI Detection

Takes images from a source directory (including subdirectories), uses AI to detect
a specified object, and creates cropped/resized versions with the object centered.

Usage:
    python image_resizer.py --input <path> --size <WxH> --object <name>

Examples:
    python image_resizer.py --input images --size 128x128 --object "flower"
    python image_resizer.py --input photos --size 1280x800 --object "cat"

Required arguments:
    --input   Source directory containing images
    --size    Output dimensions in format WIDTHxHEIGHT (e.g., 128x128, 1280x800)
    --object  Name of the object to detect and center (e.g., "flower", "cat", "face")

Output:
    Images are saved to a directory named <input>_<size> (e.g., images_128x128)
    maintaining the original subfolder structure.
"""

import os
import re
import sys
import json
import asyncio
import base64
import random
from pathlib import Path
from typing import Tuple, Optional, List
from dataclasses import dataclass

import aiohttp
import aiofiles
from PIL import Image, ImageOps
from io import BytesIO
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Fix Windows console encoding
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')


@dataclass
class BoundingBox:
    """Represents a bounding box with x, y, width, height."""
    x: int
    y: int
    width: int
    height: int
    
    def to_dict(self) -> dict:
        return {"x": self.x, "y": self.y, "width": self.width, "height": self.height}
    
    @classmethod
    def from_dict(cls, data: dict) -> 'BoundingBox':
        return cls(
            x=int(data.get("x", 0)),
            y=int(data.get("y", 0)),
            width=int(data.get("width", 0)),
            height=int(data.get("height", 0))
        )


class AIDetector:
    """Uses AI to detect an object's bounding box in an image."""
    
    def __init__(
        self,
        object_name: str,
        concurrent_limit: int = 3,
        min_delay: float = 0.5,
        max_delay: float = 1.5
    ):
        """
        Initialize the AI detector.
        
        Args:
            object_name: Name of the object to detect (e.g., 'flower', 'cat', 'face')
            concurrent_limit: Maximum number of concurrent AI requests
            min_delay: Minimum delay between requests (seconds)
            max_delay: Maximum delay between requests (seconds)
        """
        self.object_name = object_name
        self.api_url = os.getenv('ai_url')
        self.model = os.getenv('model')
        self.api_key = os.getenv('api_key')
        
        # Rate limiting settings
        self.min_delay = min_delay
        self.max_delay = max_delay
        
        if not all([self.api_url, self.model, self.api_key]):
            raise ValueError("Missing AI configuration in .env file (ai_url, model, api_key)")
        
        # Semaphore to limit concurrent AI requests
        self.semaphore = asyncio.Semaphore(concurrent_limit)
    
    async def detect_object_bbox(
        self,
        session: aiohttp.ClientSession,
        image_bytes: bytes,
        image_size: Tuple[int, int]
    ) -> Optional[BoundingBox]:
        """
        Detect the bounding box of the target object in the image.
        
        Args:
            session: aiohttp session for making requests
            image_bytes: Raw bytes of the image
            image_size: Tuple of (width, height) of the image
            
        Returns:
            BoundingBox if detected, None otherwise
        """
        async with self.semaphore:
            # Add small random delay to avoid hitting rate limits
            await asyncio.sleep(random.uniform(self.min_delay, self.max_delay))
            
            try:
                # Convert image to base64
                base64_image = base64.b64encode(image_bytes).decode('utf-8')
                
                # Determine image type
                img = Image.open(BytesIO(image_bytes))
                img_format = img.format.lower() if img.format else 'jpeg'
                mime_type = f"image/{img_format}"
                if img_format == 'jpg':
                    mime_type = 'image/jpeg'
                
                width, height = image_size
                
                headers = {
                    "Content-Type": "application/json",
                    "api-key": self.api_key
                }
                
                prompt = f"""Analyze this image and detect the main "{self.object_name}" subject.

The image dimensions are {width}x{height} pixels.

Find the bounding box of the main {self.object_name} in the image. Return ONLY a JSON object with this exact format:
{{"x": <left_edge>, "y": <top_edge>, "width": <width>, "height": <height>}}

Where:
- x: horizontal position of the left edge of the bounding box (0 to {width-1})
- y: vertical position of the top edge of the bounding box (0 to {height-1})
- width: width of the bounding box in pixels
- height: height of the bounding box in pixels

The bounding box should tightly enclose the entire visible {self.object_name}

Return ONLY the JSON object, nothing else. If no {self.object_name} is clearly visible or detectable, return: {{"error": "no_object_detected"}}"""

                payload = {
                    "model": self.model,
                    "input": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "input_text",
                                    "text": prompt
                                },
                                {
                                    "type": "input_image",
                                    "image_url": f"data:{mime_type};base64,{base64_image}"
                                }
                            ]
                        }
                    ]
                }
                
                async with session.post(
                    self.api_url,
                    headers=headers,
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=60)
                ) as response:
                    if response.status == 429:
                        # Rate limited - wait and retry
                        await asyncio.sleep(random.uniform(5, 10))
                        return None
                    
                    if response.status != 200:
                        error_text = await response.text()
                        print(f"      ⚠️ API error: {response.status}")
                        return None
                    
                    result = await response.json()
                    
                    # Parse response - Azure OpenAI Responses API format
                    answer = ""
                    if "output" in result:
                        for item in result["output"]:
                            if item.get("type") == "message":
                                for content in item.get("content", []):
                                    if content.get("type") == "output_text":
                                        answer = content.get("text", "")
                                        break
                    
                    if not answer:
                        # Try alternative response formats
                        if "choices" in result:
                            answer = result.get("choices", [{}])[0].get("message", {}).get("content", "")
                        elif "content" in result:
                            answer = result.get("content", "")
                    
                    # Try to extract JSON from the response
                    answer = answer.strip()
                    
                    # Look for JSON object in the response
                    json_match = re.search(r'\{[^}]+\}', answer)
                    if json_match:
                        try:
                            bbox_data = json.loads(json_match.group(0))
                            
                            # Check if AI returned an error indicating no object detected
                            if "error" in bbox_data and bbox_data["error"] == "no_object_detected":
                                return None
                            
                            bbox = BoundingBox.from_dict(bbox_data)
                            
                            # Validate bounding box - if it's the full image, treat as no detection
                            if bbox.x == 0 and bbox.y == 0 and bbox.width == width and bbox.height == height:
                                return None
                            
                            # Validate bounding box
                            bbox.x = max(0, min(bbox.x, width - 1))
                            bbox.y = max(0, min(bbox.y, height - 1))
                            bbox.width = max(1, min(bbox.width, width - bbox.x))
                            bbox.height = max(1, min(bbox.height, height - bbox.y))
                            
                            return bbox
                        except (json.JSONDecodeError, ValueError, KeyError) as e:
                            print(f"      ⚠️ Failed to parse bounding box: {e}")
                            return None
                    
                    # If no JSON found, return None (will use center crop fallback)
                    return None
                    
            except asyncio.TimeoutError:
                print(f"      ⚠️ Timeout detecting object")
                return None
            except Exception as e:
                print(f"      ⚠️ Error detecting object: {e}")
                return None


class ImageResizer:
    """Resizes images with detected object centered."""
    
    def __init__(
        self,
        input_dir: str,
        output_dir: str,
        target_size: Tuple[int, int],
        object_name: str
    ):
        """
        Initialize the image resizer.
        
        Args:
            input_dir: Input directory containing images
            output_dir: Output directory for resized images
            target_size: Target output size as (width, height)
            object_name: Name of the object to detect and center
        """
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.target_size = target_size
        self.object_name = object_name
        
        self.session: Optional[aiohttp.ClientSession] = None
        self.detector = AIDetector(
            object_name=object_name,
            concurrent_limit=3,
            min_delay=0.5,
            max_delay=1.5
        )
        
        # Stats
        self.processed_count = 0
        self.skipped_count = 0
        self.no_detection_count = 0
        self.error_count = 0
        self.no_detection_log: List[Path] = []  # Track images with no detection
    
    def _get_all_images(self) -> List[Path]:
        """Get all image files recursively from input directory."""
        image_extensions = {'.jpg', '.jpeg', '.png', '.webp', '.gif', '.bmp'}
        images = []
        
        for ext in image_extensions:
            images.extend(self.input_dir.rglob(f'*{ext}'))
            images.extend(self.input_dir.rglob(f'*{ext.upper()}'))
        
        return sorted(images)
    
    def _get_relative_path(self, image_path: Path) -> Path:
        """Get relative path from input_dir to maintain folder structure."""
        try:
            return image_path.relative_to(self.input_dir)
        except ValueError:
            # If path is not relative, use just the filename
            return Path(image_path.name)
    
    def _center_and_resize(
        self,
        img: Image.Image,
        bbox: BoundingBox
    ) -> Image.Image:
        """
        Center the object and resize to target size.
        
        Strategy:
        1. Calculate a crop box of target aspect ratio centered on the object
        2. If the object is larger than the target size box, scale the crop to include
           the entire object, then scale down to target size
        3. If the object is smaller, crop tightly around it and scale up to target size
        4. If the crop box exceeds image bounds, shift it to stay within bounds
        
        Args:
            img: PIL Image object
            bbox: Bounding box of the detected object (required)
            
        Returns:
            Resized image with object centered at target_size dimensions
        """
        img_width, img_height = img.size
        target_width, target_height = self.target_size
        target_aspect = target_width / target_height
        
        # Calculate object center
        obj_center_x = bbox.x + bbox.width // 2
        obj_center_y = bbox.y + bbox.height // 2
        
        # Determine the crop size needed
        # We need to fit the entire object in the crop, maintaining target aspect ratio
        # Add small padding (5%) around the object for visual breathing room
        padding_factor = 1.1
        padded_obj_width = bbox.width * padding_factor
        padded_obj_height = bbox.height * padding_factor
        
        # Calculate crop dimensions that maintain target aspect ratio
        # and are large enough to contain the padded object
        if padded_obj_width / padded_obj_height > target_aspect:
            # Object is wider relative to target aspect - width is limiting
            crop_width = padded_obj_width
            crop_height = crop_width / target_aspect
        else:
            # Object is taller relative to target aspect - height is limiting
            crop_height = padded_obj_height
            crop_width = crop_height * target_aspect
        
        # Calculate initial crop position (centered on object)
        crop_x = obj_center_x - crop_width / 2
        crop_y = obj_center_y - crop_height / 2
        
        # Shift crop box to stay within image bounds
        if crop_x < 0:
            crop_x = 0
        elif crop_x + crop_width > img_width:
            crop_x = img_width - crop_width
        
        if crop_y < 0:
            crop_y = 0
        elif crop_y + crop_height > img_height:
            crop_y = img_height - crop_height
        
        # Handle case where crop is larger than image
        if crop_width > img_width:
            crop_x = 0
            crop_width = img_width
            # Recalculate height to maintain aspect ratio
            crop_height = crop_width / target_aspect
            crop_y = obj_center_y - crop_height / 2
            if crop_y < 0:
                crop_y = 0
            elif crop_y + crop_height > img_height:
                crop_y = img_height - crop_height
        
        if crop_height > img_height:
            crop_y = 0
            crop_height = img_height
            # Recalculate width to maintain aspect ratio
            crop_width = crop_height * target_aspect
            crop_x = obj_center_x - crop_width / 2
            if crop_x < 0:
                crop_x = 0
            elif crop_x + crop_width > img_width:
                crop_x = img_width - crop_width
        
        # Final bounds check and convert to integers
        crop_x = int(max(0, crop_x))
        crop_y = int(max(0, crop_y))
        crop_width = int(min(crop_width, img_width - crop_x))
        crop_height = int(min(crop_height, img_height - crop_y))
        
        crop_box = (crop_x, crop_y, crop_x + crop_width, crop_y + crop_height)
        
        # Crop the image
        cropped = img.crop(crop_box)
        
        # Resize to target size using high-quality resampling
        resized = cropped.resize(self.target_size, Image.Resampling.LANCZOS)
        
        return resized
    
    async def _process_image(self, image_path: Path, index: int, total: int) -> bool:
        """
        Process a single image: detect flower, resize, and save.
        
        Args:
            image_path: Path to the image file
            index: Current image index (1-based)
            total: Total number of images to process
        
        Returns:
            True if successful, False otherwise
        """
        try:
            # Get relative path for output
            rel_path = self._get_relative_path(image_path)
            output_path = self.output_dir / rel_path
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Calculate progress percentage
            percentage = (index / total) * 100
            
            # Skip if output already exists
            if output_path.exists():
                print(f"[{percentage:5.1f}%] ⏭️  Skipping (already exists): {rel_path}")
                return True
            
            # Log image name and progress
            print(f"[{percentage:5.1f}%] Processing: {rel_path}")
            
            # Load image
            with open(image_path, 'rb') as f:
                image_bytes = f.read()
            
            img = Image.open(BytesIO(image_bytes))
            img_width, img_height = img.size
            
            # Convert to RGB if necessary (for JPEG output)
            if img.mode in ('RGBA', 'LA', 'P'):
                # Create white background for transparent images
                background = Image.new('RGB', img.size, (255, 255, 255))
                if img.mode == 'P':
                    img = img.convert('RGBA')
                background.paste(img, mask=img.split()[-1] if img.mode in ('RGBA', 'LA') else None)
                img = background
            elif img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Detect object bounding box
            print(f"     🔍 Detecting {self.object_name}...")
            bbox = await self.detector.detect_object_bbox(
                self.session,
                image_bytes,
                (img_width, img_height)
            )
            
            if not bbox:
                # No object detected - skip this image
                print(f"     ❌ No {self.object_name} detected - skipping")
                self.no_detection_count += 1
                self.no_detection_log.append(image_path)
                return False
            
            print(f"     ✅ Detected bbox: x={bbox.x}, y={bbox.y}, w={bbox.width}, h={bbox.height}")
            
            # Center and resize
            resized_img = self._center_and_resize(img, bbox)
            
            # Save the resized image
            resized_img.save(output_path, 'JPEG', quality=95)
            
            print(f"     ✅ Saved: {rel_path}")
            self.processed_count += 1
            return True
            
        except Exception as e:
            print(f"     ❌ Error: {e}")
            self.error_count += 1
            return False
    
    async def process_all(self):
        """Process all images in the input directory."""
        print("=" * 70)
        print("🖼️  IMAGE RESIZER WITH AI DETECTION")
        print(f"   Creating {self.target_size[0]}x{self.target_size[1]} images with centered '{self.object_name}'")
        print("=" * 70)
        
        # Get all images first
        print(f"\n🔍 Searching for images in: {self.input_dir}")
        images = self._get_all_images()
        
        if not images:
            print(f"\n⚠️  No images found in {self.input_dir}")
            return
        
        total_images = len(images)
        print(f"\n📊 Found {total_images} images to process")
        print(f"📁 Input directory: {self.input_dir}")
        print(f"📁 Output directory: {self.output_dir}")
        print("\n" + "=" * 70)
        print("Starting processing...")
        print("=" * 70 + "\n")
        
        # Initialize HTTP session
        connector = aiohttp.TCPConnector(limit=10, ssl=False)
        self.session = aiohttp.ClientSession(connector=connector)
        
        try:
            # Process images in batches
            batch_size = 5  # Small batches to avoid overwhelming the API
            
            for i in range(0, len(images), batch_size):
                batch = images[i:i + batch_size]
                
                # Process batch concurrently
                tasks = [
                    self._process_image(img_path, i + j + 1, total_images) 
                    for j, img_path in enumerate(batch)
                ]
                results = await asyncio.gather(*tasks, return_exceptions=True)
                
                # Small delay between batches
                if i + batch_size < len(images):
                    delay = random.uniform(1, 2)
                    await asyncio.sleep(delay)
        
        finally:
            await self.session.close()
        
        # Final summary
        print("\n" + "=" * 70)
        print("🎉 PROCESSING COMPLETED!")
        print("=" * 70)
        print(f"\n📊 STATISTICS:")
        print(f"   Images processed:        {self.processed_count}")
        print(f"   No {self.object_name} detected:      {self.no_detection_count}")
        print(f"   Errors:                  {self.error_count}")
        
        # Log images with no detection
        if self.no_detection_log:
            print(f"\n⚠️  Images with no '{self.object_name}' detected ({len(self.no_detection_log)}):")
            for img_path in self.no_detection_log[:20]:  # Show first 20
                rel_path = self._get_relative_path(img_path)
                print(f"   • {rel_path}")
            if len(self.no_detection_log) > 20:
                print(f"   ... and {len(self.no_detection_log) - 20} more")
        
        print(f"\n📁 Output directory: {self.output_dir}")
        print("=" * 70)
    
    def run(self):
        """Run the complete processing pipeline."""
        asyncio.run(self.process_all())


def validate_size(size_str: str) -> Tuple[int, int]:
    """
    Validate and parse size string in format 'WIDTHxHEIGHT'.
    
    Args:
        size_str: Size string like '1280x800' or '128x128'
        
    Returns:
        Tuple of (width, height)
        
    Raises:
        argparse.ArgumentTypeError if format is invalid
    """
    import argparse
    
    pattern = r'^(\d+)x(\d+)$'
    match = re.match(pattern, size_str)
    
    if not match:
        raise argparse.ArgumentTypeError(
            f"Invalid size format: '{size_str}'. Expected format: WIDTHxHEIGHT (e.g., '1280x800' or '128x128')"
        )
    
    width = int(match.group(1))
    height = int(match.group(2))
    
    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError(
            f"Size dimensions must be positive integers. Got: {width}x{height}"
        )
    
    return (width, height)


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Resize images with AI-detected objects centered",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --input images --size 128x128 --object "flower"
  %(prog)s --input photos/animals --size 1280x800 --object "cat"
  %(prog)s --input ./dataset --size 96x96 --object "face"

The script will:
  1. Recursively scan --input directory for images
  2. Use AI to detect the specified --object in each image
  3. Crop around the object and resize to --size dimensions
  4. Save outputs to a directory named <input>_<size> (e.g., images_128x128)
"""
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input directory containing images (required)"
    )
    parser.add_argument(
        "--size",
        type=str,
        required=True,
        help="Output size in format WIDTHxHEIGHT, e.g., '1280x800' or '128x128' (required)"
    )
    parser.add_argument(
        "--object",
        type=str,
        required=True,
        help="Object to detect and center in images, e.g., 'flower', 'cat', 'face' (required)"
    )
    
    args = parser.parse_args()
    
    # Validate --size format
    try:
        target_size = validate_size(args.size)
    except argparse.ArgumentTypeError as e:
        parser.error(str(e))
    
    # Validate --input directory exists
    input_path = Path(args.input)
    if not input_path.exists():
        parser.error(f"Input directory does not exist: {args.input}")
    if not input_path.is_dir():
        parser.error(f"Input path is not a directory: {args.input}")
    
    # Generate output directory name: input_WxH
    input_name = input_path.name if input_path.name else "images"
    output_dir = f"{input_name}_{args.size}"
    
    resizer = ImageResizer(
        input_dir=args.input,
        output_dir=output_dir,
        target_size=target_size,
        object_name=args.object
    )
    resizer.run()


if __name__ == "__main__":
    main()
