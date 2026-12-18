"""
Insect Image Processor with AI Detection

Takes images from a source directory (including subdirectories), uses AI to:
1. Validate if exactly one insect is visible, sharp, complete, and viewed from top
2. Sort images into 'ok' and 'not_ok' folders

Usage:
    python image_preparer.py <path>

Examples:
    python image_preparer.py ./images
    python image_preparer.py /path/to/insect/photos

Output:
    - <parent_of_input>/ok/ - Images that meet all criteria (copied as-is)
    - <parent_of_input>/not_ok/ - Images that don't meet criteria (copied as-is)
    - <parent_of_input>/processing.log - Log file with processing results
"""

import os
import re
import sys
import json
import asyncio
import base64
import random
import shutil
import logging
from pathlib import Path
from typing import Tuple, Optional, List
from dataclasses import dataclass

import aiohttp
from PIL import Image
from io import BytesIO
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Number of images to process in parallel
PARALLEL_WORKERS = 5

# Fix Windows console encoding
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')


@dataclass
class ValidationResult:
    """Result of insect validation."""
    is_valid: bool
    reason: str


class AIInsectProcessor:
    """Uses AI to validate insects in images."""
    
    def __init__(
        self,
        concurrent_limit: int = 3,
        min_delay: float = 0.5,
        max_delay: float = 1.5
    ):
        """
        Initialize the AI processor.
        
        Args:
            concurrent_limit: Maximum number of concurrent AI requests
            min_delay: Minimum delay between requests (seconds)
            max_delay: Maximum delay between requests (seconds)
        """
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
    
    def _get_mime_type(self, image_bytes: bytes) -> str:
        """Determine MIME type from image bytes."""
        img = Image.open(BytesIO(image_bytes))
        img_format = img.format.lower() if img.format else 'jpeg'
        mime_type = f"image/{img_format}"
        if img_format == 'jpg':
            mime_type = 'image/jpeg'
        return mime_type
    
    async def _call_ai(
        self,
        session: aiohttp.ClientSession,
        prompt: str,
        image_bytes: bytes
    ) -> Optional[str]:
        """Make an AI API call with the given prompt and image."""
        try:
            base64_image = base64.b64encode(image_bytes).decode('utf-8')
            mime_type = self._get_mime_type(image_bytes)
            
            headers = {
                "Content-Type": "application/json",
                "api-key": self.api_key
            }
            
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
                timeout=aiohttp.ClientTimeout(total=120)
            ) as response:
                if response.status == 429:
                    await asyncio.sleep(random.uniform(5, 10))
                    return None
                
                if response.status != 200:
                    error_text = await response.text()
                    print(f"      API error: {response.status}")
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
                    if "choices" in result:
                        answer = result.get("choices", [{}])[0].get("message", {}).get("content", "")
                    elif "content" in result:
                        answer = result.get("content", "")
                
                return answer.strip()
                
        except asyncio.TimeoutError:
            print(f"      Timeout during AI call")
            return None
        except Exception as e:
            print(f"      Error during AI call: {e}")
            return None
    
    async def validate_insect(
        self,
        session: aiohttp.ClientSession,
        image_bytes: bytes,
        image_size: Tuple[int, int]
    ) -> ValidationResult:
        """
        Validate if the image meets all insect criteria.
        
        Criteria:
        - Exactly one insect visible
        - Insect is sharp (in focus)
        - Insect is completely visible (not cut off)
        - Insect is visible from top (dorsal view)
        
        Returns:
            ValidationResult with is_valid flag and reason
        """
        async with self.semaphore:
            await asyncio.sleep(random.uniform(self.min_delay, self.max_delay))
            
            width, height = image_size
            
            prompt = f"""Analyze this image carefully and evaluate ALL of the following criteria:

1. INSECT COUNT: Is there EXACTLY ONE insect visible in the image? (not zero, not multiple)
2. SHARPNESS: Is the insect sharp and in focus? (not blurry or out of focus)
3. COMPLETENESS: Is the insect COMPLETELY visible? (no parts cut off at edges, all body parts visible)
4. VIEW ANGLE: Is the insect visible from TOP/DORSAL view? (looking down at its back, not from side or front)

You MUST check ALL four criteria carefully.

Return ONLY a JSON object in this exact format:
{{
    "is_valid": true/false,
    "insect_count": <number of insects visible>,
    "is_sharp": true/false,
    "is_complete": true/false,
    "is_top_view": true/false,
    "reason": "<brief explanation if invalid, or 'All criteria met' if valid>"
}}

Be strict: ALL four criteria must be met for is_valid to be true.
Return ONLY the JSON, nothing else."""

            response = await self._call_ai(session, prompt, image_bytes)
            
            if not response:
                return ValidationResult(
                    is_valid=False,
                    reason="AI validation failed - no response"
                )
            
            # Parse JSON response
            json_match = re.search(r'\{[^}]+\}', response, re.DOTALL)
            if json_match:
                try:
                    data = json.loads(json_match.group(0))
                    is_valid = data.get("is_valid", False)
                    reason = data.get("reason", "Unknown")
                    
                    # Double-check the individual criteria
                    if is_valid:
                        insect_count = data.get("insect_count", 0)
                        is_sharp = data.get("is_sharp", False)
                        is_complete = data.get("is_complete", False)
                        is_top_view = data.get("is_top_view", False)
                        
                        if insect_count != 1 or not is_sharp or not is_complete or not is_top_view:
                            is_valid = False
                            reasons = []
                            if insect_count != 1:
                                reasons.append(f"insect count: {insect_count}")
                            if not is_sharp:
                                reasons.append("not sharp")
                            if not is_complete:
                                reasons.append("not complete")
                            if not is_top_view:
                                reasons.append("not top view")
                            reason = "; ".join(reasons)
                    
                    return ValidationResult(is_valid=is_valid, reason=reason)
                    
                except json.JSONDecodeError:
                    return ValidationResult(
                        is_valid=False,
                        reason="AI validation failed - invalid JSON response"
                    )
            
            return ValidationResult(
                is_valid=False,
                reason="AI validation failed - could not parse response"
            )


class InsectImageProcessor:
    """Processes insect images: validates and sorts into ok/not_ok folders."""
    
    def __init__(self, input_dir: str):
        """
        Initialize the processor.
        
        Args:
            input_dir: Input directory containing images
        """
        self.input_dir = Path(input_dir).resolve()
        
        # Output directories next to input
        parent_dir = self.input_dir.parent
        self.ok_dir = parent_dir / "ok"
        self.not_ok_dir = parent_dir / "not_ok"
        self.log_file = parent_dir / "processing.log"
        
        # Create output directories
        self.ok_dir.mkdir(exist_ok=True)
        self.not_ok_dir.mkdir(exist_ok=True)
        
        self.session: aiohttp.ClientSession
        self.ai_processor = AIInsectProcessor(
            concurrent_limit=PARALLEL_WORKERS,
            min_delay=0.5,
            max_delay=1.5
        )
        
        # Semaphore for parallel image processing
        self.process_semaphore = asyncio.Semaphore(PARALLEL_WORKERS)
        
        # Stats (use lock for thread-safe updates)
        self.stats_lock = asyncio.Lock()
        self.ok_count = 0
        self.not_ok_count = 0
        self.error_count = 0
        self.processed_count = 0
        
        # Setup logging
        self._setup_logging()
    
    def _setup_logging(self):
        """Setup file logging."""
        # Clear existing log file
        if self.log_file.exists():
            self.log_file.unlink()
        
        self.logger = logging.getLogger('insect_processor')
        self.logger.setLevel(logging.INFO)
        
        # File handler
        fh = logging.FileHandler(self.log_file, encoding='utf-8')
        fh.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
        fh.setFormatter(formatter)
        self.logger.addHandler(fh)
        
        # Log header
        self.logger.info("=" * 60)
        self.logger.info("INSECT IMAGE PROCESSING LOG")
        self.logger.info(f"Input directory: {self.input_dir}")
        self.logger.info(f"OK output: {self.ok_dir}")
        self.logger.info(f"NOT_OK output: {self.not_ok_dir}")
        self.logger.info("=" * 60)
    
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
            return Path(image_path.name)
    
    async def _process_image(self, image_path: Path, total: int) -> bool:
        """
        Process a single image.
        
        Args:
            image_path: Path to the image file
            total: Total number of images
        
        Returns:
            True if image was valid (ok), False otherwise
        """
        async with self.process_semaphore:
            rel_path = self._get_relative_path(image_path)
            
            # Update progress counter
            async with self.stats_lock:
                self.processed_count += 1
                current = self.processed_count
            
            percentage = (current / total) * 100
            print(f"[{percentage:5.1f}%] Processing: {rel_path}")
            
            try:
                # Load image
                with open(image_path, 'rb') as f:
                    image_bytes = f.read()
                
                img = Image.open(BytesIO(image_bytes))
                img_size = img.size
                
                # Validate insect criteria
                print(f"      Validating insect criteria...")
                validation = await self.ai_processor.validate_insect(
                    self.session,
                    image_bytes,
                    img_size
                )
                
                if not validation.is_valid:
                    # Copy to not_ok folder
                    output_path = self.not_ok_dir / rel_path
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(image_path, output_path)
                    
                    print(f"      NOT OK: {validation.reason}")
                    self.logger.info(f"NOT_OK | {rel_path} | {validation.reason}")
                    async with self.stats_lock:
                        self.not_ok_count += 1
                    return False
                
                # Copy valid image to ok folder
                output_path = self.ok_dir / rel_path
                output_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(image_path, output_path)
                
                print(f"      OK: All criteria met")
                self.logger.info(f"OK | {rel_path}")
                async with self.stats_lock:
                    self.ok_count += 1
                return True
                
            except Exception as e:
                print(f"      ERROR: {e}")
                self.logger.info(f"ERROR | {rel_path} | {str(e)}")
                async with self.stats_lock:
                    self.error_count += 1
                return False
    
    async def process_all(self):
        """Process all images in the input directory."""
        print("=" * 70)
        print("INSECT IMAGE PROCESSOR")
        print("=" * 70)
        
        # Get all images
        print(f"\nSearching for images in: {self.input_dir}")
        images = self._get_all_images()
        
        if not images:
            print(f"\nNo images found in {self.input_dir}")
            return
        
        total_images = len(images)
        print(f"\nFound {total_images} images to process")
        print(f"Parallel workers: {PARALLEL_WORKERS}")
        print(f"Input directory: {self.input_dir}")
        print(f"OK output: {self.ok_dir}")
        print(f"NOT_OK output: {self.not_ok_dir}")
        print(f"Log file: {self.log_file}")
        print("\n" + "=" * 70)
        print("Starting processing...")
        print("=" * 70 + "\n")
        
        # Initialize HTTP session
        connector = aiohttp.TCPConnector(limit=PARALLEL_WORKERS * 2, ssl=False)
        self.session = aiohttp.ClientSession(connector=connector)
        
        try:
            # Process images in parallel using asyncio.gather
            tasks = [self._process_image(img_path, total_images) for img_path in images]
            await asyncio.gather(*tasks)
        
        finally:
            await self.session.close()
        
        # Final summary
        print("\n" + "=" * 70)
        print("PROCESSING COMPLETED!")
        print("=" * 70)
        print(f"\nSTATISTICS:")
        print(f"   OK (valid insects):     {self.ok_count}")
        print(f"   NOT OK (invalid):       {self.not_ok_count}")
        print(f"   Errors:                 {self.error_count}")
        print(f"\nOutput locations:")
        print(f"   OK images:     {self.ok_dir}")
        print(f"   NOT OK images: {self.not_ok_dir}")
        print(f"   Log file:      {self.log_file}")
        print("=" * 70)
        
        # Log summary
        self.logger.info("=" * 60)
        self.logger.info("PROCESSING SUMMARY")
        self.logger.info(f"OK: {self.ok_count}")
        self.logger.info(f"NOT_OK: {self.not_ok_count}")
        self.logger.info(f"ERRORS: {self.error_count}")
        self.logger.info("=" * 60)
    
    def run(self):
        """Run the complete processing pipeline."""
        asyncio.run(self.process_all())


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Process insect images: validate and sort into ok/not_ok folders",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s ./images
  %(prog)s /path/to/insect/photos

The script will:
  1. Recursively scan the input directory for images
  2. For each image, validate:
     - Exactly one insect is visible
     - Insect is sharp (in focus)
     - Insect is completely visible
     - Insect is viewed from top (dorsal view)
  3. Valid images: copy as-is -> 'ok' folder
  4. Invalid images: copy as-is -> 'not_ok' folder
  5. Write processing log to 'processing.log'

Output folders are created next to the input directory.
"""
    )
    parser.add_argument(
        "path",
        type=str,
        help="Input directory containing images"
    )
    
    args = parser.parse_args()
    
    # Validate input directory
    input_path = Path(args.path)
    if not input_path.exists():
        print(f"Error: Input directory does not exist: {args.path}")
        sys.exit(1)
    if not input_path.is_dir():
        print(f"Error: Input path is not a directory: {args.path}")
        sys.exit(1)
    
    processor = InsectImageProcessor(input_dir=args.path)
    processor.run()


if __name__ == "__main__":
    main()
