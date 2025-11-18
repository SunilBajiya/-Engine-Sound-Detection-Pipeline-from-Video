import cv2
import numpy as np
from paddleocr import PaddleOCR
from pathlib import Path
import re
import os
import argparse

# ==========================================================
# CONFIGURATION
# ==========================================================
DEFAULT_INPUT_FOLDER = "resume"  # Relative to current directory
DEFAULT_OUTPUT_FILE = "annotated_text_final.txt"
DEFAULT_DEBUG_FOLDER = "debug_output"

# ==========================================================
# STEP 1: DETECT BLUE ANNOTATION BOXES (IMPROVED)
# ==========================================================
def find_blue_boxes(image_path):
    """Find all blue annotation boxes in the image with multiple color ranges"""
    img = cv2.imread(str(image_path))
    if img is None:
        return None, []

    # Convert to HSV for color detection
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Multiple blue ranges to catch different shades
    blue_ranges = [
        (np.array([85, 40, 40]), np.array([135, 255, 255])),  # Standard blue
        (np.array([90, 30, 30]), np.array([140, 255, 255])),  # Wider blue
        (np.array([80, 50, 50]), np.array([130, 255, 255])),  # Darker blue
        (np.array([100, 20, 20]), np.array([150, 255, 255])), # Lighter blue
    ]

    combined_mask = np.zeros_like(hsv[:, :, 0])

    for lower, upper in blue_ranges:
        mask = cv2.inRange(hsv, lower, upper)
        combined_mask = cv2.bitwise_or(combined_mask, mask)

    # Clean up the mask with multiple operations
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel, iterations=2)

    # Find contours
    contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)

        # Filter boxes by size and aspect ratio
        if w > 5 and h > 5 and w < img.shape[1] * 0.9 and h < img.shape[0] * 0.9:
            # Check aspect ratio (not too elongated)
            aspect_ratio = max(w, h) / min(w, h)
            if aspect_ratio < 10:
                boxes.append((x, y, w, h))

    # Sort boxes top-to-bottom, left-to-right
    boxes.sort(key=lambda b: (b[1], b[0]))

    return img, boxes

# ==========================================================
# STEP 2: ULTRA AGGRESSIVE PREPROCESSING
# ==========================================================
def ultra_enhance(img):
    """Apply ultra enhancement for difficult text"""
    if img is None or img.size == 0:
        return None

    # Convert to grayscale
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()

    # Multiple denoising approaches
    gray = cv2.bilateralFilter(gray, 9, 75, 75)
    gray = cv2.fastNlMeansDenoising(gray, None, h=20, templateWindowSize=7, searchWindowSize=21)

    # Super strong CLAHE
    clahe = cv2.createCLAHE(clipLimit=8.0, tileGridSize=(3, 3))
    gray = clahe.apply(gray)

    # Normalize to full range
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)

    # Multiple sharpening passes with different kernels
    sharpen_kernels = [
        np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]]),
        np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]]),
    ]

    for kernel in sharpen_kernels:
        gray = cv2.filter2D(gray, -1, kernel)
        gray = np.clip(gray, 0, 255).astype(np.uint8)

    return gray

def create_ultra_preprocessing_versions(crop):
    """Create 20+ different preprocessed versions"""
    versions = []

    if crop is None or crop.size == 0:
        return versions

    # Base enhancement
    enhanced = ultra_enhance(crop)

    if enhanced is None:
        return versions

    # Scale factors to try
    scales = [2.0, 3.0, 4.0, 5.0]

    for scale in scales:
        scaled = cv2.resize(enhanced, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

        # Binary thresholds
        _, binary = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        versions.append((f"otsu_{scale}x", binary))

        _, inverted = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        versions.append((f"inverted_{scale}x", inverted))

        # Adaptive thresholds with different parameters
        for block_size in [11, 21, 31]:
            for c in [2, 5, 8]:
                adaptive_g = cv2.adaptiveThreshold(scaled, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                                  cv2.THRESH_BINARY, block_size, c)
                versions.append((f"adaptive_g_{block_size}_{c}_{scale}x", adaptive_g))

                adaptive_m = cv2.adaptiveThreshold(scaled, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                                  cv2.THRESH_BINARY, block_size, c)
                versions.append((f"adaptive_m_{block_size}_{c}_{scale}x", adaptive_m))

    # Color versions
    if len(crop.shape) == 3:
        for scale in [3.0, 4.0]:
            color_scaled = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            versions.append((f"color_{scale}x", color_scaled))

    # Edge enhanced versions
    edges = cv2.Canny(enhanced, 30, 100)
    edge_enhanced = cv2.addWeighted(enhanced, 0.8, edges, 0.2, 0)
    for scale in [3.0, 4.0]:
        edge_scaled = cv2.resize(edge_enhanced, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        versions.append((f"edge_{scale}x", edge_scaled))

    # Morphological operations
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    dilated = cv2.dilate(enhanced, kernel, iterations=1)
    eroded = cv2.erode(enhanced, kernel, iterations=1)

    for img, name in [(dilated, "dilated"), (eroded, "eroded")]:
        for scale in [3.0, 4.0]:
            scaled_img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            versions.append((f"{name}_{scale}x", scaled_img))

    return versions

# ==========================================================
# STEP 3: EXTRACT TEXT WITH ULTRA LOW THRESHOLD
# ==========================================================
def clean_text(text):
    """Clean extracted text"""
    if not text:
        return ""

    text = text.strip().upper()

    # Keep alphanumeric and common characters
    text = re.sub(r'[^A-Z0-9]', '', text)

    return text

def validate_label(text):
    """Check if text looks like a valid label (letter + number)"""
    if not text or len(text) < 2:
        return False

    # Pattern: Letter followed by digits (A1, J5, H22, etc.)
    pattern = r'^[A-Z][0-9]{1,3}$'
    return bool(re.match(pattern, text))

def extract_text_ultra_aggressive(crop, ocr, debug_path):
    """Extract text with multiple attempts and ultra low threshold"""

    all_detected = []

    # Create multiple versions
    versions = create_ultra_preprocessing_versions(crop)

    print(f"      Testing {len(versions)} preprocessing variations...")

    for idx, (method_name, processed) in enumerate(versions):
        try:
            # Save debug image
            debug_file = f"{debug_path}_{method_name}.png"
            cv2.imwrite(debug_file, processed)

            # Run OCR with different settings
            for cls_setting in [False, True]:
                result = ocr.ocr(processed, cls=cls_setting)

                if result and result[0]:
                    for line in result[0]:
                        try:
                            # Extract text
                            if isinstance(line, (list, tuple)) and len(line) >= 2:
                                text_data = line[1]

                                if isinstance(text_data, (list, tuple)) and len(text_data) >= 2:
                                    text = str(text_data[0])
                                    conf = float(text_data[1])
                                else:
                                    text = str(text_data)
                                    conf = 0.5  # Default confidence if not provided

                                # ULTRA LOW THRESHOLD - accept anything above 0.1
                                if conf > 0.1:
                                    cleaned = clean_text(text)

                                    if cleaned and len(cleaned) >= 1:  # Accept single characters
                                        all_detected.append((cleaned, conf, method_name, cls_setting))
                                        print(f"      ✓ [{method_name}] Detected: '{cleaned}' (conf: {conf:.2f})")

                        except Exception as e:
                            continue

        except Exception as e:
            continue

    # Process results
    if not all_detected:
        return []

    # Group by text and keep highest confidence
    text_dict = {}
    for text, conf, method, cls in all_detected:
        if text not in text_dict or conf > text_dict[text][0]:
            text_dict[text] = (conf, method, cls)

    # Filter and return valid labels with preference
    valid_labels = []
    other_texts = []

    for text, (conf, method, cls) in text_dict.items():
        if validate_label(text):
            valid_labels.append(text)
        elif len(text) >= 2:
            other_texts.append(text)

    # Return valid labels first, then other texts
    return valid_labels + other_texts

# ==========================================================
# STEP 4: PROCESS ALL IMAGES
# ==========================================================
def process_all_images(input_folder, output_file, debug_folder):
    """Main processing function"""

    print("=" * 80)
    print("  🔍 ULTRA OCR - ANNOTATED TEXT EXTRACTION")
    print("=" * 80)

    input_path = Path(input_folder)
    if not input_path.exists():
        print(f"\n❌ Error: Input folder not found: {input_folder}")
        return

    # Get all image files
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    image_files = sorted([f for f in input_path.iterdir()
                         if f.suffix.lower() in image_extensions])

    if not image_files:
        print(f"\n❌ No images found in: {input_folder}")
        return

    print(f"\n📁 Input: {input_folder}")
    print(f"📄 Output: {output_file}")
    print(f"🖼️  Images: {len(image_files)}")

    # Create debug folder
    os.makedirs(debug_folder, exist_ok=True)

    # Initialize PaddleOCR with ultra aggressive settings
    print("\n🤖 Initializing PaddleOCR...")
    try:
        ocr = PaddleOCR(
            lang='en',
            det_db_thresh=0.05,     # Ultra low detection threshold
            det_db_box_thresh=0.1,  # Ultra low box threshold
            rec_algorithm='CRNN',   # Use CRNN for better character recognition
            use_gpu=False           # Disable GPU for compatibility
        )
        print("✓ PaddleOCR ready (ultra aggressive mode)\n")
    except Exception as e:
        print(f"⚠️  PaddleOCR initialization failed: {e}")
        print("Falling back to default settings...")
        try:
            ocr = PaddleOCR(lang='en', use_gpu=False)
            print("✓ PaddleOCR ready (fallback mode)\n")
        except Exception as e2:
            print(f"❌ PaddleOCR initialization completely failed: {e2}")
            return

    print("=" * 80)

    # Statistics
    total_images = 0
    images_with_boxes = 0
    total_boxes = 0
    successful_extractions = 0

    # Open output file
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("  EXTRACTED TEXT FROM BLUE ANNOTATED BOXES\n")
        f.write("=" * 80 + "\n\n")

        # Process each image
        for img_file in image_files:
            total_images += 1

            print(f"\n[{total_images}/{len(image_files)}] 📷 {img_file.name}")

            # Find blue boxes
            img, boxes = find_blue_boxes(img_file)

            if img is None:
                print(f"   ❌ Could not read image")
                continue

            if not boxes:
                print(f"   ⚠️  No blue boxes found")
                continue

            images_with_boxes += 1
            total_boxes += len(boxes)

            print(f"   ✓ Found {len(boxes)} blue box(es)")

            # Write to file
            f.write(f"\n{'='*60}\n")
            f.write(f"📷 {img_file.name}\n")
            f.write(f"{'='*60}\n")

            # Process each box
            for box_idx, (x, y, w, h) in enumerate(boxes, 1):
                print(f"\n   📦 Box {box_idx}/{len(boxes)} at ({x},{y}) size {w}×{h}")

                # Add generous padding
                padding = 15
                x1 = max(0, x - padding)
                y1 = max(0, y - padding)
                x2 = min(img.shape[1], x + w + padding)
                y2 = min(img.shape[0], y + h + padding)

                # Crop
                crop = img[y1:y2, x1:x2]

                # Debug path
                debug_base = str(Path(debug_folder) / f"{img_file.stem}_box{box_idx}")
                cv2.imwrite(f"{debug_base}_original.png", crop)

                # Extract text
                extracted = extract_text_ultra_aggressive(crop, ocr, debug_base)

                if extracted:
                    successful_extractions += 1

                    f.write(f"\nBox {box_idx}:\n")
                    for text in extracted:
                        f.write(f"  • {text}\n")

                    print(f"   ✅ SUCCESS: {', '.join(extracted)}")
                else:
                    f.write(f"\nBox {box_idx}: (no text detected)\n")
                    print(f"   ❌ FAILED: No text detected")

            f.write("\n")

    # Summary
    print("\n" + "=" * 80)
    print("  📊 EXTRACTION SUMMARY")
    print("=" * 80)
    print(f"Total Images:          {total_images}")
    print(f"Images with Boxes:     {images_with_boxes}")
    print(f"Total Boxes:           {total_boxes}")
    print(f"Successful Extracts:   {successful_extractions}")
    if total_boxes > 0:
        print(f"Success Rate:          {(successful_extractions/total_boxes)*100:.1f}%")
    print(f"\n✅ Output: {output_file}")
    print(f"🔍 Debug: {debug_folder}")
    print("=" * 80 + "\n")

# ==========================================================
# MAIN
# ==========================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract text from blue annotated boxes in images")
    parser.add_argument("--input", default=DEFAULT_INPUT_FOLDER, help="Input folder containing images")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_FILE, help="Output text file")
    parser.add_argument("--debug", default=DEFAULT_DEBUG_FOLDER, help="Debug output folder")

    args = parser.parse_args()

    try:
        process_all_images(args.input, args.output, args.debug)
        print("✅ Processing complete!")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()