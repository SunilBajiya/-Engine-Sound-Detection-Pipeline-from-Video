import cv2
import numpy as np
from paddleocr import PaddleOCR
from pathlib import Path
import re
import os
import sys

# Try to import pytesseract for dual OCR approach
try:
    import pytesseract
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False
    print("⚠️  Tesseract not available. Install with: pip install pytesseract")

# ==========================================================
# CONFIGURATION
# ==========================================================
INPUT_FOLDER = r"E:\text-extration-E\resume"
OUTPUT_FILE = r"E:\text-extration-E\annotated_text_final.txt"
DEBUG_FOLDER = r"E:\text-extration-E\debug_output"

# Create debug folder
os.makedirs(DEBUG_FOLDER, exist_ok=True)

# ==========================================================
# STEP 1: ENHANCED BLUE ANNOTATION BOX DETECTION
# ==========================================================
def find_blue_boxes(image_path):
    """Find all blue annotation boxes with multiple color ranges"""
    img = cv2.imread(str(image_path))
    if img is None:
        return None, []
    
    # Convert to HSV for color detection
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # Try multiple blue ranges to catch different shades
    blue_ranges = [
        # Standard blue
        (np.array([85, 40, 40]), np.array([135, 255, 255])),
        # Light blue
        (np.array([80, 30, 100]), np.array([140, 255, 255])),
        # Dark blue
        (np.array([90, 80, 20]), np.array([130, 255, 200])),
        # Cyan-ish blue
        (np.array([75, 50, 50]), np.array([110, 255, 255])),
    ]
    
    combined_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    
    for lower, upper in blue_ranges:
        mask = cv2.inRange(hsv, lower, upper)
        combined_mask = cv2.bitwise_or(combined_mask, mask)
    
    # Clean up the mask
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
    
    # Find contours
    contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        
        # Filter small boxes (noise) - very relaxed threshold
        if w > 8 and h > 8:
            boxes.append((x, y, w, h))
    
    # Sort boxes top-to-bottom, left-to-right
    boxes.sort(key=lambda b: (b[1], b[0]))
    
    # Save debug mask
    debug_path = Path(DEBUG_FOLDER) / f"{Path(image_path).stem}_mask.png"
    cv2.imwrite(str(debug_path), combined_mask)
    
    return img, boxes


# ==========================================================
# STEP 2: ULTRA AGGRESSIVE PREPROCESSING
# ==========================================================
def extreme_enhance(img):
    """Apply extreme enhancement for difficult text"""
    if img is None or img.size == 0:
        return None
    
    # Convert to grayscale
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()
    
    # Aggressive denoising
    gray = cv2.fastNlMeansDenoising(gray, None, h=20, templateWindowSize=7, searchWindowSize=21)
    
    # Super strong CLAHE
    clahe = cv2.createCLAHE(clipLimit=8.0, tileGridSize=(4, 4))
    gray = clahe.apply(gray)
    
    # Normalize to full range
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    
    # Multiple sharpening passes
    for _ in range(3):
        kernel = np.array([[-1, -1, -1],
                          [-1, 12, -1],
                          [-1, -1, -1]])
        gray = cv2.filter2D(gray, -1, kernel)
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    
    return gray


def create_preprocessing_versions(crop):
    """Create 20+ different preprocessed versions with extreme variations"""
    versions = []
    
    if crop is None or crop.size == 0:
        return versions
    
    # Base enhancement
    enhanced = extreme_enhance(crop)
    
    if enhanced is None:
        return versions
    
    # Scale factors to try - more aggressive scaling
    scales = [2.0, 3.0, 4.0, 5.0, 6.0, 8.0]
    
    for scale in scales:
        try:
            scaled = cv2.resize(enhanced, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            
            # Version 1: Otsu binary
            _, binary = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            versions.append((f"otsu_{scale}x", binary))
            
            # Version 2: Inverted Otsu
            _, inverted = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            versions.append((f"inverted_{scale}x", inverted))
            
            # Version 3: Adaptive Gaussian
            adaptive_g = cv2.adaptiveThreshold(scaled, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                              cv2.THRESH_BINARY, 31, 10)
            versions.append((f"adaptive_g_{scale}x", adaptive_g))
            
            # Version 4: Adaptive Mean
            adaptive_m = cv2.adaptiveThreshold(scaled, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                              cv2.THRESH_BINARY, 21, 8)
            versions.append((f"adaptive_m_{scale}x", adaptive_m))
            
            # Version 5: Fixed threshold variations
            for thresh_val in [100, 127, 150, 180]:
                _, fixed = cv2.threshold(scaled, thresh_val, 255, cv2.THRESH_BINARY)
                versions.append((f"fixed{thresh_val}_{scale}x", fixed))
        except Exception as e:
            continue
    
    # Additional special versions with high scaling
    try:
        # Version: Original color highly scaled
        if len(crop.shape) == 3:
            color_scaled = cv2.resize(crop, None, fx=6.0, fy=6.0, interpolation=cv2.INTER_CUBIC)
            versions.append(("color_6x", color_scaled))
        
        # Version: Edge enhanced
        edges = cv2.Canny(enhanced, 30, 100)
        edge_enhanced = cv2.addWeighted(enhanced, 0.8, edges, 0.2, 0)
        edge_enhanced = cv2.resize(edge_enhanced, None, fx=5.0, fy=5.0, interpolation=cv2.INTER_CUBIC)
        versions.append(("edge_5x", edge_enhanced))
        
        # Version: Bilateral filter + scaling
        bilateral = cv2.bilateralFilter(enhanced, 9, 75, 75)
        bilateral = cv2.resize(bilateral, None, fx=5.0, fy=5.0, interpolation=cv2.INTER_CUBIC)
        _, bilateral_bin = cv2.threshold(bilateral, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        versions.append(("bilateral_5x", bilateral_bin))
        
        # Version: Morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        morph = cv2.morphologyEx(enhanced, cv2.MORPH_CLOSE, kernel)
        morph = cv2.resize(morph, None, fx=5.0, fy=5.0, interpolation=cv2.INTER_CUBIC)
        _, morph_bin = cv2.threshold(morph, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        versions.append(("morph_5x", morph_bin))
        
    except Exception as e:
        pass
    
    return versions


# ==========================================================
# STEP 3: DUAL OCR ENGINE EXTRACTION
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
    """Check if text looks like a valid label"""
    if not text or len(text) < 1:
        return False
    
    # Accept single letters or letter+number combinations
    pattern = r'^[A-Z][0-9]{0,3}$'
    return bool(re.match(pattern, text))


def extract_with_tesseract(image, debug_path):
    """Extract text using Tesseract OCR"""
    if not TESSERACT_AVAILABLE:
        return []
    
    results = []
    
    try:
        # Try different PSM modes
        psm_modes = [
            6,  # Assume a single uniform block of text
            7,  # Treat the image as a single text line
            8,  # Treat the image as a single word
            10, # Treat the image as a single character
            13, # Raw line
        ]
        
        for psm in psm_modes:
            try:
                # Configure Tesseract
                custom_config = f'--oem 3 --psm {psm} -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
                
                # Extract text
                text = pytesseract.image_to_string(image, config=custom_config)
                cleaned = clean_text(text)
                
                if cleaned and len(cleaned) >= 1:
                    # Get confidence if available
                    try:
                        data = pytesseract.image_to_data(image, config=custom_config, output_type=pytesseract.Output.DICT)
                        confidences = [int(conf) for conf in data['conf'] if conf != '-1']
                        avg_conf = sum(confidences) / len(confidences) / 100 if confidences else 0.5
                    except:
                        avg_conf = 0.5
                    
                    results.append((cleaned, avg_conf, f"tesseract_psm{psm}"))
            except Exception as e:
                continue
    
    except Exception as e:
        pass
    
    return results


def extract_with_paddleocr(image, ocr, debug_path):
    """Extract text using PaddleOCR"""
    results = []
    
    try:
        # Run OCR with cls disabled for speed
        result = ocr.ocr(image, cls=False)
        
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
                            conf = 0.5
                        
                        # VERY LOW THRESHOLD
                        if conf > 0.2:
                            cleaned = clean_text(text)
                            
                            if cleaned and len(cleaned) >= 1:
                                results.append((cleaned, conf, "paddleocr"))
                
                except Exception as e:
                    continue
    
    except Exception as e:
        pass
    
    return results


def extract_text_aggressive(crop, ocr, debug_path):
    """Extract text with multiple OCR engines and preprocessing"""
    
    all_detected = []
    
    # Create multiple versions
    versions = create_preprocessing_versions(crop)
    
    print(f"      Testing {len(versions)} preprocessing variations...")
    
    for idx, (method_name, processed) in enumerate(versions):
        try:
            # Save debug image
            debug_file = f"{debug_path}_{method_name}.png"
            cv2.imwrite(debug_file, processed)
            
            # Try PaddleOCR
            paddle_results = extract_with_paddleocr(processed, ocr, debug_path)
            for text, conf, engine in paddle_results:
                all_detected.append((text, conf, f"{method_name}_{engine}"))
                print(f"      ✓ [{method_name}_paddle] '{text}' (conf: {conf:.2f})")
            
            # Try Tesseract
            tesseract_results = extract_with_tesseract(processed, debug_path)
            for text, conf, engine in tesseract_results:
                all_detected.append((text, conf, f"{method_name}_{engine}"))
                print(f"      ✓ [{method_name}_tess] '{text}' (conf: {conf:.2f})")
        
        except Exception as e:
            continue
    
    # Process results
    if not all_detected:
        return []
    
    # Group by text and keep highest confidence
    text_dict = {}
    for text, conf, method in all_detected:
        if text not in text_dict or conf > text_dict[text][0]:
            text_dict[text] = (conf, method)
    
    # Filter and return valid labels with preference
    valid_labels = []
    other_texts = []
    
    for text, (conf, method) in text_dict.items():
        if validate_label(text):
            valid_labels.append((text, conf))
        elif len(text) >= 1:
            other_texts.append((text, conf))
    
    # Sort by confidence
    valid_labels.sort(key=lambda x: x[1], reverse=True)
    other_texts.sort(key=lambda x: x[1], reverse=True)
    
    # Return text only (without confidence)
    return [text for text, _ in valid_labels] + [text for text, _ in other_texts]


# ==========================================================
# STEP 4: PROCESS ALL IMAGES
# ==========================================================
def process_all_images():
    """Main processing function"""
    
    print("=" * 80)
    print("  🔍 ULTRA AGGRESSIVE OCR - ANNOTATED TEXT EXTRACTION")
    print("=" * 80)
    
    input_path = Path(INPUT_FOLDER)
    if not input_path.exists():
        print(f"\n❌ Error: Input folder not found: {INPUT_FOLDER}")
        return
    
    # Get all image files
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    image_files = sorted([f for f in input_path.iterdir() 
                         if f.suffix.lower() in image_extensions])
    
    if not image_files:
        print(f"\n❌ No images found in: {INPUT_FOLDER}")
        return
    
    print(f"\n📁 Input: {INPUT_FOLDER}")
    print(f"📄 Output: {OUTPUT_FILE}")
    print(f"🖼️  Images: {len(image_files)}")
    
    # Initialize PaddleOCR with optimized settings
    print("\n🤖 Initializing PaddleOCR...")
    try:
        ocr = PaddleOCR(
            lang='en',
            det_db_thresh=0.05,      # Ultra low detection threshold
            det_db_box_thresh=0.2,   # Ultra low box threshold
            rec_algorithm='CRNN',    # Use CRNN for better character recognition
            use_angle_cls=False,     # Disable angle classification for speed
            show_log=False           # Reduce console spam
        )
        print("✓ PaddleOCR ready")
    except:
        # Fallback to simple initialization
        ocr = PaddleOCR(lang='en', show_log=False)
        print("✓ PaddleOCR ready (simple mode)")
    
    if TESSERACT_AVAILABLE:
        print("✓ Tesseract ready")
    else:
        print("⚠️  Tesseract not available (install for better results)")
    
    print("\n" + "=" * 80)
    
    # Statistics
    total_images = 0
    images_with_boxes = 0
    total_boxes = 0
    successful_extractions = 0
    
    # Open output file
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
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
                debug_base = str(Path(DEBUG_FOLDER) / f"{img_file.stem}_box{box_idx}")
                cv2.imwrite(f"{debug_base}_original.png", crop)
                
                # Extract text
                extracted = extract_text_aggressive(crop, ocr, debug_base)
                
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
    print(f"\n✅ Output: {OUTPUT_FILE}")
    print(f"🔍 Debug: {DEBUG_FOLDER}")
    print("=" * 80 + "\n")


# ==========================================================
# MAIN
# ==========================================================
if __name__ == "__main__":
    try:
        process_all_images()
        print("✅ Processing complete!")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
