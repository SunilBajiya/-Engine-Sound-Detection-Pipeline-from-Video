# OCR Text Extraction - Installation & Usage Guide

## 🚀 Quick Start

### Step 1: Install Python Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Install Tesseract OCR (Recommended for better results)

#### Windows:
1. Download installer from: https://github.com/UB-Mannheim/tesseract/wiki
2. Install to default location (C:\Program Files\Tesseract-OCR)
3. Add to PATH or set in code:
   ```python
   pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
   ```

#### Linux:
```bash
sudo apt-get update
sudo apt-get install tesseract-ocr
```

#### macOS:
```bash
brew install tesseract
```

### Step 3: Configure Paths

Edit the configuration section in `improved_ocr_extraction.py`:

```python
INPUT_FOLDER = r"E:\text-extration-E\resume"      # Your input folder
OUTPUT_FILE = r"E:\text-extration-E\annotated_text_final.txt"  # Output file
DEBUG_FOLDER = r"E:\text-extration-E\debug_output"  # Debug images
```

### Step 4: Run the Script

```bash
python improved_ocr_extraction.py
```

## 🎯 Key Improvements

### 1. **Dual OCR Engine**
- Uses both PaddleOCR and Tesseract for maximum detection
- Falls back gracefully if Tesseract is not available

### 2. **Enhanced Blue Box Detection**
- 4 different blue color ranges to catch all annotation shades
- Saves debug mask to verify box detection

### 3. **Ultra Aggressive Preprocessing**
- 20+ preprocessing variations per box
- Multiple scaling factors (2x, 3x, 4x, 5x, 6x, 8x)
- Various thresholding methods:
  - Otsu binary
  - Inverted Otsu
  - Adaptive Gaussian
  - Adaptive Mean
  - Fixed thresholds (100, 127, 150, 180)
  - Edge enhancement
  - Bilateral filtering
  - Morphological operations

### 4. **Lower Detection Thresholds**
- PaddleOCR: 0.05 detection threshold (was 0.1)
- Accepts confidence as low as 0.2 (was 0.3)
- Better for difficult/small text

### 5. **Multiple Tesseract PSM Modes**
- PSM 6: Uniform block of text
- PSM 7: Single text line
- PSM 8: Single word
- PSM 10: Single character
- PSM 13: Raw line

## 📊 Output

### Text File
All extracted text saved to: `annotated_text_final.txt`

Format:
```
============================================================
📷 image_name.jpg
============================================================

Box 1:
  • A1
  • A

Box 2:
  • B5
```

### Debug Images
All preprocessing variations saved to: `debug_output/`

Files:
- `imagename_box1_original.png` - Original crop
- `imagename_box1_otsu_4x.png` - Otsu threshold at 4x scale
- `imagename_box1_inverted_5x.png` - Inverted at 5x scale
- `imagename_mask.png` - Blue box detection mask
- ... and many more variations

## 🔧 Troubleshooting

### Issue: "No blue boxes found"
**Solution:** Check the debug mask image (`*_mask.png`). If boxes are missing:
1. Adjust blue color ranges in `find_blue_boxes()` function
2. Try different HSV values based on your annotation color

### Issue: "No text detected"
**Solutions:**
1. Install Tesseract for dual OCR approach
2. Check debug images to see preprocessing quality
3. Increase padding around boxes (currently 15 pixels)
4. Add more scaling factors or preprocessing methods

### Issue: "PaddleOCR installation fails"
**Solution:** Try CPU version:
```bash
pip install paddlepaddle
pip install paddleocr
```

### Issue: Low success rate
**Solutions:**
1. Ensure annotations are clearly visible and high contrast
2. Use higher resolution images
3. Adjust preprocessing parameters:
   - Increase CLAHE clipLimit (currently 8.0)
   - Add more sharpening iterations
   - Try different denoising parameters

## 📈 Performance Tips

1. **First run is slow** - PaddleOCR downloads models on first use
2. **Processing time** - Expect 5-10 seconds per box with all variations
3. **Memory usage** - High scaling factors use more RAM
4. **Accuracy** - Dual OCR approach significantly improves detection

## 🎨 Customization

### Add Custom Preprocessing
Add to `create_preprocessing_versions()`:

```python
# Custom preprocessing
custom = cv2.GaussianBlur(enhanced, (5, 5), 0)
custom = cv2.resize(custom, None, fx=7.0, fy=7.0, interpolation=cv2.INTER_LANCZOS4)
versions.append(("custom_7x", custom))
```

### Adjust Color Detection
Modify `blue_ranges` in `find_blue_boxes()`:

```python
# For red annotations
red_ranges = [
    (np.array([0, 50, 50]), np.array([10, 255, 255])),
    (np.array([170, 50, 50]), np.array([180, 255, 255])),
]
```

### Change Text Validation
Modify `validate_label()` for different patterns:

```python
# Accept any alphanumeric
pattern = r'^[A-Z0-9]+$'

# Accept specific format (e.g., XX-123)
pattern = r'^[A-Z]{2}-[0-9]{3}$'
```

## 📝 Notes

- Script processes all common image formats: JPG, PNG, BMP, TIFF, WEBP
- Output is UTF-8 encoded for international characters
- Debug images help identify which preprocessing works best
- Success rate depends heavily on image quality and annotation clarity

## 🆘 Support

If issues persist:
1. Check debug images to understand what's being detected
2. Verify blue box detection with mask images
3. Try manual preprocessing adjustments
4. Consider using higher resolution source images
