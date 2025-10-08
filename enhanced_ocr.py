# enhanced_ocr.py
import easyocr
import cv2
import numpy as np
from PIL import Image, ImageEnhance
import os
import time

# Global EasyOCR reader instance with lazy initialization
_ocr_reader = None

def get_ocr_reader():
    """Get or create the OCR reader instance with proper error handling"""
    global _ocr_reader
    if _ocr_reader is None:
        try:
            # Try to initialize the reader
            _ocr_reader = easyocr.Reader(['en'])
        except Exception as e:
            print(f"[OCR] Error initializing EasyOCR: {e}")
            # Try again with download_enabled=False to avoid file locking issues
            try:
                _ocr_reader = easyocr.Reader(['en'], download_enabled=False)
            except Exception as e2:
                print(f"[OCR] Error initializing EasyOCR (fallback): {e2}")
                raise
    return _ocr_reader

def preprocess_image(image_path):
    """Preprocess image for better OCR results"""
    # Read image
    image = cv2.imread(image_path)
    
    # Convert to PIL for enhancement
    pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    
    # Enhance contrast
    enhancer = ImageEnhance.Contrast(pil_image)
    pil_image = enhancer.enhance(1.5)
    
    # Enhance sharpness
    enhancer = ImageEnhance.Sharpness(pil_image)
    pil_image = enhancer.enhance(2.0)
    
    # Convert back to OpenCV format
    enhanced_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    
    # Convert to grayscale
    gray = cv2.cvtColor(enhanced_image, cv2.COLOR_BGR2GRAY)
    
    # Apply threshold to get binary image
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    return thresh

# basic OCR with preprocessing
def extract_medical_text(image_path):
    try:
        reader = get_ocr_reader()
        
        # Preprocess image for better results
        try:
            processed_image = preprocess_image(image_path)
            results = reader.readtext(processed_image, detail=0, paragraph=True)
        except Exception as preprocess_error:
            print(f"[OCR] Preprocessing failed, using original image: {preprocess_error}")
            # Fallback to original image if preprocessing fails
            results = reader.readtext(image_path, detail=0, paragraph=True)
        
        return " ".join(results) if results else ""
    except Exception as e:
        print(f"[OCR] Error in extract_medical_text: {e}")
        # Fallback to basic OCR if EasyOCR fails
        try:
            import pytesseract
            from PIL import Image
            image = Image.open(image_path)
            return pytesseract.image_to_string(image)
        except Exception as fallback_error:
            print(f"[OCR] Fallback OCR also failed: {fallback_error}")
            return ""

# detailed OCR
def extract_medical_text_detailed(image_path):
    try:
        reader = get_ocr_reader()
        
        # Preprocess image for better results
        try:
            processed_image = preprocess_image(image_path)
            results = reader.readtext(processed_image, paragraph=True)
        except Exception as preprocess_error:
            print(f"[OCR] Preprocessing failed, using original image: {preprocess_error}")
            # Fallback to original image if preprocessing fails
            results = reader.readtext(image_path, paragraph=True)
        
        return results
    except Exception as e:
        print(f"[OCR] Error in extract_medical_text_detailed: {e}")
        return []