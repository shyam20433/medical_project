"""
Improved OCR module for better handwritten text recognition
Combines multiple OCR engines with advanced image preprocessing
"""

import cv2
import numpy as np
import pytesseract
from PIL import Image, ImageEnhance, ImageFilter
import easyocr
import os
import logging
import time

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ImprovedOCR:
    def __init__(self):
        """Initialize the OCR engines"""
        try:
            # Initialize EasyOCR reader with error handling for file locking issues
            try:
                self.easyocr_reader = easyocr.Reader(['en'], gpu=False)
                logger.info("EasyOCR initialized successfully")
            except Exception as e:
                logger.warning(f"Failed to initialize EasyOCR (attempt 1): {e}")
                # Wait a bit and try again
                time.sleep(1)
                try:
                    self.easyocr_reader = easyocr.Reader(['en'], gpu=False, download_enabled=False)
                    logger.info("EasyOCR initialized successfully (fallback)")
                except Exception as e2:
                    logger.error(f"Failed to initialize EasyOCR (attempt 2): {e2}")
                    self.easyocr_reader = None
        except Exception as e:
            logger.error(f"Failed to initialize EasyOCR: {e}")
            self.easyocr_reader = None
        
        # Set Tesseract path for Windows (adjust if needed)
        if os.name == 'nt':  # Windows
            tesseract_paths = [
                r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
                r"C:\Users\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"
            ]
            
            for path in tesseract_paths:
                if os.path.exists(path):
                    pytesseract.pytesseract.tesseract_cmd = path
                    logger.info(f"Tesseract found at: {path}")
                    break
            else:
                logger.warning("Tesseract not found in common locations")

    def preprocess_image_for_dates(self, image_input):
        """
        Specialized image preprocessing for better date recognition
        
        Args:
            image_input: Can be a file path (string) or PIL Image or numpy array
            
        Returns:
            tuple: (processed_image, original_image)
        """
        try:
            # Handle different input types
            if isinstance(image_input, str):
                # File path
                image = cv2.imread(image_input)
                if image is None:
                    logger.error(f"Could not load image from {image_input}")
                    return None, None
            elif isinstance(image_input, Image.Image):
                # PIL Image
                image = cv2.cvtColor(np.array(image_input), cv2.COLOR_RGB2BGR)
            elif isinstance(image_input, np.ndarray):
                # NumPy array
                image = image_input.copy()
            else:
                logger.error(f"Unsupported image input type: {type(image_input)}")
                return None, None
            
            original_image = image.copy()
            
            # Convert to PIL for some operations
            pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            
            # 1. Resize image if too small (dates need good resolution)
            width, height = pil_image.size
            if width < 800 or height < 600:
                scale_factor = max(800/width, 600/height)
                new_width = int(width * scale_factor)
                new_height = int(height * scale_factor)
                pil_image = pil_image.resize((new_width, new_height), Image.LANCZOS)
                logger.info(f"Resized image from {width}x{height} to {new_width}x{new_height}")
            
            # 2. Enhance contrast significantly for better text visibility
            enhancer = ImageEnhance.Contrast(pil_image)
            pil_image = enhancer.enhance(2.0)
            
            # 3. Enhance sharpness
            enhancer = ImageEnhance.Sharpness(pil_image)
            pil_image = enhancer.enhance(2.0)
            
            # Convert back to OpenCV format
            image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
            
            # 4. Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # 5. Apply Gaussian blur to reduce noise
            blurred = cv2.GaussianBlur(gray, (1, 1), 0)
            
            # 6. Apply adaptive thresholding for better text separation
            thresh = cv2.adaptiveThreshold(
                blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
            )
            
            # 7. Morphological operations to clean up
            kernel = np.ones((1, 1), np.uint8)
            processed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
            
            # 8. Remove small noise
            kernel = np.ones((2, 2), np.uint8)
            processed = cv2.morphologyEx(processed, cv2.MORPH_OPEN, kernel)
            
            return processed, original_image
            
        except Exception as e:
            logger.error(f"Error in image preprocessing: {e}")
            return None, None

    def extract_text_easyocr(self, image, confidence_threshold=0.2):
        """Extract text using EasyOCR"""
        if self.easyocr_reader is None:
            return None
        
        try:
            # Handle file path input directly for speed
            if isinstance(image, str):
                results = self.easyocr_reader.readtext(image, paragraph=True)
            else:
                results = self.easyocr_reader.readtext(image, paragraph=True)
            
            # Filter by confidence and combine text
            filtered_text = []
            total_confidence = 0
            valid_detections = 0
            
            for (bbox, text, confidence) in results:
                if confidence > confidence_threshold:
                    filtered_text.append(text)
                    total_confidence += confidence
                    valid_detections += 1
            
            combined_text = ' '.join(filtered_text)
            avg_confidence = total_confidence / valid_detections if valid_detections > 0 else 0
            
            return {
                'text': combined_text,
                'confidence': avg_confidence,
                'details': results,
                'method': 'EasyOCR'
            }
            
        except Exception as e:
            logger.error(f"EasyOCR extraction failed: {e}")
            return None

    def extract_text_tesseract(self, image, config=None):
        """Extract text using Tesseract with custom configuration"""
        try:
            if config is None:
                # Configuration optimized for date text
                config = r'--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz.,;:!?()[]{}"\'-/+= '
            
            # Extract text
            text = pytesseract.image_to_string(image, config=config)
            
            # Get confidence data
            try:
                data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT, config=config)
                confidences = [int(conf) for conf in data['conf'] if int(conf) > 0]
                avg_confidence = np.mean(confidences) / 100 if confidences else 0
            except:
                avg_confidence = 0.5  # Default confidence if data extraction fails
            
            return {
                'text': text.strip(),
                'confidence': avg_confidence,
                'details': data if 'data' in locals() else None,
                'method': 'Tesseract'
            }
            
        except Exception as e:
            logger.error(f"Tesseract extraction failed: {e}")
            return None

    def extract_text_multiple_methods(self, image_input, return_all_results=False):
        """
        Extract text using OPTIMIZED OCR methods for speed
        
        Args:
            image_input: Image file path, PIL Image, or numpy array
            return_all_results: If True, return all results; if False, return only the best
            
        Returns:
            dict or list: Best result or all results depending on return_all_results
        """
        # Try specialized preprocessing for dates first
        processed_image, original_image = self.preprocess_image_for_dates(image_input)
        if processed_image is None:
            logger.error("Image preprocessing failed")
            return None
        
        results = []
        
        # Method 1: EasyOCR with processed image (optimized for dates)
        easyocr_processed = self.extract_text_easyocr(processed_image)
        if easyocr_processed:
            easyocr_processed['method'] = 'EasyOCR (Date-Optimized)'
            results.append(easyocr_processed)
            
            # If confidence is high, return early
            if easyocr_processed['confidence'] > 0.6 and len(easyocr_processed['text']) > 20:
                logger.info(f"High confidence date-optimized result ({easyocr_processed['confidence']:.3f})")
                if return_all_results:
                    # Also try original image for comparison
                    easyocr_original = self.extract_text_easyocr(original_image)
                    if easyocr_original:
                        easyocr_original['method'] = 'EasyOCR (Original)'
                        results.append(easyocr_original)
                    return results
                else:
                    return easyocr_processed
        
        # Method 2: EasyOCR with original image
        easyocr_original = self.extract_text_easyocr(original_image)
        if easyocr_original:
            easyocr_original['method'] = 'EasyOCR (Original)'
            results.append(easyocr_original)
        
        if not results:
            logger.error("All OCR methods failed")
            return None
        
        if return_all_results:
            return results
        
        # Find the best result based on confidence and text length
        # Prioritize results with higher confidence and reasonable text length
        best_result = max(results, key=lambda x: (
            x['confidence'] * 0.7 +  # Confidence weight
            min(len(x['text']) / 100, 1.0) * 0.3  # Text length weight (capped at 1.0)
        ))
        
        logger.info(f"Best OCR method: {best_result['method']} with confidence: {best_result['confidence']:.3f}")
        
        return best_result

    def extract_text_simple(self, image_input):
        """
        Simple interface for text extraction - returns just the text string
        
        Args:
            image_input: Image file path, PIL Image, or numpy array
            
        Returns:
            str: Extracted text
        """
        result = self.extract_text_multiple_methods(image_input)
        if result:
            return result['text']
        return ""

# Global OCR instance (initialized once)
_ocr_instance = None

def get_ocr_instance():
    """Get or create the global OCR instance"""
    global _ocr_instance
    if _ocr_instance is None:
        _ocr_instance = ImprovedOCR()
    return _ocr_instance

def extract_text_improved(image_input):
    """
    Convenience function for improved text extraction
    
    Args:
        image_input: Image file path, PIL Image, or numpy array
        
    Returns:
        str: Extracted text
    """
    ocr = get_ocr_instance()
    return ocr.extract_text_simple(image_input)

def extract_text_with_details(image_input):
    """
    Extract text with detailed results from all methods
    
    Args:
        image_input: Image file path, PIL Image, or numpy array
        
    Returns:
        dict: Detailed extraction results
    """
    ocr = get_ocr_instance()
    return ocr.extract_text_multiple_methods(image_input)

if __name__ == "__main__":
    # Test the OCR with a sample image
    test_image = "uploads\demo.jpg"
    if os.path.exists(test_image):
        ocr = ImprovedOCR()
        result = ocr.extract_text_multiple_methods(test_image, return_all_results=True)
        
        if result:
            print("OCR Results:")
            print("=" * 50)
            for i, res in enumerate(result, 1):
                print(f"{i}. {res['method']}")
                print(f"   Confidence: {res['confidence']:.3f}")
                print(f"   Text: {res['text'][:100]}{'...' if len(res['text']) > 100 else ''}")
                print("-" * 30)
        else:
            print("OCR extraction failed")
    else:
        print(f"Test image {test_image} not found")