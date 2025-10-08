# Medical Prescription Extractor

A Flask web application that extracts information from medical prescriptions using OCR (Optical Character Recognition) and advanced NLP techniques.

## Features

- Upload prescription images for OCR extraction
- Paste prescription text directly
- Extract doctor information, patient details, and medication data
- Advanced NLP processing with spaCy for entity recognition
- JSON API endpoint for programmatic access
- Modern, responsive web interface

## Requirements

- Python 3.6+
- Flask
- pytesseract
- Pillow (PIL)
- Tesseract OCR engine
- spaCy (optional, for advanced NLP)

## Installation

1. Install Tesseract OCR:
   - Windows: Download from [GitHub](https://github.com/UB-Mannheim/tesseract/wiki)
   - macOS: `brew install tesseract`
   - Linux: `sudo apt install tesseract-ocr`

2. Install Python dependencies:
   ```
   pip install -r requirements.txt
   ```

3. Download the spaCy English model (for advanced NLP features):
   ```
   python -m spacy download en_core_web_sm
   ```

4. Update the Tesseract path in `app.py` if needed:
   ```python
   pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
   ```

## Usage

1. Run the application:
   ```
   python app.py
   ```

2. Open your browser and go to `http://localhost:5000`

3. Either:
   - Upload a prescription image, or
   - Paste prescription text directly
   - Enable "Advanced NLP Processing" for enhanced extraction

## API Endpoint

Send a POST request to `/extract` with either:
- Form data with a file named "file"
- JSON with a "text" field

For advanced NLP processing, add `?advanced=true` to the URL.

Example:
```bash
curl -X POST -F "file=@prescription.png" http://localhost:5000/extract
```

Or with advanced processing:
```bash
curl -X POST -F "file=@prescription.png" http://localhost:5000/extract?advanced=true
```

Or with text:
```bash
curl -X POST -H "Content-Type: application/json" -d '{"text":"Dr. John Smith MD..."}' http://localhost:5000/extract
```

## Project Structure

```
medical/
├── app.py              # Main Flask application
├── requirements.txt    # Python dependencies
├── templates/
│   ├── index.html      # Home page with upload form
│   └── result.html     # Results display page
├── static/
│   └── uploads/        # Uploaded images (created automatically)
├── uploads/            # Temporary upload directory
└── README.md           # This file
```

## How It Works

1. **Image Processing**: When an image is uploaded, Tesseract OCR extracts text from the image
2. **Text Parsing**: The application uses advanced NLP parsing with spaCy entity recognition
3. **Information Extraction**: The system extracts:
   - Doctor information (name, address, phone)
   - Patient details (name, address, date)
   - Medications (drug name, strength, directions, frequency, duration)
   - Refill information
   - Additional entities (dates, persons, organizations) with advanced NLP
4. **Display**: Results are shown in a structured format with JSON output

## Customization

You can modify the regex patterns in the `parse_prescription_advanced()` function in `app.py` to better match your prescription formats.

For advanced NLP processing, the `parse_prescription_advanced()` function uses spaCy to extract additional entities and information.