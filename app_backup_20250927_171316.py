from flask import Flask, request, jsonify, render_template, send_from_directory
import re
import pytesseract
from PIL import Image, ImageDraw, ImageFont
import os
import spacy
from datetime import datetime
import json
import requests
from urllib.parse import quote_plus
from bing_image_downloader import downloader
import cohere
import csv
import pandas as pd
from improved_ocr import extract_text_improved, extract_text_with_details
from enhanced_ocr import extract_medical_text, extract_medical_text_detailed

app = Flask(__name__)

# ------------------- CONFIG -------------------
UPLOAD_FOLDER = "uploads"
STATIC_FOLDER = "static"
IMAGES_FOLDER = os.path.join(STATIC_FOLDER, "medicine_images")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(IMAGES_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["IMAGES_FOLDER"] = IMAGES_FOLDER

# Set Tesseract path for Windows
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Initialize Cohere client
COHERE_API_KEY = 'TxYHQyCVnYASp9aeim7ZHhCKbTk5GvooLmln7b48'
co = cohere.Client(COHERE_API_KEY)

# ------------------- DRUG DESCRIPTION FUNCTION -------------------
def get_drug_description(drug_name):
    """
    Fetch drug description and information from OpenFDA API
    Returns a dictionary with drug information (limited in length)
    """
    try:
        # Clean the drug name for API search
        clean_name = drug_name.strip().lower()
        
        # Search OpenFDA API
        url = f"https://api.fda.gov/drug/label.json?search=openfda.brand_name:{clean_name}&limit=1"
        response = requests.get(url, timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            if "results" in data and len(data["results"]) > 0:
                result = data["results"][0]
                
                # Extract relevant information
                drug_info = {
                    "description": "",
                    "indications": "",
                    "warnings": "",
                    "dosage": ""
                }
                
                # Get drug description (full text)
                if "purpose" in result:
                    desc = result["purpose"][0] if isinstance(result["purpose"], list) else result["purpose"]
                    drug_info["description"] = desc
                elif "description" in result:
                    desc = result["description"][0] if isinstance(result["description"], list) else result["description"]
                    drug_info["description"] = desc
                
                # Get indications/uses (full text)
                if "indications_and_usage" in result:
                    ind = result["indications_and_usage"][0] if isinstance(result["indications_and_usage"], list) else result["indications_and_usage"]
                    drug_info["indications"] = ind
                
                # Get warnings (full text)
                if "warnings" in result:
                    warn = result["warnings"][0] if isinstance(result["warnings"], list) else result["warnings"]
                    drug_info["warnings"] = warn
                elif "warnings_and_cautions" in result:
                    warn = result["warnings_and_cautions"][0] if isinstance(result["warnings_and_cautions"], list) else result["warnings_and_cautions"]
                    drug_info["warnings"] = warn
                
                # Get dosage information (full text)
                if "dosage_and_administration" in result:
                    dose = result["dosage_and_administration"][0] if isinstance(result["dosage_and_administration"], list) else result["dosage_and_administration"]
                    drug_info["dosage"] = dose
                
                print(f"Successfully fetched drug info for {drug_name}")
                return drug_info
            else:
                print(f"No drug information found for {drug_name}")
                return {
                    "description": "No info available.",
                    "indications": "No specific uses found.",
                    "warnings": "No warnings found.",
                    "dosage": "No dosage info."
                }
        else:
            print(f"API request failed for {drug_name} with status {response.status_code}")
            return {
                "description": "Unable to fetch info.",
                "indications": "Info unavailable.",
                "warnings": "Warnings unavailable.",
                "dosage": "Dosage unavailable."
            }
    except Exception as e:
        print(f"Error fetching drug information for {drug_name}: {e}")
        return {
            "description": "Error retrieving info.",
            "indications": "Info unavailable.",
            "warnings": "Warnings unavailable.",
            "dosage": "Dosage unavailable."
        }

# ------------------- IMAGE SEARCH FUNCTION -------------------
def search_medicine_image(medicine_name):
    """
    Search for real medicine images using Bing Image Downloader
    Check if image exists locally first, if not download it
    """
    try:
        # Create a unique filename for the medicine image
        safe_name = re.sub(r'[^\w]', '_', medicine_name)[:20]
        image_filename = f"{safe_name}.jpg"
        image_path = os.path.join(IMAGES_FOLDER, image_filename)
        
        # Check if image already exists locally
        if os.path.exists(image_path):
            print(f"Using cached image for {medicine_name}")
            return f"/{image_path}".replace("\\", "/")
        
        # If not exists, download image using Bing
        print(f"Downloading image of {medicine_name}")
        downloader.download(
            medicine_name + " medicine",
            limit=1,
            output_dir=IMAGES_FOLDER,
            adult_filter_off=True,
            force_replace=False,
            timeout=60
        )
        
        # Check if download was successful
        search_folder = os.path.join(IMAGES_FOLDER, medicine_name + " medicine")
        if os.path.exists(search_folder):
            downloaded_files = os.listdir(search_folder)
            if downloaded_files:
                # Rename the downloaded file to our preferred name
                downloaded_file = downloaded_files[0]
                downloaded_path = os.path.join(search_folder, downloaded_file)
                os.rename(downloaded_path, image_path)
                # Remove the search folder
                os.rmdir(search_folder)
                print(f"Downloaded image for {medicine_name}")
                return f"/{image_path}".replace("\\", "/")
        
        # If download failed, use placeholder
        print(f"Failed to download image for {medicine_name}, using placeholder")
        return f"https://placehold.co/100x100/3498db/ffffff?text={quote_plus(medicine_name[:10])}"
    except Exception as e:
        print(f"Error with image for {medicine_name}: {e}")
        # Fallback to placeholder
        return f"https://placehold.co/100x100/3498db/ffffff?text={quote_plus(medicine_name[:10])}"

# ------------------- COHERE SUMMARIZATION FUNCTION -------------------
def create_comprehensive_drug_summary(drug_info, drug_name):
    """
    Create a comprehensive drug summary using Cohere API
    Returns a complete medical summary covering all aspects
    """
    try:
        # Combine all drug information
        combined_info = f"""
        Drug Name: {drug_name}
        Description: {drug_info.get('description', 'N/A')}
        Indications/Uses: {drug_info.get('indications', 'N/A')}
        Warnings: {drug_info.get('warnings', 'N/A')}
        Dosage: {drug_info.get('dosage', 'N/A')}
        """
        
        # Create a comprehensive prompt for medical summary
        prompt = f"""Create a comprehensive medical summary for the following drug information. The summary should be a neat paragraph (200-300 words) that covers:

1. What disease/condition this drug treats
2. How the drug works (mechanism of action)
3. How to use it and when to use it
4. Important warnings and precautions
5. When to stop or consult a doctor

Drug Information:
{combined_info}

Write a complete, professional medical summary in paragraph format:"""
        
        response = co.chat(
            model='command',
            message=prompt,
            max_tokens=400,
            temperature=0.3
        )
        
        summary = response.text.strip()
        
        print(f"Comprehensive drug summary created for {drug_name}")
        return summary
        
    except Exception as e:
        print(f"Error creating comprehensive summary for {drug_name}: {e}")
        # Fallback to basic information
        fallback = f"{drug_name} is used for {drug_info.get('indications', 'various medical conditions')}. {drug_info.get('description', 'Please consult your doctor for detailed information.')} {drug_info.get('warnings', 'Follow your doctors instructions carefully.')}"
        return fallback

# ------------------- CSV SAVING FUNCTION -------------------
def save_to_dataset(result, extracted_text=""):
    """
    Save prescription data and comprehensive summaries to dataset.csv
    """
    try:
        # Define CSV headers
        headers = [
            'Timestamp', 'Patient_Name', 'Doctor', 'Hospital_Address', 'Phone', 
            'Date', 'Patient_Address', 'Drug_Name', 'Strength', 'Directions', 
            'Frequency', 'Duration', 'Comprehensive_Summary', 'Image_URL', 
            'Refill', 'Extracted_Text'
        ]
        
        # Check if CSV exists, if not create with headers
        csv_file = 'dataset.csv'
        file_exists = os.path.isfile(csv_file)
        
        with open(csv_file, 'a', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            
            # Write headers if file is new
            if not file_exists:
                writer.writerow(headers)
            
            # Get current timestamp
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            # Extract common prescription info
            patient_name = result.get('Patient Name', '')
            doctor = result.get('Doctor', '')
            hospital_address = result.get('Hospital Address', '')
            phone = result.get('Phone', '')
            date = result.get('Date', '')
            patient_address = result.get('Patient Address', '')
            refill = result.get('Refill', '')
            
            # Save each medicine as a separate row
            medicines = result.get('Medicines', [])
            if medicines:
                for med in medicines:
                    row = [
                        timestamp,
                        patient_name,
                        doctor,
                        hospital_address,
                        phone,
                        date,
                        patient_address,
                        med.get('Drug', ''),
                        med.get('Strength', ''),
                        med.get('Directions', ''),
                        med.get('Frequency', ''),
                        med.get('Duration', ''),
                        med.get('Comprehensive_Summary', ''),
                        med.get('Image_URL', ''),
                        refill,
                        extracted_text[:500] + "..." if len(extracted_text) > 500 else extracted_text  # Limit text length
                    ]
                    writer.writerow(row)
            else:
                # If no medicines found, still save the prescription info
                row = [
                    timestamp,
                    patient_name,
                    doctor,
                    hospital_address,
                    phone,
                    date,
                    patient_address,
                    '',  # Drug_Name
                    '',  # Strength
                    '',  # Directions
                    '',  # Frequency
                    '',  # Duration
                    '',  # Comprehensive_Summary
                    '',  # Image_URL
                    refill,
                    extracted_text[:500] + "..." if len(extracted_text) > 500 else extracted_text
                ]
                writer.writerow(row)
        
        print(f"Data saved to {csv_file} successfully")
        
    except Exception as e:
        print(f"Error saving to CSV: {e}")

# ------------------- ADVANCED PARSING FUNCTION -------------------
def parse_prescription_advanced(text):
    """Advanced prescription parsing using NLP techniques"""
    data = {}
    
    print(f"Processing text: {text}")  # Debug print
    
    # Process with spaCy if available
    try:
        nlp = spacy.load("en_core_web_sm")
        doc = nlp(text)
    except OSError:
        nlp = None
        doc = None
        print("spaCy model not found. Install with: python -m spacy download en_core_web_sm")

    # Enhanced Doctor Info patterns
    doctor_patterns = [
        r"(Dr\.?\s+[A-Za-z\s]+)",  # Dr. Preethi
        r"(Dr\s+[A-Za-z\s]+;?\s*MD)",  # Dr Name MD
        r"([A-Za-z\s]+\s+MD)",  # Name MD
    ]
    
    for pattern in doctor_patterns:
        doctor_match = re.search(pattern, text, re.IGNORECASE)
        if doctor_match:
            data["Doctor"] = doctor_match.group(1).strip()
            break

    # Enhanced address patterns
    address_patterns = [
        r"(\d+\s+[A-Za-z\s]+Street[^,\n]*)",  # 2 North Street
        r"MD\s+(.*?):\s*Phone",
        r"Street[,\s]+([^,\n]+)",
    ]
    
    for pattern in address_patterns:
        address_match = re.search(pattern, text, re.IGNORECASE)
        if address_match:
            data["Hospital Address"] = address_match.group(1).strip()
            break

    # Enhanced phone patterns
    phone_patterns = [
        r"Phone[:\s]*\(?(\d{3}[-\s]?\d{3}[-\s]?\d{3,4})\)?",  # (989) 287-955
        r"Phone\s*\((.*?)\)",
        r"(\(\d{3}\)\s*\d{3}[-\s]?\d{3,4})",
    ]
    
    for pattern in phone_patterns:
        phone_match = re.search(pattern, text, re.IGNORECASE)
        if phone_match:
            data["Phone"] = phone_match.group(1).strip()
            break

    # Enhanced Patient Info patterns
    name_patterns = [
        r"Name[:\s]+([A-Za-z\s]+?)(?:\s+Date|$)",  # Name: Mithra
        r"Name:\s*([A-Za-z\s]+)",
    ]
    
    for pattern in name_patterns:
        name_match = re.search(pattern, text, re.IGNORECASE)
        if name_match:
            data["Patient Name"] = name_match.group(1).strip()
            break

    # Enhanced date patterns
    date_patterns = [
        r"Date[:\s]+(\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4})",  # Date: 15/11/2021
        r"Date:\s*([\d/\-]+)",
    ]
    
    for pattern in date_patterns:
        date_match = re.search(pattern, text, re.IGNORECASE)
        if date_match:
            data["Date"] = date_match.group(1).strip()
            break

    # Enhanced address patterns
    addr_patterns = [
        r"Address[:\s]+([^,\n]+)",  # Address: 9 tennis, Russia DC
        r"Address:\s*(.*?)\s*(?:Prednisone|Lialda|\n\n)",
    ]
    
    for pattern in addr_patterns:
        patient_addr = re.search(pattern, text, re.IGNORECASE)
        if patient_addr:
            data["Patient Address"] = patient_addr.group(1).strip()
            break

    # Enhanced Medicine parsing with multiple patterns
    medicines = []
    
    # Pattern 1: Medicine name followed by dosage (Prednisone 20 mg, Lialda 24 gram)
    med_patterns = [
        r"([A-Za-z]+)\s+([\d.]+\s*(?:mg|milligram|gram|g))",  # Prednisone 20 mg
        r"([A-Za-z]+)\s+([\d.]+)\s*(mg|milligram|gram|g)",   # Alternative spacing
    ]
    
    med_matches = []
    for pattern in med_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        med_matches.extend(matches)
    
    # Remove duplicates and filter out non-medicine words
    seen = set()
    unique_matches = []
    non_medicine_words = {'taper', 'take', 'pill', 'tablet', 'capsule', 'dose', 'daily', 'times', 'every', 'directions', 'finish', 'refill'}
    
    for match in med_matches:
        # Get medicine name (first element of tuple)
        if isinstance(match, tuple) and len(match) >= 2:
            medicine_name = match[0].lower()
        else:
            continue
            
        # Skip if it's a non-medicine word or already seen (check by medicine name only)
        if medicine_name not in non_medicine_words and medicine_name not in seen:
            seen.add(medicine_name)
            unique_matches.append(match)
    
    med_matches = unique_matches
    
    # Enhanced directions parsing
    directions_patterns = [
        r"Directions[:\s]*(.*?)(?=Refill|$)",  # Everything after Directions:
        r"(Prednisone.*?(?=Lialda|Refill|$))",  # Prednisone specific directions
        r"(Lialda.*?(?=Refill|$))",  # Lialda specific directions
    ]
    
    directions_match = []
    for pattern in directions_patterns:
        matches = re.findall(pattern, text, re.DOTALL | re.IGNORECASE)
        directions_match.extend(matches)

    print(f"Found medicines: {med_matches}")  # Debug print
    print(f"Found directions: {directions_match}")  # Debug print

    for i, med in enumerate(med_matches):
        # Handle both tuple formats (name, dosage) and (name, dosage, unit)
        if len(med) == 2:
            drug_name, strength = med
        elif len(med) == 3:
            drug_name, dosage, unit = med
            strength = f"{dosage} {unit}"
        else:
            continue
            
        print(f"Processing medicine: {drug_name} - {strength}")  # Debug print
        
        # Get drug information
        drug_info = get_drug_description(drug_name)
        
        # Get medicine image
        med_image_url = search_medicine_image(drug_name)
        
        # Create comprehensive summary using Cohere
        comprehensive_summary = create_comprehensive_drug_summary(drug_info, drug_name)
        
        entry = {
            "Drug": drug_name, 
            "Strength": strength,
            "Image_URL": med_image_url,
            "Comprehensive_Summary": comprehensive_summary
        }
        
        # Enhanced NLP-based information extraction
        if doc:
            # Extract medical entities
            medical_entities = [ent.text for ent in doc.ents if ent.label_ in ["ORG", "PERSON"]]
            if medical_entities:
                entry["Medical_Entities"] = medical_entities
        
        # Extract specific directions for this medicine
        medicine_directions = ""
        for direction_text in directions_match:
            if drug_name.lower() in direction_text.lower():
                medicine_directions = direction_text.strip()
                break
        
        if medicine_directions:
            entry["Directions"] = medicine_directions
            
            # Extract frequency patterns from directions
            freq_patterns = [
                r"(every\s+\d+\s+days?)",  # every 3 days
                r"(\d+\s+times?\s+(?:a\s+)?(?:day|daily))",  # 2 times a day
                r"(once|twice|three times)\s*(?:a\s*)?(day|daily)",  # once daily
                r"(take\s+\d+\s+(?:mg|tablet|pill))",  # take 5 mg
            ]
            
            for pattern in freq_patterns:
                freq_match = re.search(pattern, medicine_directions, re.IGNORECASE)
                if freq_match:
                    entry["Frequency"] = freq_match.group(0)
                    break
            
            # Extract duration patterns
            duration_patterns = [
                r"(for\s+\d+\s*(?:day|week|month)s?)",  # for 2 weeks
                r"(finish\s+in\s+\d+\s*(?:day|week|month)s?)",  # finish in 2 weeks
            ]
            
            for pattern in duration_patterns:
                duration_match = re.search(pattern, medicine_directions, re.IGNORECASE)
                if duration_match:
                    entry["Duration"] = duration_match.group(1)
                    break
        
        medicines.append(entry)

    if medicines:
        data["Medicines"] = medicines

    # Refill
    refill_match = re.search(r"Refill:\s*([\w\s_]+)", text)
    if refill_match:
        data["Refill"] = refill_match.group(1).strip()

    # Extract additional entities with NLP
    if doc:
        # Extract dates
        dates = [ent.text for ent in doc.ents if ent.label_ == "DATE"]
        if dates:
            data["Extracted_Dates"] = dates[:3]  # Limit to first 3 dates
            
        # Extract persons (could be doctor or patient names)
        persons = [ent.text for ent in doc.ents if ent.label_ == "PERSON"]
        if persons:
            data["Extracted_Persons"] = persons
            
        # Extract organizations (could be hospital names)
        orgs = [ent.text for ent in doc.ents if ent.label_ == "ORG"]
        if orgs:
            data["Extracted_Organizations"] = orgs

    print(f"Parsed medicines with images and descriptions: {medicines}")
    return data

# ------------------- ROUTES -------------------

# Home page (paste text or upload image)
@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "GET":
        return render_template("index.html")
    
    extracted_text = None
    result = {}
    filepath = None

    # Text input
    if "text" in request.form and request.form.get("text").strip():
        text = request.form.get("text")
        extracted_text = text
        # Use advanced parsing if requested
        use_advanced = request.form.get("advanced") == "on"
        if use_advanced:
            result = parse_prescription_advanced(text)
        else:
            result = parse_prescription_advanced(text)  # Use advanced parsing always

    # Image upload
    elif "file" in request.files:
        file = request.files["file"]
        if file.filename:
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
            file.save(filepath)
            image_path = f"/uploads/{file.filename}"
            # OCR using enhanced medical OCR with automatic corrections
            print(f"Processing image: {filepath}")
            text = extract_medical_text(filepath)
            extracted_text = text
            print(f"Extracted text: {text[:200]}{'...' if len(text) > 200 else ''}")
            # Use advanced parsing if requested
            use_advanced = request.form.get("advanced") == "on"
            if use_advanced:
                result = parse_prescription_advanced(text)
            else:
                result = parse_prescription_advanced(text)  # Use advanced parsing always

    # Manual medicine entry
    elif "medicine_name" in request.form:
        medicine_name = request.form.get("medicine_name").strip()

        # Get drug information from API
        drug_info = get_drug_description(medicine_name)

        # Get medicine image URL
        med_image_url = search_medicine_image(medicine_name)

        # Create comprehensive summary
        comprehensive_summary = create_comprehensive_drug_summary(drug_info, medicine_name)

        # Create medicine entry
        medicine = {
            "Drug": medicine_name,
            "Strength": "Not specified",
            "Directions": drug_info.get('indications', 'No indications available'),
            "Image_URL": med_image_url,
            "Comprehensive_Summary": comprehensive_summary
        }

        medicines = [medicine]
        result = {"Medicines": medicines}
        extracted_text = f"Manual entry for {medicine_name}"

    # Save to dataset if we have results
    if result:
        save_to_dataset(result, extracted_text or "")

    # For the result page, we need to pass medicines separately
    medicines = result.get("Medicines", []) if result else []

    print(f"Sending medicines to template: {medicines}")

    return render_template("result.html",
                          text=extracted_text or "",
                          medicines=medicines,
                          image=image_path if 'image_path' in locals() and image_path else "",
                          result=result)  # Pass the actual dictionary, not JSON string

# API endpoint (JSON)
@app.route("/extract", methods=["POST"])
def extract():
    use_advanced = request.args.get("advanced", "false").lower() == "true"
    
    if request.files.get("file"):  # If image is uploaded
        file = request.files["file"]
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
        file.save(filepath)
        # Use enhanced medical OCR with automatic corrections
        text = extract_medical_text(filepath)
    else:
        text = request.json.get("text", "")

    if use_advanced:
        parsed = parse_prescription_advanced(text)
    else:
        parsed = parse_prescription_advanced(text)  # Use advanced parsing always
    
    # Save to dataset if we have results
    if parsed:
        save_to_dataset(parsed, text)
        
    return jsonify(parsed)

# Serve uploaded files
@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

# Serve static medicine images
@app.route('/static/<path:filename>')
def static_files(filename):
    return send_from_directory('static', filename)

# ------------------- EXPIRATION DATE DETECTION -------------------
def detect_expiration_date(image_path):
    """
    Detect expiration date from medicine packaging using OCR
    """
    try:
        print(f"[DEBUG] Starting expiration detection for image: {image_path}")
        
        # Check if image file exists
        if not os.path.exists(image_path):
            print(f"[ERROR] Image file does not exist: {image_path}")
            return {
                "success": False,
                "message": "Image file not found",
                "error": f"File does not exist: {image_path}"
            }
        
        # Extract text from image using enhanced medical OCR
        text = extract_medical_text(image_path)
        print(f"[DEBUG] Extracted OCR text: {repr(text)}")
        
        # Check if we got any text from OCR
        if not text or len(text.strip()) < 3:
            print(f"[ERROR] No text extracted from image or text too short: {repr(text)}")
            return {
                "success": False,
                "message": "Unable to extract readable text from image",
                "recommendation": "Please ensure the image is clear and contains readable text"
            }
        
        # Priority 1: Look for explicit expiry labels first
        expiry_patterns = [
            r'(?:exp\s*date?|expires?|expiry|use\s*by|best\s*before|valid\s*until)[:\s]*([0-3]?[0-9][/\-\.][0-1]?[0-9][/\-\.](?:20)?\d{2})',
            r'(?:exp\s*date?|expires?|expiry|use\s*by|best\s*before)[:\s]*([a-z]{3,9}[\s\-\.]+(?:20)?\d{2,4})',
            r'(?:exp|expiry)[:\s]*([a-z]{3,4}[\.\s](?:20)?\d{2,4})\b',
        ]
        
        found_dates = []
        
        # First, try to find dates with explicit expiry labels
        for pattern in expiry_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            for match in matches:
                if match.strip():
                    found_dates.append(match.strip())
        
        # If no explicit expiry dates found, look for any dates but filter out manufacturing dates
        if not found_dates:
            general_date_patterns = [
                r'([0-3]?[0-9][/\-\.][0-1]?[0-9][/\-\.](?:20)?\d{2})',
                r'\b([a-z]{3,4}[\.\s](?:20)?\d{2,4})\b',
            ]
            
            all_dates = []
            for pattern in general_date_patterns:
                matches = re.findall(pattern, text, re.IGNORECASE)
                for match in matches:
                    if match.strip():
                        all_dates.append(match.strip())
            
            # Filter out manufacturing dates by checking context
            for date_str in all_dates:
                # Find the position of this date in the text
                date_pos = text.lower().find(date_str.lower())
                if date_pos != -1:
                    # Get context around the date (50 characters before and after)
                    start_pos = max(0, date_pos - 50)
                    end_pos = min(len(text), date_pos + len(date_str) + 50)
                    context = text[start_pos:end_pos].lower()
                    
                    # Skip if it's near manufacturing keywords
                    manufacturing_keywords = [
                        'mfg', 'mfd', 'manufactur', 'made', 'batch', 'lot', 
                        'production', 'manufactured', 'mfg date', 'mfd date',
                        'date of manufacture', 'dom', 'batch no'
                    ]
                    
                    # Check if any manufacturing keyword is near this date
                    is_manufacturing_date = any(keyword in context for keyword in manufacturing_keywords)
                    
                    if not is_manufacturing_date:
                        found_dates.append(date_str)
        
        if not found_dates:
            return {
                "success": False,
                "message": "No expiration date found in the image",
                "recommendation": "Please ensure the expiration date is clearly visible"
            }
        
        # Parse and validate the first found date
        expiry_date = found_dates[0]
        
        def parse_date_string(date_str):
            """Parse various date formats and return a datetime object"""
            from datetime import datetime
            
            # Try different date formats
            date_formats = [
                "%d/%m/%Y",    # 21/1/2025
                "%d/%m/%y",    # 21/1/25
                "%m/%d/%Y",    # 1/21/2025
                "%m/%d/%y",    # 1/21/25
                "%d-%m-%Y",    # 21-1-2025
                "%d-%m-%y",    # 21-1-25
                "%d.%m.%Y",    # 21.1.2025
                "%d.%m.%y",    # 21.1.25
            ]
            
            for fmt in date_formats:
                try:
                    parsed_date = datetime.strptime(date_str, fmt)
                    # If year is 2-digit and < 50, assume 20xx, else 19xx
                    if parsed_date.year < 1950:
                        parsed_date = parsed_date.replace(year=parsed_date.year + 2000)
                    return parsed_date
                except ValueError:
                    continue
                    
            # Try month name formats like "APR.2026" or "Jan 2025"
            month_formats = [
                "%b.%Y",      # APR.2026
                "%b %Y",      # APR 2026
                "%B.%Y",      # April.2026
                "%B %Y",      # April 2026
            ]
            
            for fmt in month_formats:
                try:
                    return datetime.strptime(date_str, fmt)
                except ValueError:
                    continue
                    
            return None
        
        # Check if the medicine is expired
        from datetime import datetime
        current_date = datetime.now()
        
        try:
            parsed_expiry = parse_date_string(expiry_date)
            if parsed_expiry:
                is_expired = parsed_expiry < current_date
                days_difference = (parsed_expiry - current_date).days
                
                if is_expired:
                    status_message = f"⚠️ EXPIRED: This medicine expired on {expiry_date}"
                    expiry_status = "EXPIRED"
                elif days_difference <= 30:
                    status_message = f"⚠️ EXPIRING SOON: This medicine expires on {expiry_date} (in {days_difference} days)"
                    expiry_status = "EXPIRING_SOON"
                else:
                    status_message = f"✅ VALID: This medicine expires on {expiry_date} (in {days_difference} days)"
                    expiry_status = "VALID"
            else:
                status_message = f"Date detected: {expiry_date} (unable to validate expiry)"
                expiry_status = "UNKNOWN"
                is_expired = None
        except Exception as e:
            print(f"[DEBUG] Error parsing date: {e}")
            status_message = f"Date detected: {expiry_date} (unable to validate expiry)"
            expiry_status = "UNKNOWN"
            is_expired = None
        
        return {
            "success": True,
            "message": status_message,
            "expiry_date": expiry_date,
            "expiry_status": expiry_status,
            "is_expired": is_expired,
            "all_dates_found": found_dates[:3],  # Show up to 3 dates
            "extracted_text": text[:200] + "..." if len(text) > 200 else text
        }
        
    except Exception as e:
        print(f"[ERROR] Error in detect_expiration_date: {e}")
        return {
            "success": False,
            "message": "Error processing image",
            "error": str(e)
        }

# Expiry detection endpoint
@app.route("/detect_expiry", methods=["POST"])
def detect_expiry_endpoint():
    """
    Detect expiration date from uploaded medicine image
    """
    try:
        print("[DETECT_EXPIRY] Endpoint called")
        
        # Check if file was uploaded
        if 'file' not in request.files:
            return jsonify({
                "success": False,
                "message": "No file uploaded",
                "recommendation": "Please select an image file"
            }), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({
                "success": False,
                "message": "No file selected",
                "recommendation": "Please select an image file"
            }), 400
        
        # Save uploaded file
        filename = f"expiry_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{file.filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        print(f"[DETECT_EXPIRY] File saved: {filepath}")
        
        # Detect expiration date
        result = detect_expiration_date(filepath)
        
        # Clean up - delete the uploaded file
        try:
            os.remove(filepath)
            print(f"[DETECT_EXPIRY] Cleaned up file: {filepath}")
        except:
            pass
        
        print(f"[DETECT_EXPIRY] Result: {result}")
        return jsonify(result)
        
    except Exception as e:
        print(f"[DETECT_EXPIRY] Error: {e}")
        return jsonify({
            "success": False,
            "message": "Error processing image",
            "error": str(e),
            "recommendation": "Please try again with a clearer image"
        }), 500

# Health check endpoint
@app.route("/health")
def health():
    return jsonify({"status": "healthy", "timestamp": datetime.now().isoformat()})

# ------------------- RUN APP -------------------
if __name__ == "__main__":
    app.run(debug=True)
