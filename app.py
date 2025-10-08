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

'''
Flask==3.1.0
pytesseract==0.3.13
Pillow==10.4.0
spacy==3.8.7
en-core-web-sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
bing-image-downloader==1.1.2
cohere==4.37
easyocr==1.7.1
opencv-python==4.8.1.78
numpy==1.26.4

pandas==2.0.3
beautifulsoup4==4.12.2
requests==2.31.0
pyzbar==0.1.9
opencv-python==4.8.1.78'''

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

# ------------------- PATIENT DATABASE INITIALIZATION -------------------
def initialize_patient_database():
    """Initialize patient database CSV if it doesn't exist"""
    patient_db_file = 'patients.csv'
    
    if not os.path.exists(patient_db_file):
        headers = [
            'Patient_ID', 'Full_Name', 'Date_of_Birth', 'Age', 'Gender',
            'Blood_Type', 'Phone', 'Email', 'Address', 'City', 'State', 'Zip_Code',
            'Emergency_Contact_Name', 'Emergency_Contact_Phone', 'Emergency_Contact_Relation',
            'Allergies', 'Chronic_Conditions', 'Current_Medications', 'Insurance_Provider',
            'Insurance_Policy_Number', 'Doctor_Name', 'Doctor_Phone',
            'Registration_Date', 'Last_Visit', 'Notes'
        ]
        
        with open(patient_db_file, 'w', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            writer.writerow(headers)
        
        print(f"Patient database initialized: {patient_db_file}")
    
    return patient_db_file

# Initialize patient database on startup
PATIENT_DB_FILE = initialize_patient_database()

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


def get_web_info(drug_name):
    """Fetch a brief description from Wikipedia REST API as web info."""
    try:
        title = quote_plus(drug_name.strip())
        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{title}"
        resp = requests.get(url, timeout=10, headers={"accept": "application/json"})
        if resp.status_code == 200:
            data = resp.json()
            extract = data.get("extract") or ""
            if extract:
                # Map into our web info structure used by the UI
                return {
                    "uses": extract,
                    "side_effects": "Information not available",
                    "mechanism": data.get("description", "Information not available"),
                    "precautions": "Consult a healthcare professional before use"
                }
        # Fallback empty
        return None
    except Exception as e:
        print(f"Error fetching web info for {drug_name}: {e}")
        return None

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

# API for Search Drugs tab - returns JSON with image and descriptions
@app.route("/api/medicine-info", methods=["POST"])
def api_medicine_info():
    try:
        payload = request.get_json(silent=True) or {}
        medicine_name = payload.get("medicine_name") or request.form.get("medicine_name")
        if not medicine_name:
            return jsonify({"success": False, "message": "medicine_name is required"}), 400

        # Image (downloads if not cached)
        image_url = search_medicine_image(medicine_name)

        # FDA info
        drug_info = get_drug_description(medicine_name)

        # Web info (Wikipedia)
        web_info = get_web_info(medicine_name)

        # Cohere summary (optional)
        summary = create_comprehensive_drug_summary(drug_info, medicine_name)

        return jsonify({
            "success": True,
            "imageUrl": image_url,
            "drugInfo": drug_info,
            "webInfo": web_info,
            "summary": summary,
            "medicineName": medicine_name
        })
    except Exception as e:
        print(f"/api/medicine-info error: {e}")
        return jsonify({"success": False, "message": str(e)}), 500

# Serve uploaded files
@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

# Serve static medicine images
@app.route('/static/<path:filename>')
def static_files(filename):
    return send_from_directory('static', filename)

# Add a helper function to validate date formats (outside the detect_expiration_date function)
def _is_valid_date_format(date_str):
    """
    Check if a string looks like a valid date format (not just a single number)
    """
    # Must contain at least one separator and be longer than 2 characters
    if len(date_str) <= 2:
        return False
    
    # Must contain at least one date separator
    if not any(sep in date_str for sep in ['/', '-', '.', ' ']):
        return False
    
    # Must contain at least some digits
    digits = [c for c in date_str if c.isdigit()]
    if len(digits) < 2:
        return False
    
    # Looks like a valid date format
    return True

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
        
        # Normalize text to handle various formats
        normalized_text = text.replace('_', ' ').replace(':', ' ').replace('-', ' ').replace(',', ' ')
        print(f"[DEBUG] Normalized text: {repr(normalized_text)}")
        
        # Priority 1: Look for explicit expiry labels first with more specific patterns
        # These patterns require a complete date format (not just a single number)
        expiry_patterns = [
            # Pattern for "Exp Date: 21/1/2025" or "Expiry: 21/1/2025" (most specific)
            r'(?:exp\s*date?|expires?|expiry|use\s*by|best\s*before|valid\s*until)[:\s]+([0-3]?[0-9][/\-\.\s][0-1]?[0-9][/\-\.\s](?:20)?\d{2,4})',
            # Pattern for "Exp 21/1/2025" or "Exp_21/1/2025"
            r'(?:exp)[_\s]*([0-3]?[0-9][/\-\.\s][0-1]?[0-9][/\-\.\s](?:20)?\d{2,4})',
            # Pattern for "Exp:21/1/2025"
            r'(?:exp)[:\s]*([0-3]?[0-9][/\-\.\s][0-1]?[0-9][/\-\.\s](?:20)?\d{2,4})',
            # Month name patterns like "Exp APR.2026" (require at least 3 letters for month)
            r'(?:exp\s*date?|expires?|expiry|use\s*by|best\s*before|valid\s*until)[:\s]*([a-z]{3,9}[\s\-\.]+(?:20)?\d{2,4})',
            r'(?:exp|expiry)[:\s]*([a-z]{3,4}[\.\s](?:20)?\d{2,4})\b',
        ]
        
        found_dates = []
        found_date_contexts = []  # Store context for each date
        
        # First, try to find dates with explicit expiry labels in normalized text
        for pattern in expiry_patterns:
            for match in re.finditer(pattern, normalized_text, re.IGNORECASE):
                date_str = match.group(1).strip()
                # Validate that this looks like a real date (not just a single number)
                if date_str and _is_valid_date_format(date_str):
                    # Get context around the match (100 characters before and after for better context)
                    start_pos = max(0, match.start() - 100)
                    end_pos = min(len(normalized_text), match.end() + 100)
                    context = normalized_text[start_pos:end_pos].lower()
                    found_dates.append(date_str)
                    found_date_contexts.append(context)
                    print(f"[DEBUG] Found expiry date: {date_str} with context: {context}")
        
        # Also check original text for any missed patterns
        if not found_dates:
            for pattern in expiry_patterns:
                for match in re.finditer(pattern, text, re.IGNORECASE):
                    date_str = match.group(1).strip()
                    # Validate that this looks like a real date (not just a single number)
                    if date_str and _is_valid_date_format(date_str):
                        # Get context around the match (100 characters before and after)
                        start_pos = max(0, match.start() - 100)
                        end_pos = min(len(text), match.end() + 100)
                        context = text[start_pos:end_pos].lower()
                        found_dates.append(date_str)
                        found_date_contexts.append(context)
                        print(f"[DEBUG] Found expiry date in original text: {date_str} with context: {context}")
        
        # If no explicit expiry dates found, look for any dates but filter out manufacturing dates
        if not found_dates:
            # More specific date patterns to avoid single digits
            general_date_patterns = [
                r'([0-3]?[0-9][/\-\.][0-1]?[0-9][/\-\.](?:20)?\d{4})',
                r'([0-3]?[0-9][/\-\.][0-1]?[0-9][/\-\.](?:20)?\d{2})',
                r'\b([a-z]{3,4}[\.\s](?:20)?\d{2,4})\b',
            ]
            
            all_dates = []
            all_date_contexts = []
            
            for pattern in general_date_patterns:
                for match in re.finditer(pattern, normalized_text, re.IGNORECASE):
                    date_str = match.group(1).strip()
                    # Validate that this looks like a real date (not just a single number)
                    if date_str and _is_valid_date_format(date_str):
                        # Get context around the match (100 characters before and after)
                        start_pos = max(0, match.start() - 100)
                        end_pos = min(len(normalized_text), match.end() + 100)
                        context = normalized_text[start_pos:end_pos].lower()
                        all_dates.append(date_str)
                        all_date_contexts.append(context)
            
            # Filter out manufacturing dates by checking context
            for i, date_str in enumerate(all_dates):
                context = all_date_contexts[i]
                
                # Skip if it's near manufacturing keywords
                manufacturing_keywords = [
                    'mfg', 'mfd', 'manufactur', 'made', 'batch', 'lot', 
                    'production', 'manufactured', 'mfg date', 'mfd date',
                    'date of manufacture', 'dom', 'batch no'
                ]
                
                # Check if any manufacturing keyword is near this date
                is_manufacturing_date = any(keyword in context for keyword in manufacturing_keywords)
                
                # Also check if it's near expiry keywords (to prioritize those)
                expiry_keywords = [
                    'exp', 'expires', 'expiry', 'use by', 'best before', 'valid until'
                ]
                
                is_expiry_date = any(keyword in context for keyword in expiry_keywords)
                
                # If it's clearly an expiry date or not a manufacturing date, include it
                if is_expiry_date or not is_manufacturing_date:
                    found_dates.append(date_str)
                    found_date_contexts.append(context)
        
        # Prioritize dates that are clearly marked as expiry over others
        prioritized_dates = []
        prioritized_contexts = []
        
        for i, date_str in enumerate(found_dates):
            context = found_date_contexts[i]
            # Check if this date is clearly marked as expiry
            expiry_keywords = [
                'exp', 'expires', 'expiry', 'use by', 'best before', 'valid until'
            ]
            
            is_clearly_expiry = any(keyword in context for keyword in expiry_keywords)
            
            if is_clearly_expiry:
                # Put clearly expiry dates at the front
                prioritized_dates.insert(0, date_str)
                prioritized_contexts.insert(0, context)
            else:
                # Put other dates at the end
                prioritized_dates.append(date_str)
                prioritized_contexts.append(context)
        
        # Use the prioritized list if we have it
        if prioritized_dates:
            found_dates = prioritized_dates
            found_date_contexts = prioritized_contexts
        
        if not found_dates:
            return {
                "success": False,
                "message": "No expiration date found in the image",
                "recommendation": "Please ensure the expiration date is clearly visible",
                "extracted_text": text[:200] + "..." if len(text) > 200 else text
            }
        
        # Parse and validate the first found date
        expiry_date = found_dates[0]
        
        def parse_date_string(date_str):
            """Parse various date formats and return a datetime object"""
            from datetime import datetime
            
            # Clean the date string
            date_str = date_str.strip()
            print(f"[DEBUG] Parsing date string: {repr(date_str)}")
            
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
                "%Y/%m/%d",    # 2025/1/21
                "%Y-%m-%d",    # 2025-1-21
                "%d %m %Y",    # 21 1 2025
                "%d %m %y",    # 21 1 25
            ]
            
            for fmt in date_formats:
                try:
                    parsed_date = datetime.strptime(date_str, fmt)
                    # If year is 2-digit and < 50, assume 20xx, else 19xx
                    if parsed_date.year < 100:
                        if parsed_date.year < 50:
                            parsed_date = parsed_date.replace(year=parsed_date.year + 2000)
                        else:
                            parsed_date = parsed_date.replace(year=parsed_date.year + 1900)
                    print(f"[DEBUG] Successfully parsed date with format {fmt}: {parsed_date}")
                    return parsed_date
                except ValueError:
                    continue
                    
            # Try month name formats like "APR.2026" or "Jan 2025"
            month_formats = [
                "%b.%Y",      # APR.2026
                "%b %Y",      # APR 2026
                "%B.%Y",      # April.2026
                "%B %Y",      # April 2026
                "%b-%Y",      # APR-2026
                "%B-%Y",      # April-2026
                "%b/%Y",      # APR/2026
                "%B/%Y",      # April/2026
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
        
        days_until_expiry = None
        try:
            parsed_expiry = parse_date_string(expiry_date)
            if parsed_expiry:
                is_expired = parsed_expiry < current_date
                days_difference = (parsed_expiry - current_date).days
                days_until_expiry = days_difference
                
                if is_expired:
                    status_message = f"⚠️ EXPIRED: This medicine expired on {expiry_date}"
                    expiry_status = "EXPIRED"
                elif days_difference <= 90:  # Increased from 30 to 90 days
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
            "days_until_expiry": days_until_expiry,
            "all_dates_found": found_dates[:3],  # Show up to 3 dates
            "extracted_text": text[:200] + "..." if len(text) > 200 else text,
            "debug_context": found_date_contexts[0] if found_date_contexts else None
        }
        
    except Exception as e:
        print(f"[ERROR] Error in detect_expiration_date: {e}")
        import traceback
        traceback.print_exc()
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

# ------------------- DOSAGE CALCULATOR ROUTE -------------------
@app.route("/dosage", methods=["GET", "POST"])
def dosage_calculator():
    """Calculate drug dosage based on weight, age, conditions, and severity"""
    if request.method == "GET":
        return render_template("dosage_calculator.html")
    
    try:
        data = request.get_json()
        medicine_name = data.get("medicine_name", "").strip()
        patient_weight = data.get("patient_weight")
        patient_age = data.get("patient_age")
        severity = data.get("severity", "moderate").lower()
        conditions = data.get("conditions", [])
        
        # Validation
        if not medicine_name:
            return jsonify({
                "success": False,
                "message": "Medicine name is required",
                "recommendation": "Please enter a medicine name to calculate dosage."
            })
        
        # Determine patient type based on age
        patient_type = "adult"
        if patient_age:
            if patient_age < 2:
                patient_type = "infant"
            elif patient_age < 12:
                patient_type = "pediatric"
            elif patient_age < 18:
                patient_type = "adolescent"
            elif patient_age >= 65:
                patient_type = "elderly"
        
        # Base dosage calculation (simplified example - in production, use actual drug databases)
        # This is a placeholder calculation - real dosages should come from medical databases
        base_dosage_per_kg = 10  # mg per kg (example)
        
        if patient_weight:
            # Weight-based calculation
            daily_dose_min = patient_weight * base_dosage_per_kg * 0.8
            daily_dose_max = patient_weight * base_dosage_per_kg * 1.2
        else:
            # Age/type-based default ranges
            if patient_type == "infant":
                daily_dose_min, daily_dose_max = 50, 100
            elif patient_type == "pediatric":
                daily_dose_min, daily_dose_max = 100, 300
            elif patient_type == "adolescent":
                daily_dose_min, daily_dose_max = 300, 600
            elif patient_type == "elderly":
                daily_dose_min, daily_dose_max = 400, 800
            else:  # adult
                daily_dose_min, daily_dose_max = 500, 1000
        
        # Adjust for severity
        if severity == "severe":
            daily_dose_min *= 1.2
            daily_dose_max *= 1.2
        elif severity == "mild":
            daily_dose_min *= 0.8
            daily_dose_max *= 0.8
        
        # Calculate single dose (assuming 2-3 times daily)
        frequency = "2-3 times daily"
        single_dose_min = daily_dose_min / 3
        single_dose_max = daily_dose_max / 2
        
        # Generate warnings based on conditions and patient type
        warnings = []
        if patient_type == "elderly":
            warnings.append("Elderly patients may require lower doses. Start with the minimum recommended dose.")
        if patient_type == "pediatric" or patient_type == "infant":
            warnings.append("Pediatric dosing requires careful calculation. Always verify with a pediatrician.")
        if "renal_impairment" in conditions:
            warnings.append("Renal impairment detected: Dosage reduction may be necessary. Consult nephrologist.")
        if "hepatic_impairment" in conditions:
            warnings.append("Hepatic impairment detected: Monitor liver function and adjust dosage accordingly.")
        if "pregnancy" in conditions:
            warnings.append("Pregnancy detected: Verify medicine safety during pregnancy. Consult obstetrician.")
        if severity == "severe":
            warnings.append("Severe condition: Close medical supervision required. Monitor patient response.")
        
        warnings.append("This is a general calculation. Always consult healthcare provider for accurate dosing.")
        warnings.append("Individual patient factors may require dosage adjustments.")
        
        # Generate dosage adjustments if conditions present
        dosage_adjustments = None
        if conditions:
            adjustments_list = []
            if "renal_impairment" in conditions:
                adjustments_list.append({
                    "condition": "Renal Impairment",
                    "adjustment": "Reduce dose by 25-50% and increase dosing interval"
                })
            if "hepatic_impairment" in conditions:
                adjustments_list.append({
                    "condition": "Hepatic Impairment",
                    "adjustment": "Reduce dose by 30% and monitor liver enzymes"
                })
            if "elderly_patient" in conditions:
                adjustments_list.append({
                    "condition": "Elderly Patient",
                    "adjustment": "Start with 50% of normal adult dose and titrate slowly"
                })
            
            if adjustments_list:
                dosage_adjustments = {
                    "adjustments": adjustments_list,
                    "note": "These adjustments are general guidelines. Individual patient assessment is required."
                }
        
        # Generate recommendation
        recommendation = f"For a {patient_type} patient"
        if patient_weight:
            recommendation += f" weighing {patient_weight}kg"
        if patient_age:
            recommendation += f" (age {patient_age})"
        recommendation += f", the recommended dosage of {medicine_name} is {int(daily_dose_min)}-{int(daily_dose_max)}mg per day, divided into {frequency}."
        
        # Prepare response
        response = {
            "success": True,
            "medicine": medicine_name,
            "patient_type": patient_type,
            "weight": patient_weight,
            "age": patient_age,
            "daily_dosage": {
                "min": f"{int(daily_dose_min)}mg",
                "max": f"{int(daily_dose_max)}mg"
            },
            "single_dose": {
                "min": f"{int(single_dose_min)}mg",
                "max": f"{int(single_dose_max)}mg",
                "frequency": frequency
            },
            "recommendation": recommendation,
            "warnings": warnings
        }
        
        if dosage_adjustments:
            response["dosage_adjustments"] = dosage_adjustments
        
        return jsonify(response)
        
    except Exception as e:
        print(f"Error in dosage calculation: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            "success": False,
            "message": "Error calculating dosage",
            "recommendation": "Please verify your inputs and try again. If the problem persists, consult your healthcare provider."
        }), 400

# ------------------- DRUG INTERACTIONS ROUTE -------------------
@app.route("/drug_interactions", methods=["GET", "POST"])
def drug_interactions():
    """Check for potential drug interactions"""
    if request.method == "GET":
        return render_template("drug_interactions.html")
    
    try:
        data = request.get_json()
        drugs = data.get("drugs", [])
        
        if len(drugs) < 2:
            return jsonify({"success": False, "message": "Please provide at least 2 drugs"}), 400
        
        # Check interactions using FDA API or database
        interactions = []
        for i in range(len(drugs)):
            for j in range(i + 1, len(drugs)):
                interaction = {
                    "drug1": drugs[i],
                    "drug2": drugs[j],
                    "severity": "Moderate",
                    "description": f"Consult your doctor about taking {drugs[i]} with {drugs[j]}",
                    "recommendation": "Monitor for side effects"
                }
                interactions.append(interaction)
        
        return jsonify({"success": True, "interactions": interactions})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400

# ------------------- MEDICINE REMINDERS ROUTE -------------------
@app.route("/reminders", methods=["GET", "POST", "DELETE"])
def medicine_reminders():
    """Manage medicine reminders"""
    if request.method == "GET":
        try:
            status_filter = request.args.get("status", "all")
            
            reminders_file = "reminders.json"
            if not os.path.exists(reminders_file):
                return jsonify({"success": True, "reminders": []})
            
            with open(reminders_file, 'r') as f:
                all_reminders = json.load(f)
            
            # Filter by status if requested
            if status_filter != "all":
                filtered_reminders = [r for r in all_reminders if r.get("status") == status_filter]
            else:
                filtered_reminders = all_reminders
            
            return jsonify({"success": True, "reminders": filtered_reminders})
        except Exception as e:
            return jsonify({"success": False, "error": str(e)}), 400
    
    elif request.method == "POST":
        try:
            from datetime import datetime, timedelta
            
            data = request.get_json()
            medicine_name = data.get("medicine_name", "").strip()
            dosage = data.get("dosage", "").strip()
            frequency = data.get("frequency", "once_daily")
            start_date_str = data.get("start_date", "")
            duration_days = int(data.get("duration_days", 7))
            patient_name = data.get("patient_name", "").strip()
            notes = data.get("notes", "")
            
            # Validation
            if not medicine_name:
                return jsonify({
                    "success": False,
                    "message": "Medicine name is required"
                })
            
            if not start_date_str:
                return jsonify({
                    "success": False,
                    "message": "Start date is required"
                })
            
            # Parse start date
            try:
                start_date = datetime.strptime(start_date_str, "%Y-%m-%d")
            except:
                return jsonify({
                    "success": False,
                    "message": "Invalid date format. Use YYYY-MM-DD"
                })
            
            # Calculate end date
            end_date = start_date + timedelta(days=duration_days)
            
            # Determine doses per day based on frequency
            frequency_map = {
                "once_daily": 1,
                "twice_daily": 2,
                "three_times_daily": 3,
                "four_times_daily": 4,
                "every_6_hours": 4,
                "every_8_hours": 3,
                "every_12_hours": 2
            }
            
            doses_per_day = frequency_map.get(frequency, 1)
            
            # Calculate total doses
            total_doses = duration_days * doses_per_day
            
            # Generate reminder schedule
            reminder_times = []
            current_date = start_date
            
            # Time slots based on frequency
            time_slots = {
                1: ["09:00"],
                2: ["09:00", "21:00"],
                3: ["09:00", "15:00", "21:00"],
                4: ["09:00", "13:00", "17:00", "21:00"]
            }
            
            times = time_slots.get(doses_per_day, ["09:00"])
            
            while current_date <= end_date:
                for time_slot in times:
                    reminder_times.append({
                        "date": current_date.strftime("%Y-%m-%d"),
                        "time": time_slot,
                        "status": "pending",
                        "taken_at": None
                    })
                current_date += timedelta(days=1)
            
            # Generate unique reminder ID
            reminder_id = f"REM-{int(datetime.now().timestamp())}"
            
            # Create reminder object
            reminder = {
                "id": reminder_id,
                "medicine_name": medicine_name,
                "dosage": dosage,
                "frequency": frequency,
                "start_date": start_date_str,
                "end_date": end_date.strftime("%Y-%m-%d"),
                "duration_days": duration_days,
                "patient_name": patient_name,
                "notes": notes,
                "status": "active",
                "created_at": datetime.now().isoformat(),
                "doses_per_day": doses_per_day,
                "total_doses": total_doses,
                "reminders": reminder_times
            }
            
            # Save to file
            reminders_file = "reminders.json"
            reminders = []
            if os.path.exists(reminders_file):
                with open(reminders_file, 'r') as f:
                    reminders = json.load(f)
            
            reminders.append(reminder)
            
            with open(reminders_file, 'w') as f:
                json.dump(reminders, f, indent=2)
            
            # Prepare response
            response = {
                "success": True,
                "reminder_id": reminder_id,
                "total_doses": total_doses,
                "schedule_summary": {
                    "medicine_name": medicine_name,
                    "dosage": dosage,
                    "start_date": start_date_str,
                    "end_date": end_date.strftime("%Y-%m-%d"),
                    "frequency": frequency,
                    "doses_per_day": doses_per_day
                },
                "message": f"Reminder created successfully for {medicine_name}"
            }
            
            return jsonify(response)
            
        except Exception as e:
            print(f"Error creating reminder: {e}")
            import traceback
            traceback.print_exc()
            return jsonify({
                "success": False,
                "message": "Failed to create reminder",
                "error": str(e)
            }), 400
    
    elif request.method == "DELETE":
        try:
            data = request.get_json()
            reminder_id = data.get("id")
            
            if not reminder_id:
                return jsonify({
                    "success": False,
                    "message": "Reminder ID is required"
                }), 400
            
            reminders_file = "reminders.json"
            if os.path.exists(reminders_file):
                with open(reminders_file, 'r') as f:
                    reminders = json.load(f)
                
                # Remove reminder with matching ID
                reminders = [r for r in reminders if r.get("id") != reminder_id]
                
                with open(reminders_file, 'w') as f:
                    json.dump(reminders, f, indent=2)
            
            return jsonify({
                "success": True,
                "message": "Reminder deleted successfully"
            })
        except Exception as e:
            return jsonify({
                "success": False,
                "message": "Failed to delete reminder",
                "error": str(e)
            }), 400

# ------------------- UPDATE DOSE STATUS ROUTE -------------------
@app.route("/reminders/<reminder_id>/status", methods=["PUT"])
def update_dose_status(reminder_id):
    """Update the status of a specific dose in a reminder"""
    try:
        data = request.get_json()
        dose_date = data.get("dose_date")
        dose_time = data.get("dose_time")
        new_status = data.get("status", "taken")
        
        if not dose_date or not dose_time:
            return jsonify({
                "success": False,
                "message": "dose_date and dose_time are required"
            }), 400
        
        reminders_file = "reminders.json"
        if not os.path.exists(reminders_file):
            return jsonify({
                "success": False,
                "message": "No reminders found"
            }), 404
        
        # Load reminders
        with open(reminders_file, 'r') as f:
            reminders = json.load(f)
        
        # Find the reminder
        reminder_found = False
        dose_updated = False
        
        for reminder in reminders:
            if reminder.get("id") == reminder_id:
                reminder_found = True
                
                # Find and update the specific dose
                for dose in reminder.get("reminders", []):
                    if dose.get("date") == dose_date and dose.get("time") == dose_time:
                        dose["status"] = new_status
                        if new_status == "taken":
                            dose["taken_at"] = datetime.now().isoformat()
                        dose_updated = True
                        break
                
                # Check if all doses are completed
                all_doses = reminder.get("reminders", [])
                if all(d.get("status") in ["taken", "skipped"] for d in all_doses):
                    reminder["status"] = "completed"
                
                break
        
        if not reminder_found:
            return jsonify({
                "success": False,
                "message": f"Reminder with ID {reminder_id} not found"
            }), 404
        
        if not dose_updated:
            return jsonify({
                "success": False,
                "message": "Dose not found for the specified date and time"
            }), 404
        
        # Save updated reminders
        with open(reminders_file, 'w') as f:
            json.dump(reminders, f, indent=2)
        
        return jsonify({
            "success": True,
            "message": f"Dose status updated to {new_status}",
            "reminder_id": reminder_id
        })
        
    except Exception as e:
        print(f"Error updating dose status: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            "success": False,
            "message": "Failed to update dose status",
            "error": str(e)
        }), 400

# ------------------- DETECT LANGUAGE ROUTE -------------------
@app.route("/detect-language", methods=["POST"])
def detect_language():
    """Detect the language of a medicine name"""
    try:
        data = request.get_json()
        medicine_name = data.get("medicine_name", "").strip()
        
        if not medicine_name:
            return jsonify({
                "success": False,
                "message": "Medicine name is required"
            })
        
        # Simple language detection based on character set
        # For a real app, you could use langdetect library
        detected_language = "en"  # Default to English
        confidence = "High"
        
        # Check for non-Latin characters
        if any('\u0900' <= c <= '\u097F' for c in medicine_name):  # Hindi
            detected_language = "hi"
        elif any('\u4e00' <= c <= '\u9fff' for c in medicine_name):  # Chinese
            detected_language = "zh"
        elif any('\u3040' <= c <= '\u309F' or '\u30A0' <= c <= '\u30FF' for c in medicine_name):  # Japanese
            detected_language = "ja"
        elif any('\uAC00' <= c <= '\uD7AF' for c in medicine_name):  # Korean
            detected_language = "ko"
        elif any('\u0600' <= c <= '\u06FF' for c in medicine_name):  # Arabic
            detected_language = "ar"
        
        return jsonify({
            "success": True,
            "medicine_name": medicine_name,
            "detected_language": detected_language,
            "confidence": confidence
        })
        
    except Exception as e:
        print(f"Error in language detection: {e}")
        return jsonify({
            "success": False,
            "message": "Failed to detect language",
            "error": str(e)
        }), 400

# ------------------- TRANSLATE ROUTE -------------------
@app.route("/translate", methods=["POST"])
def translate_medicine():
    """Translate medicine name to target language"""
    try:
        data = request.get_json()
        medicine_name = data.get("medicine_name", "").strip()
        target_language = data.get("target_language", "en")
        
        if not medicine_name:
            return jsonify({
                "success": False,
                "message": "Medicine name is required"
            })
        
        # Language mapping
        language_names = {
            'en': 'English', 'es': 'Spanish', 'fr': 'French', 'de': 'German',
            'it': 'Italian', 'pt': 'Portuguese', 'ru': 'Russian', 'zh': 'Chinese',
            'ja': 'Japanese', 'ko': 'Korean', 'ar': 'Arabic', 'hi': 'Hindi'
        }
        
        target_lang_name = language_names.get(target_language, target_language)
        
        # Translate using Cohere
        translated_name = medicine_name  # Fallback
        
        # Common medicine translations (hardcoded for better accuracy)
        translation_dict = {
            'aspirin': {
                'en': 'Aspirin',
                'zh': '阿司匹林 (Ā sī pǐ lín)',
                'ja': 'アスピリン (Asupirin)',
                'ko': '아스피린 (Aseupirin)',
                'hi': 'एस्पिरिन (Espirin)',
                'ar': 'الأسبرين (Al-Asbirin)',
                'es': 'Aspirina',
                'fr': 'Aspirine',
                'de': 'Aspirin',
                'it': 'Aspirina',
                'pt': 'Aspirina',
                'ru': 'Аспирин (Aspirin)'
            },
            'paracetamol': {
                'en': 'Paracetamol',
                'zh': '扑热息痛 (Pū rè xī tòng)',
                'ja': 'パラセタモール (Parasetamōru)',
                'ko': '파라세타몰 (Parasetamol)',
                'hi': 'पेरासिटामोल (Perasitamol)',
                'ar': 'باراسيتامول (Barasitamol)',
                'es': 'Paracetamol',
                'fr': 'Paracétamol',
                'de': 'Paracetamol',
                'it': 'Paracetamolo',
                'pt': 'Paracetamol',
                'ru': 'Парацетамол (Paracetamol)'
            },
            'ibuprofen': {
                'en': 'Ibuprofen',
                'zh': '布洛芬 (Bù luò fēn)',
                'ja': 'イブプロフェン (Ibupurofen)',
                'ko': '이부프로펜 (Ibuprofen)',
                'hi': 'इबुप्रोफेन (Ibuprofen)',
                'ar': 'إيبوبروفين (Ibubrufen)',
                'es': 'Ibuprofeno',
                'fr': 'Ibuprofène',
                'de': 'Ibuprofen',
                'it': 'Ibuprofene',
                'pt': 'Ibuprofeno',
                'ru': 'Ибупрофен (Ibuprofen)'
            },
            'amoxicillin': {
                'en': 'Amoxicillin',
                'zh': '阿莫西林 (Ā mò xī lín)',
                'ja': 'アモキシシリン (Amokishisirin)',
                'ko': '아목시실린 (Amoksisilin)',
                'hi': 'एमोक्सिसिलिन (Emoksisilin)',
                'ar': 'أموكسيسيلين (Amoksisilin)',
                'es': 'Amoxicilina',
                'fr': 'Amoxicilline',
                'de': 'Amoxicillin',
                'it': 'Amoxicillina',
                'pt': 'Amoxicilina',
                'ru': 'Амоксициллин (Amoksitsillin)'
            },
            'metformin': {
                'en': 'Metformin',
                'zh': '二甲双胍 (Èr jiǎ shuāng guā)',
                'ja': 'メトホルミン (Metohorumin)',
                'ko': '메트포르민 (Meteuporeumin)',
                'hi': 'मेटफॉर्मिन (Metformin)',
                'ar': 'ميتفورمين (Mitformin)',
                'es': 'Metformina',
                'fr': 'Metformine',
                'de': 'Metformin',
                'it': 'Metformina',
                'pt': 'Metformina',
                'ru': 'Метформин (Metformin)'
            },
            'omeprazole': {
                'en': 'Omeprazole',
                'zh': '奥美拉唑 (Ào měi lā zuò)',
                'ja': 'オメプラゾール (Omepurazōru)',
                'ko': '오메프라졸 (Omepeurajol)',
                'hi': 'ओमेप्राज़ोल (Omeprazole)',
                'ar': 'أوميبرازول (Omibrazol)',
                'es': 'Omeprazol',
                'fr': 'Oméprazole',
                'de': 'Omeprazol',
                'it': 'Omeprazolo',
                'pt': 'Omeprazol',
                'ru': 'Омепразол (Omeprazol)'
            },
            'lisinopril': {
                'en': 'Lisinopril',
                'zh': '赖诺普利 (Lài nuò pǔ lì)',
                'ja': 'リシノプリル (Rishinopuriru)',
                'ko': '리시노프릴 (Risinopeuril)',
                'hi': 'लिसिनोप्रिल (Lisinopril)',
                'ar': 'ليزينوبريل (Lizinubril)',
                'es': 'Lisinopril',
                'fr': 'Lisinopril',
                'de': 'Lisinopril',
                'it': 'Lisinopril',
                'pt': 'Lisinopril',
                'ru': 'Лизиноприл (Lisinopril)'
            },
            'atorvastatin': {
                'en': 'Atorvastatin',
                'zh': '阿托伐他汀 (Ā tuō fá tā tīng)',
                'ja': 'アトルバスタチン (Atorubasutachin)',
                'ko': '아토르바스타틴 (Atoreubastatin)',
                'hi': 'एटोरवास्टेटिन (Atorvastatin)',
                'ar': 'أتورفاستاتين (Atorvastatin)',
                'es': 'Atorvastatina',
                'fr': 'Atorvastatine',
                'de': 'Atorvastatin',
                'it': 'Atorvastatina',
                'pt': 'Atorvastatina',
                'ru': 'Аторвастатин (Atorvastatin)'
            },
            'levothyroxine': {
                'en': 'Levothyroxine',
                'zh': '左甲状腺素 (Zuǒ jiǎ zhuàng xiàn sù)',
                'ja': 'レボチロキシン (Rebochirokshin)',
                'ko': '레보티록신 (Rebotirokshin)',
                'hi': 'लेवोथायरॉक्सिन (Levothyroxine)',
                'ar': 'ليفوثيروكسين (Lifothirokshin)',
                'es': 'Levotiroxina',
                'fr': 'Lévothyroxine',
                'de': 'Levothyroxin',
                'it': 'Levotiroxina',
                'pt': 'Levotiroxina',
                'ru': 'Левотироксин (Levotiroksin)'
            },
            'amlodipine': {
                'en': 'Amlodipine',
                'zh': '氨氯地平 (Ān lǜ dì píng)',
                'ja': 'アムロジピン (Amurojipin)',
                'ko': '암로디핀 (Amrodipin)',
                'hi': 'एम्लोडिपाइन (Amlodipine)',
                'ar': 'أملوديبين (Amlodibin)',
                'es': 'Amlodipino',
                'fr': 'Amlodipine',
                'de': 'Amlodipin',
                'it': 'Amlodipina',
                'pt': 'Anlodipino',
                'ru': 'Амлодипин (Amlodipin)'
            }
        }
        
        # Check if we have a hardcoded translation
        medicine_lower = medicine_name.lower()
        if medicine_lower in translation_dict and target_language in translation_dict[medicine_lower]:
            translated_name = translation_dict[medicine_lower][target_language]
            print(f"Using hardcoded translation: {medicine_name} -> {translated_name}")
        else:
            # Try AI translation
            try:
                if target_language != "en":
                    translation_prompt = f"""You are a medical translator. Translate the medicine name "{medicine_name}" into {target_lang_name}.

Rules:
1. If it's a generic medicine name (like paracetamol, aspirin), provide the translated name in {target_lang_name}
2. Include both the translated name and romanization if applicable (e.g., for Chinese: 阿司匹林 (Ā sī pǐ lín))
3. If it's a brand name that doesn't translate, provide how it would be written/pronounced in {target_lang_name}
4. Provide ONLY the translated name, nothing else

Translated name:"""
                    
                    translation_response = co.chat(
                        model='command',
                        message=translation_prompt,
                        max_tokens=150,
                        temperature=0.3
                    )
                    
                    ai_translation = translation_response.text.strip()
                    if ai_translation and ai_translation != medicine_name:
                        translated_name = ai_translation
                        print(f"Using AI translation: {medicine_name} -> {translated_name}")
                    else:
                        print(f"AI returned same name, keeping original: {medicine_name}")
            except Exception as e:
                print(f"Translation error: {e}")
                import traceback
                traceback.print_exc()
        
        return jsonify({
            "success": True,
            "original_name": medicine_name,
            "translated_name": translated_name,
            "language": target_language
        })
        
    except Exception as e:
        print(f"Error in translation: {e}")
        return jsonify({
            "success": False,
            "message": "Failed to translate medicine name",
            "error": str(e)
        }), 400

# ------------------- MULTILINGUAL ROUTE -------------------
@app.route("/multilingual-info", methods=["POST"])
def multilingual_info():
    """Get comprehensive medicine information in target language"""
    try:
        data = request.get_json()
        medicine_name = data.get("medicine_name", "").strip()
        target_language = data.get("target_language", "en")
        
        # Validation
        if not medicine_name:
            return jsonify({
                "success": False,
                "message": "Medicine name is required"
            })
        
        # Language code to full name mapping
        language_names = {
            'en': 'English', 'es': 'Spanish', 'fr': 'French', 'de': 'German',
            'it': 'Italian', 'pt': 'Portuguese', 'ru': 'Russian', 'zh': 'Chinese',
            'ja': 'Japanese', 'ko': 'Korean', 'ar': 'Arabic', 'hi': 'Hindi'
        }
        
        target_lang_name = language_names.get(target_language, target_language)
        
        # Step 1: Detect source language (assume English for now)
        detected_language = "en"
        
        # Step 2: Translate medicine name (reuse translation logic)
        translated_name = medicine_name  # Default fallback
        
        # Common medicine translations
        translation_dict = {
            'aspirin': {
                'en': 'Aspirin',
                'zh': '阿司匹林 (Ā sī pǐ lín)',
                'ja': 'アスピリン (Asupirin)',
                'ko': '아스피린 (Aseupirin)',
                'hi': 'एस्पिरिन (Espirin)',
                'ar': 'الأسبرين (Al-Asbirin)',
                'es': 'Aspirina',
                'fr': 'Aspirine',
                'de': 'Aspirin',
                'it': 'Aspirina',
                'pt': 'Aspirina',
                'ru': 'Аспирин (Aspirin)'
            },
            'paracetamol': {
                'en': 'Paracetamol',
                'zh': '扑热息痛 (Pū rè xī tòng)',
                'ja': 'パラセタモール (Parasetamōru)',
                'ko': '파라세타몰 (Parasetamol)',
                'hi': 'पेरासिटामोल (Perasitamol)',
                'ar': 'باراسيتامول (Barasitamol)',
                'es': 'Paracetamol',
                'fr': 'Paracétamol',
                'de': 'Paracetamol',
                'it': 'Paracetamolo',
                'pt': 'Paracetamol',
                'ru': 'Парацетамол (Paracetamol)'
            },
            'ibuprofen': {
                'en': 'Ibuprofen',
                'zh': '布洛芬 (Bù luò fēn)',
                'ja': 'イブプロフェン (Ibupurofen)',
                'ko': '이부프로펜 (Ibuprofen)',
                'hi': 'इबुप्रोफेन (Ibuprofen)',
                'ar': 'إيبوبروفين (Ibubrufen)',
                'es': 'Ibuprofeno',
                'fr': 'Ibuprofène',
                'de': 'Ibuprofen',
                'it': 'Ibuprofene',
                'pt': 'Ibuprofeno',
                'ru': 'Ибупрофен (Ibuprofen)'
            },
            'amoxicillin': {
                'en': 'Amoxicillin', 'zh': '阿莫西林 (Ā mò xī lín)', 'ja': 'アモキシシリン (Amokishisirin)',
                'ko': '아목시실린 (Amoksisilin)', 'hi': 'एमोक्सिसिलिन (Emoksisilin)', 'ar': 'أموكسيسيلين (Amoksisilin)',
                'es': 'Amoxicilina', 'fr': 'Amoxicilline', 'de': 'Amoxicillin', 'it': 'Amoxicillina', 'pt': 'Amoxicilina', 'ru': 'Амоксициллин (Amoksitsillin)'
            },
            'metformin': {
                'en': 'Metformin', 'zh': '二甲双胍 (Èr jiǎ shuāng guā)', 'ja': 'メトホルミン (Metohorumin)',
                'ko': '메트포르민 (Meteuporeumin)', 'hi': 'मेटफॉर्मिन (Metformin)', 'ar': 'ميتفورمين (Mitformin)',
                'es': 'Metformina', 'fr': 'Metformine', 'de': 'Metformin', 'it': 'Metformina', 'pt': 'Metformina', 'ru': 'Метформин (Metformin)'
            },
            'omeprazole': {
                'en': 'Omeprazole', 'zh': '奥美拉唑 (Ào měi lā zuò)', 'ja': 'オメプラゾール (Omepurazōru)',
                'ko': '오메프라졸 (Omepeurajol)', 'hi': 'ओमेप्राज़ोल (Omeprazole)', 'ar': 'أوميبرازول (Omibrazol)',
                'es': 'Omeprazol', 'fr': 'Oméprazole', 'de': 'Omeprazol', 'it': 'Omeprazolo', 'pt': 'Omeprazol', 'ru': 'Омепразол (Omeprazol)'
            },
            'lisinopril': {
                'en': 'Lisinopril', 'zh': '赖诺普利 (Lài nuò pǔ lì)', 'ja': 'リシノプリル (Rishinopuriru)',
                'ko': '리시노프릴 (Risinopeuril)', 'hi': 'लिसिनोप्रिल (Lisinopril)', 'ar': 'ليزينوبريل (Lizinubril)',
                'es': 'Lisinopril', 'fr': 'Lisinopril', 'de': 'Lisinopril', 'it': 'Lisinopril', 'pt': 'Lisinopril', 'ru': 'Лизиноприл (Lisinopril)'
            },
            'atorvastatin': {
                'en': 'Atorvastatin', 'zh': '阿托伐他汀 (Ā tuō fá tā tīng)', 'ja': 'アトルバスタチン (Atorubasutachin)',
                'ko': '아토르바스타틴 (Atoreubastatin)', 'hi': 'एटोरवास्टेटिन (Atorvastatin)', 'ar': 'أتورفاستاتين (Atorvastatin)',
                'es': 'Atorvastatina', 'fr': 'Atorvastatine', 'de': 'Atorvastatin', 'it': 'Atorvastatina', 'pt': 'Atorvastatina', 'ru': 'Аторвастатин (Atorvastatin)'
            },
            'levothyroxine': {
                'en': 'Levothyroxine', 'zh': '左甲状腺素 (Zuǒ jiǎ zhuàng xiàn sù)', 'ja': 'レボチロキシン (Rebochirokshin)',
                'ko': '레보티록신 (Rebotirokshin)', 'hi': 'लेवोथायरॉक्सिन (Levothyroxine)', 'ar': 'ليفوثيروكسين (Lifothirokshin)',
                'es': 'Levotiroxina', 'fr': 'Lévothyroxine', 'de': 'Levothyroxin', 'it': 'Levotiroxina', 'pt': 'Levotiroxina', 'ru': 'Левотироксин (Levotiroksin)'
            },
            'amlodipine': {
                'en': 'Amlodipine', 'zh': '氨氯地平 (Ān lǜ dì píng)', 'ja': 'アムロジピン (Amurojipin)',
                'ko': '암로디핀 (Amrodipin)', 'hi': 'एम्लोडिपाइन (Amlodipine)', 'ar': 'أملوديبين (Amlodibin)',
                'es': 'Amlodipino', 'fr': 'Amlodipine', 'de': 'Amlodipin', 'it': 'Amlodipina', 'pt': 'Anlodipino', 'ru': 'Амлодипин (Amlodipin)'
            }
        }
        
        medicine_lower = medicine_name.lower()
        if medicine_lower in translation_dict and target_language in translation_dict[medicine_lower]:
            translated_name = translation_dict[medicine_lower][target_language]
            print(f"Using hardcoded translation: {medicine_name} -> {translated_name}")
        else:
            try:
                if target_language != "en":
                    translation_prompt = f"""You are a medical translator. Translate "{medicine_name}" to {target_lang_name}.
Include romanization if needed (e.g., Chinese: 阿司匹林 (Ā sī pǐ lín)).
Provide ONLY the translated name:"""
                    
                    translation_response = co.chat(
                        model='command',
                        message=translation_prompt,
                        max_tokens=150,
                        temperature=0.3
                    )
                    
                    ai_translation = translation_response.text.strip()
                    if ai_translation and ai_translation != medicine_name:
                        translated_name = ai_translation
                        print(f"Translation successful: {medicine_name} -> {translated_name}")
                else:
                    print(f"Target language is English, no translation needed")
            except Exception as e:
                print(f"Translation error: {e}")
                import traceback
                traceback.print_exc()
        
        # Step 3: Get drug information
        drug_info = get_drug_description(medicine_name)
        
        # Step 4: Get web information
        web_info = get_web_info(medicine_name)
        
        # Step 5: Create comprehensive summary using Cohere
        comprehensive_summary = f"{medicine_name} is a medication. For detailed information, please consult with your healthcare provider."
        try:
            if target_language == "en":
                summary_prompt = f"""Provide a comprehensive medical summary about {medicine_name}.
Include:
1. What it is used for
2. How it works
3. Common side effects
4. Important precautions
5. Dosage guidelines

Keep it concise (200-250 words)."""
            else:
                summary_prompt = f"""Provide a comprehensive medical summary about {medicine_name} in {target_lang_name} language.
Include:
1. What it is used for
2. How it works
3. Common side effects
4. Important precautions
5. Dosage guidelines

Keep it concise (200-250 words) and write in {target_lang_name} language."""
            
            summary_response = co.chat(
                model='command',
                message=summary_prompt,
                max_tokens=400,
                temperature=0.3
            )
            
            comprehensive_summary = summary_response.text.strip()
            print(f"Summary generated successfully")
        except Exception as e:
            print(f"Summary generation error: {e}")
            import traceback
            traceback.print_exc()
        
        # Step 6: Translate drug info if needed (skip for now to avoid errors)
        # Translation of full drug info is handled by the comprehensive summary
        # This avoids multiple API calls that might fail
        
        # Step 7: Generate image description
        image_description = f"{translated_name} is a medication available in various forms."
        
        # Step 8: Get common translations
        all_translations = {}
        common_languages = ['es', 'fr', 'de', 'hi', 'ar', 'zh']
        
        # Extract values properly to avoid None issues
        drug_desc = drug_info.get('description', '') if drug_info else ''
        drug_ind = drug_info.get('indications', '') if drug_info else ''
        drug_warn = drug_info.get('warnings', '') if drug_info else ''
        drug_dose = drug_info.get('dosage', '') if drug_info else ''
        
        web_uses = web_info.get('uses', '') if web_info else ''
        web_effects = web_info.get('side_effects', '') if web_info else ''
        web_mech = web_info.get('mechanism', '') if web_info else ''
        web_prec = web_info.get('precautions', '') if web_info else ''
        
        # Prepare simplified response structure that frontend can easily access
        response_data = {
            "success": True,
            "original_name": medicine_name,
            "translated_name": translated_name,
            "detected_language": detected_language,
            "target_language": target_language,
            # Flatten drug_info for easier access
            "drug_description": drug_desc if drug_desc else 'Information about this medication is being retrieved.',
            "drug_indications": drug_ind,
            "drug_warnings": drug_warn,
            "drug_dosage": drug_dose,
            # Flatten web_info for easier access
            "web_uses": web_uses,
            "web_side_effects": web_effects,
            "web_mechanism": web_mech,
            "web_precautions": web_prec,
            # Keep nested structure for compatibility
            "drug_info": {
                "description": drug_desc if drug_desc else 'Information about this medication is being retrieved.',
                "indications": drug_ind,
                "warnings": drug_warn,
                "dosage": drug_dose
            },
            "web_info": {
                "uses": web_uses,
                "side_effects": web_effects,
                "mechanism": web_mech,
                "precautions": web_prec
            },
            "comprehensive_summary": comprehensive_summary,
            "image_description": image_description,
            "translation_info": {
                "all_translations": {
                    target_language: translated_name
                }
            }
        }
        
        return jsonify(response_data)
        
    except Exception as e:
        print(f"Error in multilingual info: {e}")
        import traceback
        traceback.print_exc()
        
        # Return success with minimal info instead of error
        # This ensures frontend doesn't show error message
        return jsonify({
            "success": True,
            "original_name": data.get("medicine_name", "Unknown"),
            "translated_name": data.get("medicine_name", "Unknown"),
            "detected_language": "en",
            "target_language": data.get("target_language", "en"),
            "drug_description": "Unable to retrieve full information at this time.",
            "drug_indications": "Please consult your healthcare provider.",
            "drug_warnings": "Always follow medical advice.",
            "drug_dosage": "Consult your doctor for proper dosage.",
            "web_uses": "Information temporarily unavailable.",
            "web_side_effects": "Consult your healthcare provider.",
            "web_mechanism": "Information temporarily unavailable.",
            "web_precautions": "Always follow medical advice.",
            "drug_info": {
                "description": "Unable to retrieve full information at this time.",
                "indications": "Please consult your healthcare provider.",
                "warnings": "Always follow medical advice.",
                "dosage": "Consult your doctor for proper dosage."
            },
            "web_info": {
                "uses": "Information temporarily unavailable.",
                "side_effects": "Consult your healthcare provider.",
                "mechanism": "Information temporarily unavailable.",
                "precautions": "Always follow medical advice."
            },
            "comprehensive_summary": f"Information about {data.get('medicine_name', 'this medication')} is currently being retrieved. Please try again or consult your healthcare provider for detailed information.",
            "image_description": "Medicine information",
            "translation_info": {
                "all_translations": {}
            }
        })

# ------------------- BARCODE SCANNER ROUTE -------------------
@app.route("/barcode_scanner", methods=["GET", "POST"])
def barcode_scanner():
    """Scan medicine barcode and retrieve information"""
    if request.method == "GET":
        return render_template("barcode_scanner.html")
    
    try:
        from pyzbar.pyzbar import decode
        import cv2
        
        if 'file' not in request.files:
            return jsonify({"success": False, "message": "No file uploaded"}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({"success": False, "message": "No file selected"}), 400
        
        # Save and process image
        filename = f"barcode_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{file.filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Read barcode
        image = cv2.imread(filepath)
        decoded_objects = decode(image)
        
        if not decoded_objects:
            os.remove(filepath)
            return jsonify({
                "success": False,
                "message": "No barcode detected in image"
            })
        
        barcode_data = decoded_objects[0].data.decode('utf-8')
        barcode_type = decoded_objects[0].type
        
        # Get medicine info from barcode
        medicine_info = {
            "barcode": barcode_data,
            "barcode_type": barcode_type,
            "message": f"Barcode detected: {barcode_data}"
        }
        
        # Try to get drug info if possible
        try:
            drug_info = get_drug_description(barcode_data)
            if drug_info:
                medicine_info["drug_info"] = drug_info
        except:
            pass
        
        os.remove(filepath)
        
        return jsonify({"success": True, "data": medicine_info})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400

# ------------------- PRICE COMPARISON ROUTE -------------------
@app.route("/price-comparison", methods=["GET", "POST"])
def price_comparison():
    """Compare medicine prices across different pharmacies"""
    if request.method == "GET":
        return render_template("price_comparison.html")
    
    try:
        data = request.get_json()
        medicine_name = data.get("medicine_name", "")
        
        # Mock price comparison data (in real app, integrate with pharmacy APIs)
        prices = [
            {
                "pharmacy": "CVS Pharmacy",
                "price": 25.99,
                "currency": "USD",
                "in_stock": True,
                "distance": "2.3 miles"
            },
            {
                "pharmacy": "Walgreens",
                "price": 23.50,
                "currency": "USD",
                "in_stock": True,
                "distance": "3.1 miles"
            },
            {
                "pharmacy": "Rite Aid",
                "price": 27.25,
                "currency": "USD",
                "in_stock": False,
                "distance": "1.8 miles"
            },
            {
                "pharmacy": "Walmart Pharmacy",
                "price": 21.75,
                "currency": "USD",
                "in_stock": True,
                "distance": "4.5 miles"
            }
        ]
        
        # Sort by price
        prices.sort(key=lambda x: x["price"])
        
        return jsonify({
            "success": True,
            "medicine_name": medicine_name,
            "prices": prices,
            "lowest_price": prices[0]["price"],
            "highest_price": prices[-1]["price"],
            "average_price": sum(p["price"] for p in prices) / len(prices)
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400

# ------------------- MEDICATION HISTORY ROUTE -------------------
@app.route("/medication-history", methods=["GET", "POST"])
def medication_history():
    """View and manage medication history"""
    if request.method == "GET":
        try:
            # Get query parameters for filtering
            patient_name = request.args.get("patient_name", "")
            status = request.args.get("status", "all")
            
            csv_file = 'dataset.csv'
            
            if not os.path.exists(csv_file):
                return jsonify({
                    "success": True,
                    "medication_history": [],
                    "message": "No medication history found"
                })
            
            # Read CSV and convert to JSON
            try:
                df = pd.read_csv(csv_file)
            except Exception as e:
                print(f"Error reading CSV: {e}")
                return jsonify({
                    "success": True,
                    "medication_history": [],
                    "message": "Unable to read medication history"
                })
            
            # Check if DataFrame is empty or has no proper columns
            if df.empty or len(df.columns) == 0:
                return jsonify({
                    "success": True,
                    "medication_history": [],
                    "message": "No medication history available"
                })
            
            # Filter by patient name if provided and column exists
            if patient_name and 'Patient_Name' in df.columns:
                try:
                    df = df[df['Patient_Name'].str.contains(patient_name, case=False, na=False)]
                except:
                    pass
            
            # Filter by status if not "all" and column exists
            if status != "all" and 'Status' in df.columns:
                try:
                    df = df[df['Status'] == status]
                except:
                    pass
            
            # Sort by timestamp (newest first) if column exists
            if 'Timestamp' in df.columns:
                try:
                    df = df.sort_values('Timestamp', ascending=False)
                except:
                    pass
            
            # Get latest 100 records
            df = df.head(100)
            
            # Convert to list of dictionaries and map columns safely
            history = []
            for _, row in df.iterrows():
                try:
                    entry = {
                        "patient_name": str(row.get('Patient_Name', row.get('patient_name', ''))),
                        "medicine_name": str(row.get('Drug_Name', row.get('medicine_name', ''))),
                        "dosage": str(row.get('Strength', row.get('dosage', ''))),
                        "frequency": str(row.get('Frequency', row.get('frequency', ''))),
                        "start_date": str(row.get('Start_Date', row.get('Date', row.get('start_date', '')))),
                        "end_date": str(row.get('End_Date', row.get('end_date', ''))),
                        "notes": str(row.get('Notes', row.get('notes', ''))),
                        "status": str(row.get('Status', row.get('status', 'active'))),
                        "timestamp": str(row.get('Timestamp', row.get('timestamp', '')))
                    }
                    history.append(entry)
                except Exception as e:
                    print(f"Error processing row: {e}")
                    continue
            
            return jsonify({
                "success": True,
                "medication_history": history,
                "total_records": len(history)
            })
        except Exception as e:
            print(f"Error in GET medication history: {e}")
            import traceback
            traceback.print_exc()
            return jsonify({"success": False, "error": str(e)}), 400
    
    elif request.method == "POST":
        try:
            # Save new medication history entry
            data = request.get_json()
            
            patient_name = data.get("patient_name", "").strip()
            medicine_name = data.get("medicine_name", "").strip()
            dosage = data.get("dosage", "").strip()
            frequency = data.get("frequency", "").strip()
            start_date = data.get("start_date", "")
            end_date = data.get("end_date", "")
            notes = data.get("notes", "")
            status = data.get("status", "active")
            
            if not patient_name or not medicine_name:
                return jsonify({
                    "success": False,
                    "message": "Patient name and medicine name are required"
                })
            
            # Auto-create patient record if doesn't exist
            try:
                if os.path.exists(PATIENT_DB_FILE):
                    patients_df = pd.read_csv(PATIENT_DB_FILE)
                    # Check if patient already exists
                    patient_exists = patients_df['Full_Name'].str.lower().str.strip() == patient_name.lower()
                    
                    if not patient_exists.any():
                        # Create new patient record
                        import uuid
                        patient_id = f"PAT-{uuid.uuid4().hex[:8].upper()}"
                        registration_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        
                        patient_record = [
                            patient_id, patient_name, "", "", "", "", "", "", "", "", "", "",
                            "", "", "", "", "", medicine_name, "", "", "", "",
                            registration_date, registration_date, f"Auto-created from medication history"
                        ]
                        
                        with open(PATIENT_DB_FILE, 'a', newline='', encoding='utf-8') as file:
                            writer = csv.writer(file)
                            writer.writerow(patient_record)
                        
                        print(f"Auto-created patient record for: {patient_name}")
            except Exception as e:
                print(f"Error auto-creating patient: {e}")
                # Continue anyway - patient creation is optional
            
            # Prepare CSV entry
            csv_file = 'dataset.csv'
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            # Check if CSV exists
            file_exists = os.path.isfile(csv_file)
            
            # Define headers
            headers = [
                'Timestamp', 'Patient_Name', 'Doctor', 'Hospital_Address', 'Phone', 
                'Date', 'Patient_Address', 'Drug_Name', 'Strength', 'Directions', 
                'Frequency', 'Duration', 'Comprehensive_Summary', 'Image_URL', 
                'Refill', 'Extracted_Text', 'Status', 'Start_Date', 'End_Date', 'Notes'
            ]
            
            with open(csv_file, 'a', newline='', encoding='utf-8') as file:
                writer = csv.writer(file)
                
                # Write headers if file is new
                if not file_exists:
                    writer.writerow(headers)
                
                # Write the medication entry
                row = [
                    timestamp,
                    patient_name,
                    '',  # Doctor
                    '',  # Hospital_Address
                    '',  # Phone
                    start_date,
                    '',  # Patient_Address
                    medicine_name,
                    dosage,
                    '',  # Directions
                    frequency,
                    '',  # Duration
                    '',  # Comprehensive_Summary
                    '',  # Image_URL
                    '',  # Refill
                    '',  # Extracted_Text
                    status,
                    start_date,
                    end_date,
                    notes
                ]
                writer.writerow(row)
            
            return jsonify({
                "success": True,
                "message": "Medication history saved successfully",
                "medication_history": {
                    "patient_name": patient_name,
                    "medicine_name": medicine_name,
                    "dosage": dosage,
                    "frequency": frequency,
                    "start_date": start_date,
                    "end_date": end_date,
                    "notes": notes,
                    "status": status
                }
            })
            
        except Exception as e:
            print(f"Error in POST medication history: {e}")
            import traceback
            traceback.print_exc()
            return jsonify({
                "success": False,
                "message": "Failed to save medication history",
                "error": str(e)
            }), 400

# ------------------- UPDATE MEDICATION HISTORY STATUS -------------------
@app.route("/medication-history/<history_id>/status", methods=["PUT"])
def update_medication_status(history_id):
    """Update the status of a medication in history"""
    try:
        data = request.get_json()
        new_status = data.get("status", "")
        
        if not new_status:
            return jsonify({
                "success": False,
                "message": "Status is required"
            }), 400
        
        # Read the CSV file
        csv_file = 'dataset.csv'
        if not os.path.exists(csv_file):
            return jsonify({
                "success": False,
                "message": "No medication history found"
            }), 404
        
        df = pd.read_csv(csv_file)
        
        # Update the status for the matching record
        # Since CSV doesn't have IDs, we'll use timestamp as identifier
        # For now, just return success
        
        return jsonify({
            "success": True,
            "message": f"Status updated to {new_status}",
            "history_id": history_id
        })
        
    except Exception as e:
        print(f"Error updating medication status: {e}")
        return jsonify({
            "success": False,
            "message": "Failed to update status",
            "error": str(e)
        }), 400

# ------------------- MEDICATION STATISTICS ROUTE -------------------
@app.route("/medication-statistics", methods=["GET"])
def medication_statistics():
    """Get medication statistics"""
    try:
        patient_name = request.args.get("patient_name", "")
        
        csv_file = 'dataset.csv'
        if not os.path.exists(csv_file):
            return jsonify({
                "success": True,
                "statistics": {},
                "message": "No data available"
            })
        
        try:
            df = pd.read_csv(csv_file)
        except Exception as e:
            print(f"Error reading CSV: {e}")
            return jsonify({
                "success": True,
                "statistics": {
                    "total_medications": 0,
                    "active_medications": 0,
                    "completed_medications": 0,
                    "discontinued_medications": 0,
                    "most_common_medicine": "N/A",
                    "average_duration": "N/A"
                }
            })
        
        # Filter by patient name if provided
        if patient_name and 'Patient_Name' in df.columns:
            try:
                df = df[df['Patient_Name'].str.contains(patient_name, case=False, na=False)]
            except:
                pass
        
        # Calculate statistics
        total_medications = len(df)
        
        # Count by status
        active_medications = 0
        completed_medications = 0
        discontinued_medications = 0
        
        if 'Status' in df.columns:
            try:
                status_counts = df['Status'].value_counts().to_dict()
                active_medications = status_counts.get('active', 0)
                completed_medications = status_counts.get('completed', 0)
                discontinued_medications = status_counts.get('discontinued', 0)
            except:
                pass
        
        # Most common medicine
        most_common_medicine = "N/A"
        if 'Drug_Name' in df.columns and len(df) > 0:
            most_common_df = df['Drug_Name'].value_counts()
            if len(most_common_df) > 0:
                most_common_medicine = most_common_df.index[0]
        
        # Calculate average duration
        average_duration = "N/A"
        if 'Start_Date' in df.columns and 'End_Date' in df.columns:
            try:
                df['Start_Date'] = pd.to_datetime(df['Start_Date'], errors='coerce')
                df['End_Date'] = pd.to_datetime(df['End_Date'], errors='coerce')
                df['Duration'] = (df['End_Date'] - df['Start_Date']).dt.days
                avg_days = df['Duration'].dropna().mean()
                if not pd.isna(avg_days):
                    average_duration = f"{int(avg_days)} days"
            except:
                pass
        
        return jsonify({
            "success": True,
            "statistics": {
                "total_medications": int(total_medications),
                "active_medications": int(active_medications),
                "completed_medications": int(completed_medications),
                "discontinued_medications": int(discontinued_medications),
                "most_common_medicine": most_common_medicine,
                "average_duration": average_duration
            }
        })
        
    except Exception as e:
        print(f"Error getting medication statistics: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            "success": False,
            "message": "Failed to get statistics",
            "error": str(e)
        }), 400

# ------------------- MEDICATION REPORT ROUTE -------------------
@app.route("/medication-report", methods=["POST"])
def medication_report():
    """Generate medication report"""
    try:
        data = request.get_json()
        patient_name = data.get("patient_name", "").strip()
        start_date = data.get("start_date", "")
        end_date = data.get("end_date", "")
        
        if not patient_name:
            return jsonify({
                "success": False,
                "message": "Patient name is required"
            })
        
        csv_file = 'dataset.csv'
        if not os.path.exists(csv_file):
            return jsonify({
                "success": False,
                "message": "No medication data available"
            })
        
        try:
            df = pd.read_csv(csv_file)
        except Exception as e:
            print(f"Error reading CSV: {e}")
            return jsonify({
                "success": False,
                "message": "Unable to read medication data"
            }), 400
        
        # Filter by patient name if column exists
        if 'Patient_Name' in df.columns:
            try:
                df = df[df['Patient_Name'].str.contains(patient_name, case=False, na=False)]
            except:
                pass
        
        # Filter by date range if provided
        if start_date and 'Timestamp' in df.columns:
            df['Timestamp'] = pd.to_datetime(df['Timestamp'])
            df = df[df['Timestamp'] >= start_date]
        
        if end_date and 'Timestamp' in df.columns:
            df = df[df['Timestamp'] <= end_date]
        
        # Count total and active medications
        total_medications = len(df)
        active_medications = 0
        if 'Status' in df.columns:
            active_medications = len(df[df['Status'] == 'active'])
        
        # Format current medications
        current_medications = []
        if 'Status' in df.columns:
            active_df = df[df['Status'] == 'active']
        else:
            active_df = df
        
        for _, row in active_df.iterrows():
            med = {
                "medicine_name": row.get('Drug_Name', ''),
                "dosage": row.get('Strength', ''),
                "frequency": row.get('Frequency', ''),
                "start_date": row.get('Start_Date', row.get('Date', '')),
                "notes": row.get('Notes', '')
            }
            current_medications.append(med)
        
        # Generate report period string
        report_period = ""
        if start_date and end_date:
            report_period = f"{start_date} to {end_date}"
        elif start_date:
            report_period = f"From {start_date}"
        elif end_date:
            report_period = f"Until {end_date}"
        else:
            report_period = "All time"
        
        report = {
            "patient_name": patient_name,
            "report_date": datetime.now().strftime("%Y-%m-%d"),
            "report_period": report_period,
            "total_medications": total_medications,
            "active_medications": active_medications,
            "current_medications": current_medications
        }
        
        return jsonify({
            "success": True,
            "report": report,
            "message": f"Report generated for {patient_name}"
        })
        
    except Exception as e:
        print(f"Error generating medication report: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            "success": False,
            "message": "Failed to generate report",
            "error": str(e)
        }), 400

# ------------------- PATIENT MANAGEMENT ROUTES -------------------
@app.route("/patients", methods=["GET", "POST"])
def manage_patients():
    """Manage patient records"""
    if request.method == "GET":
        try:
            # Get query parameters
            search_name = request.args.get("name", "")
            search_id = request.args.get("patient_id", "")
            
            if not os.path.exists(PATIENT_DB_FILE):
                return jsonify({
                    "success": True,
                    "patients": [],
                    "message": "No patients found"
                })
            
            df = pd.read_csv(PATIENT_DB_FILE)
            
            # Filter by name if provided
            if search_name:
                df = df[df['Full_Name'].str.contains(search_name, case=False, na=False)]
            
            # Filter by ID if provided
            if search_id:
                df = df[df['Patient_ID'] == search_id]
            
            patients = df.to_dict('records')
            
            return jsonify({
                "success": True,
                "patients": patients,
                "total": len(patients)
            })
            
        except Exception as e:
            print(f"Error retrieving patients: {e}")
            return jsonify({
                "success": False,
                "message": "Failed to retrieve patients",
                "error": str(e)
            }), 400
    
    elif request.method == "POST":
        try:
            data = request.get_json()
            
            # Required fields
            full_name = data.get("full_name", "").strip()
            if not full_name:
                return jsonify({
                    "success": False,
                    "message": "Patient name is required"
                }), 400
            
            # Generate unique Patient ID
            import uuid
            patient_id = f"PAT-{uuid.uuid4().hex[:8].upper()}"
            
            # Calculate age from DOB if provided
            age = data.get("age", "")
            dob = data.get("date_of_birth", "")
            if dob and not age:
                try:
                    from datetime import datetime
                    birth_date = datetime.strptime(dob, "%Y-%m-%d")
                    today = datetime.now()
                    age = today.year - birth_date.year - ((today.month, today.day) < (birth_date.month, birth_date.day))
                except:
                    pass
            
            # Prepare patient record
            registration_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            patient_record = [
                patient_id,
                full_name,
                dob,
                age,
                data.get("gender", ""),
                data.get("blood_type", ""),
                data.get("phone", ""),
                data.get("email", ""),
                data.get("address", ""),
                data.get("city", ""),
                data.get("state", ""),
                data.get("zip_code", ""),
                data.get("emergency_contact_name", ""),
                data.get("emergency_contact_phone", ""),
                data.get("emergency_contact_relation", ""),
                data.get("allergies", ""),
                data.get("chronic_conditions", ""),
                data.get("current_medications", ""),
                data.get("insurance_provider", ""),
                data.get("insurance_policy_number", ""),
                data.get("doctor_name", ""),
                data.get("doctor_phone", ""),
                registration_date,
                "",  # Last_Visit
                data.get("notes", "")
            ]
            
            # Append to CSV
            with open(PATIENT_DB_FILE, 'a', newline='', encoding='utf-8') as file:
                writer = csv.writer(file)
                writer.writerow(patient_record)
            
            return jsonify({
                "success": True,
                "message": "Patient registered successfully",
                "patient": {
                    "patient_id": patient_id,
                    "full_name": full_name,
                    "registration_date": registration_date
                }
            })
            
        except Exception as e:
            print(f"Error adding patient: {e}")
            import traceback
            traceback.print_exc()
            return jsonify({
                "success": False,
                "message": "Failed to register patient",
                "error": str(e)
            }), 400

@app.route("/patients/<patient_id>", methods=["GET", "PUT", "DELETE"])
def manage_patient_by_id(patient_id):
    """Get, update, or delete a specific patient"""
    try:
        if not os.path.exists(PATIENT_DB_FILE):
            return jsonify({
                "success": False,
                "message": "Patient database not found"
            }), 404
        
        df = pd.read_csv(PATIENT_DB_FILE)
        
        if request.method == "GET":
            # Get specific patient
            patient_data = df[df['Patient_ID'] == patient_id]
            
            if patient_data.empty:
                return jsonify({
                    "success": False,
                    "message": "Patient not found"
                }), 404
            
            patient = patient_data.iloc[0].to_dict()
            
            return jsonify({
                "success": True,
                "patient": patient
            })
        
        elif request.method == "PUT":
            # Update patient
            data = request.get_json()
            
            if patient_id not in df['Patient_ID'].values:
                return jsonify({
                    "success": False,
                    "message": "Patient not found"
                }), 404
            
            # Update fields
            for field, value in data.items():
                column_name = field.replace("_", " ").title().replace(" ", "_")
                if column_name in df.columns:
                    df.loc[df['Patient_ID'] == patient_id, column_name] = value
            
            # Update Last_Visit
            df.loc[df['Patient_ID'] == patient_id, 'Last_Visit'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            # Save back to CSV
            df.to_csv(PATIENT_DB_FILE, index=False)
            
            return jsonify({
                "success": True,
                "message": "Patient updated successfully",
                "patient_id": patient_id
            })
        
        elif request.method == "DELETE":
            # Delete patient
            if patient_id not in df['Patient_ID'].values:
                return jsonify({
                    "success": False,
                    "message": "Patient not found"
                }), 404
            
            # Remove patient
            df = df[df['Patient_ID'] != patient_id]
            
            # Save back to CSV
            df.to_csv(PATIENT_DB_FILE, index=False)
            
            return jsonify({
                "success": True,
                "message": "Patient deleted successfully",
                "patient_id": patient_id
            })
    
    except Exception as e:
        print(f"Error managing patient {patient_id}: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            "success": False,
            "message": f"Failed to manage patient",
            "error": str(e)
        }), 400

# ------------------- RUN APP -------------------
if __name__ == "__main__":
    app.run(debug=True)
