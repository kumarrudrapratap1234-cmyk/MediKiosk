from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import pytesseract
from PIL import Image
from io import BytesIO

import re
import cv2
import numpy as np
import joblib
from pathlib import Path


# ==================================================
# TESSERACT CONFIGURATION
# ==================================================

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


# ==================================================
# FASTAPI APPLICATION
# ==================================================

app = FastAPI(title="MediKiosk Backend")


# ==================================================
# CORS
# ==================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


# ==================================================
# HOME / CONNECTION TEST
# ==================================================

@app.get("/")
def home():
    return {
        "message": "MediKiosk Backend is running",
        "status": "connected"
    }


# ==================================================
# PATIENT DATA MODEL
# ==================================================

class Patient(BaseModel):
    name: str
    age: int
    gender: str
    language: str


# ==================================================
# CONSENT DATA MODEL
# ==================================================

class ConsentRequest(BaseModel):
    consent_given: bool
    patient_name: str
    language: str


# ==================================================
# PATIENT REGISTRATION
# ==================================================

@app.post("/patient")
def register_patient(patient: Patient):
    return {
        "message": "Patient registered successfully",
        "patient": patient
    }


# ==================================================
# CONSENT / PRIVACY
# ==================================================

consent_data = {
    "consent_given": False,
    "patient_name": "",
    "language": ""
}


@app.post("/consent")
def save_consent(consent: ConsentRequest):

    if not consent.consent_given:
        return {
            "message": "Consent not provided",
            "consent_given": False
        }

    consent_data["consent_given"] = True
    consent_data["patient_name"] = consent.patient_name
    consent_data["language"] = consent.language

    return {
        "message": "Consent recorded successfully",
        "consent_given": True
    }


# ==================================================
# HISTORY REQUEST MODEL
# ==================================================

class HistoryRequest(BaseModel):
    message: str
    language: str

class SymptomPredictionRequest(BaseModel):
    message: str


# Load the trained ML model
MODEL_PATH = Path(__file__).resolve().parent / "symptom_model.joblib"

try:
    symptom_model_bundle = joblib.load(MODEL_PATH)
    print("Symptom ML model loaded successfully.")

except Exception as error:
    symptom_model_bundle = None
    print("Could not load symptom model:", error)


@app.post("/predict-symptoms")
def predict_symptoms(request: SymptomPredictionRequest):

    message = request.message.strip()

    if not message:
        return {
            "status": "error",
            "message": "Please enter a patient statement."
        }

    if symptom_model_bundle is None:
        return {
            "status": "unavailable",
            "message": "ML model is not loaded."
        }

    vectorizer = symptom_model_bundle["vectorizer"]
    model = symptom_model_bundle["model"]
    label_encoder = symptom_model_bundle["label_encoder"]

    features = vectorizer.transform([message])
    predictions = model.predict(features)[0]

    detected_categories = [
        label
        for label, detected in zip(
            label_encoder.classes_,
            predictions
        )
        if detected
    ]

    return {
        "status": "experimental",
        "predicted_categories": detected_categories,
        "message": (
            "Experimental ML predictions. "
            "Not a medical diagnosis."
        )
    }


def get_ml_symptom_predictions(message):

    if symptom_model_bundle is None:
        return []

    vectorizer = symptom_model_bundle["vectorizer"]
    model = symptom_model_bundle["model"]
    label_encoder = symptom_model_bundle["label_encoder"]

    features = vectorizer.transform([message])
    predictions = model.predict(features)[0]

    detected_categories = [
        label
        for label, detected in zip(
            label_encoder.classes_,
            predictions
        )
        if detected
    ]

    return detected_categories

# ==================================================
# CONVERSATION STATE
# ==================================================


conversation = {
    # Existing fields — kept for compatibility
    "symptom": "",
    "location": "",
    "duration": "",
    "pattern": "",
    "severity": "",
    "cough_type": "",
    "fever": False,
    "breathing_difficulty": False,
    "answers": [],
    "extra_question": 0,

    # New multiple-symptom storage
    "symptoms": [],
    "ml_predictions": [],
    "active_symptom_index": 0,
    "question_queue": []
}

# ==================================================
# RED FLAG CHECK
# ==================================================

def check_red_flags(text):

    text = text.lower()

    red_flags = [
        "severe chest pain",
        "difficulty breathing",
        "can't breathe",
        "cannot breathe",
        "unconscious",
        "fainted",
        "heavy bleeding",
        "severe bleeding",
        "vomiting blood",
        "blood in vomit",
        "severe abdominal pain"
    ]

    for flag in red_flags:
        if flag in text:
            return True

    return False


# ==================================================
# EXTRACT DURATION
# ==================================================

def extract_duration(text):

    text = text.lower()

    patterns = [
        r"for\s+(\d+)\s*(day|days|week|weeks|month|months|hour|hours)",
        r"since\s+(\d+)\s*(day|days|week|weeks|month|months|hour|hours)",
        r"(\d+)\s*(day|days|week|weeks|month|months|hour|hours)\s+ago"
    ]

    for pattern in patterns:

        match = re.search(pattern, text)

        if match:
            number = match.group(1)
            unit = match.group(2)

            return f"{number} {unit}"

    return ""


# ==================================================
# EXTRACT SEVERITY
# ==================================================

def extract_severity(text):

    text = text.lower()

    if "severe" in text:
        return "severe"

    if "moderate" in text:
        return "moderate"

    if "mild" in text:
        return "mild"

    return ""
def extract_cough_details(text):

    text = text.lower()

    details = {
        "cough_type": "",
        "fever": False,
        "breathing_difficulty": False
    }

    if "dry cough" in text or "dry" in text:
        details["cough_type"] = "dry"

    elif (
        "mucus" in text
        or "phlegm" in text
        or "sputum" in text
        or "mucus cough" in text
    ):
        details["cough_type"] = "mucus"

    if "fever" in text:
        details["fever"] = True

    if (
        "difficulty breathing" in text
        or "breathing difficulty" in text
        or "shortness of breath" in text
    ):
        details["breathing_difficulty"] = True

    return details

# ==================================================
# TEST DURATION EXTRACTION
# ==================================================

@app.get("/test-duration")
def test_duration(text: str):

    return {
        "input": text,
        "duration": extract_duration(text)
    }


# ==================================================
# CLINICAL HISTORY ENGINE
# ==================================================

@app.post("/history")
def clinical_history(request: HistoryRequest):

    text = request.message.strip()
    lower_text = text.lower()

    # ----------------------------------------------
    # 1. RED FLAG CHECK
    # ----------------------------------------------

    if check_red_flags(text):

        return {
            "next_question": (
                "This symptom may require urgent medical attention. "
                "Please inform the hospital staff or doctor immediately."
            ),
            "red_flag": True
        }

    # ----------------------------------------------
    # 2. FIRST MESSAGE
    # ----------------------------------------------

    if conversation["symptom"] == "":

        conversation["symptom"] = text
        conversation["answers"].append(text)
        # Get ML symptom predictions
        predicted_categories = get_ml_symptom_predictions(text)

        # Store predictions separately from confirmed patient information
        conversation["ml_predictions"] = predicted_categories

        conversation["symptoms"] = [
    {
        "category": category,
        "source": "ML model",
        "verified": False
    }
    for category in predicted_categories
]

        # Extract information already present
        detected_duration = extract_duration(text)
        detected_severity = extract_severity(text)

        if detected_duration:
            conversation["duration"] = detected_duration

        if detected_severity:
            conversation["severity"] = detected_severity

        # ------------------------------------------
        # FEVER
        # ------------------------------------------
        if "fever" in lower_text:
            conversation["fever"] = True

            if detected_duration:

                conversation["extra_question"] = 2

                return {
                    "next_question": (
                        "What was your highest measured temperature, "
                        "if you know it?"
                    ),
                    "red_flag": False
                }

            conversation["extra_question"] = 1

            return {
                "next_question": "How long have you had the fever?",
                "red_flag": False
            }

        # ------------------------------------------
        # COUGH
        # ------------------------------------------

               # ------------------------------------------
        # COUGH
        # ------------------------------------------

        elif "cough" in lower_text:

            cough_details = extract_cough_details(text)

            # Save information already mentioned
            if cough_details["cough_type"]:
                conversation["cough_type"] = cough_details["cough_type"]

            if cough_details["fever"]:
                conversation["fever"] = True

            if cough_details["breathing_difficulty"]:
                conversation["breathing_difficulty"] = True

            # Duration is already known
            # if it was extracted from the same sentence

            # Ask only for missing cough type
            if conversation["cough_type"] == "":
                conversation["extra_question"] = 11

                return {
                    "next_question": (
                        "Is the cough dry, or are you bringing up mucus?"
                    ),
                    "red_flag": False
                }

            # Cough type is already known,
            # so move to fever/breathing question
            conversation["extra_question"] = 12

            return {
                "next_question": (
                    "Are you having fever or difficulty breathing?"
                ),
                "red_flag": False
            }

        # ------------------------------------------
        # STOMACH / ABDOMINAL PAIN
        # ------------------------------------------

        elif (
            "stomach" in lower_text
            or "abdomen" in lower_text
        ):

            conversation["extra_question"] = 20

            return {
                "next_question": (
                    "Where exactly is the stomach or abdominal pain?"
                ),
                "red_flag": False
            }

        # ------------------------------------------
        # CHEST PAIN
        # ------------------------------------------

        elif "chest" in lower_text:

            conversation["extra_question"] = 30

            return {
                "next_question": "Where exactly is the chest pain?",
                "red_flag": False
            }

        # ------------------------------------------
        # HEADACHE
        # ------------------------------------------

        elif (
            "headache" in lower_text
            or "head" in lower_text
        ):

            conversation["extra_question"] = 40

            return {
                "next_question": "Where exactly is the headache located?",
                "red_flag": False
            }

        # ------------------------------------------
        # OTHER SYMPTOMS
        # ------------------------------------------

        else:

            conversation["extra_question"] = 50

            return {
                "next_question": "When did this problem first start?",
                "red_flag": False
            }

    # ==================================================
    # FEVER PATHWAY
    # ==================================================

    elif conversation["extra_question"] == 1:

        conversation["duration"] = text
        conversation["answers"].append(text)
        conversation["extra_question"] = 2

        return {
            "next_question": (
                "What was your highest measured temperature, "
                "if you know it?"
            ),
            "red_flag": False
        }

    elif conversation["extra_question"] == 2:

        conversation["answers"].append(text)
        conversation["extra_question"] = 3

        return {
            "next_question": (
                "Are you having chills, body aches, "
                "or unusual weakness?"
            ),
            "red_flag": False
        }

    elif conversation["extra_question"] == 3:

        conversation["answers"].append(text)
        conversation["extra_question"] = 0

        return {
            "next_question": (
                "Thank you. Your fever history has been recorded."
            ),
            "red_flag": False
        }

    # ==================================================
    # COUGH PATHWAY
    # ==================================================

    elif conversation["extra_question"] == 10:

        conversation["duration"] = text
        conversation["answers"].append(text)
        conversation["extra_question"] = 11

        return {
            "next_question": (
                "Is the cough dry, or are you bringing up mucus?"
            ),
            "red_flag": False
        }

    elif conversation["extra_question"] == 11:

        conversation["answers"].append(text)
        conversation["extra_question"] = 12

        return {
            "next_question": (
                "Are you having fever or difficulty breathing?"
            ),
            "red_flag": False
        }

    elif conversation["extra_question"] == 12:

        conversation["answers"].append(text)
        conversation["extra_question"] = 0

        return {
            "next_question": (
                "Thank you. Your cough history has been recorded."
            ),
            "red_flag": False
        }
    
    
    elif conversation["extra_question"] == 13:
        conversation["answers"].append(text)

        if (
            "yes" in text.lower()
            or "difficulty" in text.lower()
            or "shortness of breath" in text.lower()
        ):
            conversation["breathing_difficulty"] = True

        conversation["extra_question"] = 0

        return {
             "next_question": "Thank you. Your cough history has been recorded.",
             "red_flag": False
        }
    
    # ==================================================
    # STOMACH PAIN PATHWAY
    # ==================================================

    elif conversation["extra_question"] == 20:

        conversation["location"] = text
        conversation["answers"].append(text)
        conversation["extra_question"] = 21

        return {
            "next_question": "When did the abdominal pain start?",
            "red_flag": False
        }

    elif conversation["extra_question"] == 21:

        conversation["duration"] = text
        conversation["answers"].append(text)
        conversation["extra_question"] = 22

        return {
            "next_question": (
                "Is the pain constant, or does it come and go?"
            ),
            "red_flag": False
        }

    elif conversation["extra_question"] == 22:

        conversation["pattern"] = text
        conversation["answers"].append(text)
        conversation["extra_question"] = 0

        return {
            "next_question": (
                "Thank you. Your abdominal pain history "
                "has been recorded."
            ),
            "red_flag": False
        }

    # ==================================================
    # CHEST PAIN PATHWAY
    # ==================================================

    elif conversation["extra_question"] == 30:

        conversation["location"] = text
        conversation["answers"].append(text)
        conversation["extra_question"] = 31

        return {
            "next_question": "When did the chest pain start?",
            "red_flag": False
        }

    elif conversation["extra_question"] == 31:

        conversation["duration"] = text
        conversation["answers"].append(text)
        conversation["extra_question"] = 32

        return {
            "next_question": (
                "Does the pain stay constant, or does it come and go?"
            ),
            "red_flag": False
        }

    elif conversation["extra_question"] == 32:

        conversation["pattern"] = text
        conversation["answers"].append(text)
        conversation["extra_question"] = 0

        return {
            "next_question": (
                "Thank you. Your chest pain history "
                "has been recorded."
            ),
            "red_flag": False
        }

    # ==================================================
    # HEADACHE PATHWAY
    # ==================================================

    elif conversation["extra_question"] == 40:

        conversation["location"] = text
        conversation["answers"].append(text)
        conversation["extra_question"] = 41

        return {
            "next_question": "When did the headache start?",
            "red_flag": False
        }

    elif conversation["extra_question"] == 41:

        conversation["duration"] = text
        conversation["answers"].append(text)
        conversation["extra_question"] = 42

        return {
            "next_question": (
                "Does the headache stay constant, or does it come and go?"
            ),
            "red_flag": False
        }

    elif conversation["extra_question"] == 42:

        conversation["pattern"] = text
        conversation["answers"].append(text)
        conversation["extra_question"] = 0

        return {
            "next_question": (
                "Thank you. Your headache history "
                "has been recorded."
            ),
            "red_flag": False
        }

    # ==================================================
    # GENERAL PATHWAY
    # ==================================================

    elif conversation["extra_question"] == 50:

        conversation["duration"] = text
        conversation["answers"].append(text)
        conversation["extra_question"] = 51

        return {
            "next_question": (
                "Does the problem stay constant, or does it come and go?"
            ),
            "red_flag": False
        }

    elif conversation["extra_question"] == 51:

        conversation["pattern"] = text
        conversation["answers"].append(text)
        conversation["extra_question"] = 0

        return {
            "next_question": (
                "Thank you. Your basic history has been recorded."
            ),
            "red_flag": False
        }

    # ==================================================
    # HISTORY COMPLETE
    # ==================================================

    else:

        return {
            "next_question": (
                "Your history is already recorded. "
                "You can continue with the next section."
            ),
            "red_flag": False
        }


# ==================================================
# SUMMARY
# ==================================================


@app.get("/summary")
def get_summary():
    return {
        "symptom": conversation["symptom"],
        "symptoms": conversation["symptoms"],
        "ml_predictions": conversation["ml_predictions"],
        "location": conversation["location"],
        "duration": conversation["duration"],
        "pattern": conversation["pattern"],
        "severity": conversation["severity"],
        "cough_type": conversation["cough_type"],
        "fever": conversation["fever"],
        "breathing_difficulty": conversation["breathing_difficulty"],
        "answers": conversation["answers"]
    }



# ==================================================
# RESET CONVERSATION
# ==================================================

@app.post("/reset")
def reset_conversation():

    conversation["symptom"] = ""
    conversation["location"] = ""
    conversation["duration"] = ""
    conversation["pattern"] = ""
    conversation["severity"] = ""
    conversation["cough_type"] = ""
    conversation["fever"] = False
    conversation["breathing_difficulty"] = False
    conversation["answers"] = []
    conversation["extra_question"] = 0
    conversation["symptoms"] = []
    conversation["ml_predictions"] = []
    conversation["active_symptom_index"] = 0
    conversation["question_queue"] = []

    return {
        "message": "History reset successfully"
    }


# ==================================================
# DOCUMENT UPLOAD + OCR
# ==================================================

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):

    contents = await file.read()
    filename = file.filename

    try:

        image = Image.open(
            BytesIO(contents)
        ).convert("RGB")

        extracted_text = pytesseract.image_to_string(
            image
        )

        return {
            "filename": filename,
            "size": len(contents),
            "message": "Document received successfully",
            "ocr_status": "OCR completed",
            "extracted_text": extracted_text
        }

    except Exception as e:

        return {
            "filename": filename,
            "size": len(contents),
            "message": (
                "Document received, but OCR could not be performed"
            ),
            "ocr_status": "OCR failed",
            "error": str(e)
        }


# ==================================================
# DOCUMENT ANALYSIS
# ==================================================

@app.post("/analyze-document")
async def analyze_document(
    file: UploadFile = File(...)
):

    contents = await file.read()

    try:

        image = Image.open(
            BytesIO(contents)
        ).convert("RGB")

        # Convert image to NumPy array
        img = np.array(image)

        # Convert to grayscale
        gray = cv2.cvtColor(
            img,
            cv2.COLOR_RGB2GRAY
        )

        # Increase image size
        gray = cv2.resize(
            gray,
            None,
            fx=2,
            fy=2,
            interpolation=cv2.INTER_CUBIC
        )

        # Improve black/white separation
        processed = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )[1]

        # OCR
        extracted_text = pytesseract.image_to_string(
            processed,
            config="--psm 6"
        )

        
        # ------------------------------------------
        # PATIENT NAME
        # ------------------------------------------

        name_match = re.search(
            r"\b(?:PATIENT\s+)?NAME\s*[:\-]?\s*"
            r"([A-Za-z][A-Za-z .'-]{1,50}?)"
            r"(?=\s+DATE\s+OF\s+VISIT\b|\s+AGE\s*[:\-]"
            r"|\s+PATIENT\s+ID\s*[:\-]|\s+GENDER\s*[:\-]|\n|$)",
            extracted_text,
            re.IGNORECASE
        )

        if name_match:
            patient_name = name_match.group(1).strip()
        else:
            patient_name = "Not detected"

        # ------------------------------------------
        # AGE
        # ------------------------------------------

        age_match = re.search(
            r"\bAGE\s*[:\-]?\s*(\d{1,3})\b",
            extracted_text,
            re.IGNORECASE
        )

        if age_match:
            age = age_match.group(1)
        else:
            age = "Not detected"

        # ------------------------------------------
        # DATE
        # ------------------------------------------

        date_match = re.search(
            r"\b(?:DATE\s+OF\s+VISIT|DATE)\s*[:\-]?\s*"
            r"(\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4}"
            r"|\d{1,4}[/-]\d{1,2}[/-]\d{1,4})",
            extracted_text,
            re.IGNORECASE
        )

        if date_match:
            date = date_match.group(1)
        else:
            date = "Not detected"


        return {
            "status": "success",
            "extracted_text": extracted_text,
            "analysis": {
                "patient_name": patient_name,
                "age": age,
                "date": date
            }
        }

    except Exception as e:

        return {
            "status": "error",
            "message": str(e)
        }