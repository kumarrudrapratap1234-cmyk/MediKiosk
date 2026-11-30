# MediKiosk 🏥
### AI-Powered Patient History Collection & Clinical Assistance System

MediKiosk is an AI-powered healthcare prototype designed to simplify patient history collection in hospital Outpatient Departments (OPDs). It helps organize patient symptoms through conversational history taking and generates structured clinical summaries for healthcare professionals.

## Problem Statement

In busy OPDs, collecting patient history manually can be time-consuming and may lead to incomplete or poorly organized information. MediKiosk aims to make this process faster, more structured, and easier to review.

## Features

- Patient symptom and history collection
- Conversational follow-up questions
- Text-based symptom input
- Experimental ML-based symptom category suggestions
- Document upload
- OCR-based text extraction
- Structured patient history and clinical summary
- FastAPI backend and interactive frontend

## Technology Stack

**Frontend:** HTML, CSS, JavaScript  
**Backend:** Python, FastAPI  
**Machine Learning:** Scikit-learn, TF-IDF, Logistic Regression  
**Model Storage:** Joblib  
**OCR:** Tesseract OCR

## Project Structure

```text
MediKiosk/
├── MediKiosk_Prototype.html
├── backend.py
├── train_model.py
├── symptom_model.joblib
├── symptom_training_data.csv
├── README.md
└── .gitignore
```

## How to Run

1. Install Python and the required dependencies.
2. Open the project folder in VS Code.
3. Start the FastAPI backend:

```bash
uvicorn backend:app --reload
```

4. Open the API documentation:

```text
http://127.0.0.1:8000/docs
```

5. Open the frontend using VS Code Live Server.

## Machine Learning

The prototype uses a TF-IDF feature extraction pipeline and a Logistic Regression-based multi-label classifier to suggest possible symptom categories from patient statements.

These predictions are experimental and require verification by a qualified healthcare professional.

## Limitations

- The system is a student prototype.
- The ML model is trained on a limited synthetic dataset.
- OCR extraction may not accurately identify every field.
- The application is not clinically validated.

## Future Improvements

- Improve multi-symptom history collection
- Enhance OCR accuracy and medical document extraction
- Add secure patient authentication and data storage
- Improve voice-based interaction
- Validate the ML model using appropriate clinical data and expert review

## Disclaimer

MediKiosk is an educational prototype. It does not provide medical diagnoses and must not replace professional medical judgment.