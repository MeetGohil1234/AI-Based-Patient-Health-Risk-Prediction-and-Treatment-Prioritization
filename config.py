from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "diabetes_prediction_dataset.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"
DATABASE_PATH = BASE_DIR / "database" / "patients.db"

FEATURE_COLUMNS = [
    "gender",
    "age",
    "hypertension",
    "heart_disease",
    "smoking_history",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level",
]
TARGET_COLUMN = "diabetes"
RISK_THRESHOLDS = ((0.30, "Low"), (0.60, "Moderate"), (0.80, "High"), (1.01, "Very High"))
