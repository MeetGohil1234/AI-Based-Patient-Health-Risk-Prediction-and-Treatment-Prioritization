import json
import os
import uuid

from flask import Flask, flash, redirect, render_template, request, url_for

from config import DATABASE_PATH, MODEL_DIR, REPORT_DIR
from database.database import create_assessment, get_assessment, init_db, list_assessments, replace_schedule
from fuzzy.fuzzy_system import assess_priority
from ml.predict import feature_contributions, predict_risk
from optimization.scheduler import prioritize_patients


app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET_KEY", "development-only-key")
init_db(DATABASE_PATH)


def parse_patient(form) -> dict:
    try:
        patient = {
            "patient_identifier": f"PAT-{uuid.uuid4().hex[:8].upper()}",
            "gender": form.get("gender", "").strip(),
            "age": float(form.get("age", "")),
            "hypertension": int(form.get("hypertension", "")),
            "heart_disease": int(form.get("heart_disease", "")),
            "smoking_history": form.get("smoking_history", "").strip(),
            "bmi": float(form.get("bmi", "")),
            "HbA1c_level": float(form.get("hba1c_level", "")),
            "blood_glucose_level": float(form.get("blood_glucose_level", "")),
        }
    except (TypeError, ValueError):
        raise ValueError("All assessment fields must contain valid values.")
    if patient["gender"] not in {"Female", "Male", "Other"} or patient["smoking_history"] not in {"never", "No Info", "current", "former", "ever", "not current"}:
        raise ValueError("Select valid categorical values.")
    if not (0 <= patient["age"] <= 120 and 10 <= patient["bmi"] <= 80 and 3 <= patient["HbA1c_level"] <= 20 and 20 <= patient["blood_glucose_level"] <= 500):
        raise ValueError("One or more numeric values are outside the permitted demonstration range.")
    if patient["hypertension"] not in {0, 1} or patient["heart_disease"] not in {0, 1}:
        raise ValueError("Binary clinical indicators must be 0 or 1.")
    return patient


@app.route("/")
def index():
    assessments = list_assessments(DATABASE_PATH)
    return render_template("index.html", total=len(assessments))


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return render_template("prediction.html")
    try:
        patient = parse_patient(request.form)
        prediction = predict_risk(patient)
        priority = assess_priority(patient, prediction["probability"])
        patient_id = create_assessment(DATABASE_PATH, patient, prediction, priority)
        return redirect(url_for("results", patient_id=patient_id))
    except (ValueError, FileNotFoundError) as error:
        flash(str(error), "danger")
        return render_template("prediction.html"), 400


@app.route("/results/<int:patient_id>")
def results(patient_id):
    assessment = get_assessment(DATABASE_PATH, patient_id)
    if assessment is None:
        return render_template("error.html", message="Assessment not found."), 404
    patient = dict(assessment)
    patient["HbA1c_level"] = patient["hba1c_level"]
    contributions = feature_contributions(patient)
    return render_template("results.html", assessment=assessment, contributions=contributions)


@app.route("/patients")
def patients():
    return render_template("patients.html", assessments=list_assessments(DATABASE_PATH))


@app.route("/dashboard")
def dashboard():
    assessments = [dict(row) for row in list_assessments(DATABASE_PATH)]
    return render_template("dashboard.html", assessments=json.dumps(assessments))


@app.route("/schedule")
def schedule():
    assessments = [dict(row) for row in list_assessments(DATABASE_PATH)]
    ranked = prioritize_patients(assessments, available_slots=10)
    replace_schedule(DATABASE_PATH, ranked)
    return render_template("schedule.html", patients=ranked, available_slots=10)


@app.route("/model-performance")
def model_performance():
    report_path = REPORT_DIR / "model_results.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {"metrics": {}}
    return render_template("model_performance.html", report=report)


if __name__ == "__main__":
    app.run(debug=True)
