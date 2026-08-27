import sqlite3
from pathlib import Path


def connect(path: str | Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def init_db(path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with connect(path) as connection:
        connection.executescript((Path(__file__).with_name("schema.sql")).read_text(encoding="utf-8"))


def create_assessment(path: str | Path, patient: dict, prediction: dict, priority: dict) -> int:
    identifier = patient["patient_identifier"]
    with connect(path) as connection:
        cursor = connection.execute(
            "INSERT INTO patients (patient_identifier, gender, age, hypertension, heart_disease, smoking_history, bmi, hba1c_level, blood_glucose_level) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (identifier, patient["gender"], patient["age"], patient["hypertension"], patient["heart_disease"], patient["smoking_history"], patient["bmi"], patient["HbA1c_level"], patient["blood_glucose_level"]),
        )
        patient_id = cursor.lastrowid
        connection.execute("INSERT INTO predictions (patient_id, risk_probability, risk_category, model_name) VALUES (?, ?, ?, ?)", (patient_id, prediction["probability"], prediction["category"], prediction["model_name"]))
        final_score = 0.50 * prediction["probability"] * 100 + 0.30 * priority["fuzzy_score"] + 0.20 * priority["clinical_concern_score"]
        connection.execute("INSERT INTO priorities (patient_id, fuzzy_score, priority_score, priority_category) VALUES (?, ?, ?, ?)", (patient_id, priority["fuzzy_score"], final_score, priority["priority_category"]))
        return int(patient_id)


def get_assessment(path: str | Path, patient_id: int):
    with connect(path) as connection:
        return connection.execute("SELECT p.*, pr.risk_probability, pr.risk_category, pr.model_name, q.fuzzy_score, q.priority_score, q.priority_category FROM patients p JOIN predictions pr ON pr.patient_id = p.id JOIN priorities q ON q.patient_id = p.id WHERE p.id = ?", (patient_id,)).fetchone()


def list_assessments(path: str | Path):
    with connect(path) as connection:
        return connection.execute("SELECT p.*, pr.risk_probability, pr.risk_category, q.fuzzy_score, q.priority_score, q.priority_category FROM patients p JOIN predictions pr ON pr.patient_id = p.id JOIN priorities q ON q.patient_id = p.id ORDER BY p.created_at DESC").fetchall()


def replace_schedule(path: str | Path, ranked: list[dict]) -> None:
    with connect(path) as connection:
        connection.execute("DELETE FROM schedules")
        connection.executemany("INSERT INTO schedules (patient_id, priority_score, assigned_slot, status) VALUES (?, ?, ?, ?)", [(p["id"], p["priority_score"], p["assigned_slot"], p["status"]) for p in ranked])
