from fuzzy.fuzzy_system import assess_priority, clinical_concern_score
from optimization.scheduler import prioritize_patients


def patient(**overrides):
    value = {"gender": "Female", "age": 45, "hypertension": 0, "heart_disease": 0, "smoking_history": "never", "bmi": 24, "HbA1c_level": 5.2, "blood_glucose_level": 90}
    value.update(overrides)
    return value


def test_concern_score_is_bounded():
    assert 0 <= clinical_concern_score(patient()) <= 100


def test_fuzzy_priority_returns_valid_category():
    result = assess_priority(patient(blood_glucose_level=250, HbA1c_level=10, hypertension=1, heart_disease=1), 0.9)
    assert 0 <= result["fuzzy_score"] <= 100
    assert result["priority_category"] in {"Routine", "Moderate", "High", "Urgent"}


def test_scheduler_assigns_only_available_slots():
    patients = [{"patient_identifier": str(i), "priority_score": i} for i in range(5)]
    result = prioritize_patients(patients, 2)
    assert sum(row["assigned_slot"] is not None for row in result) == 2
    assert result[0]["priority_score"] == 4


def test_scheduler_zero_slots():
    result = prioritize_patients([{"patient_identifier": "A", "priority_score": 10}], 0)
    assert result[0]["status"] == "Waitlist"
