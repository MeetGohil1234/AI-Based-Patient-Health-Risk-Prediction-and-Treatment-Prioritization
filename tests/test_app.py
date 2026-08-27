from app import app


def form_data():
    return {"gender": "Female", "age": "45", "hypertension": "0", "heart_disease": "0", "smoking_history": "never", "bmi": "24", "hba1c_level": "5.2", "blood_glucose_level": "90"}


def test_assessment_workflow():
    app.config.update(TESTING=True)
    with app.test_client() as client:
        response = client.post("/predict", data=form_data())
        assert response.status_code == 302
        result = client.get(response.headers["Location"])
        assert result.status_code == 200
        assert b"Assessment result" in result.data


def test_invalid_assessment_is_rejected():
    app.config.update(TESTING=True)
    with app.test_client() as client:
        data = form_data()
        data["blood_glucose_level"] = "not-a-number"
        response = client.post("/predict", data=data)
        assert response.status_code == 400
