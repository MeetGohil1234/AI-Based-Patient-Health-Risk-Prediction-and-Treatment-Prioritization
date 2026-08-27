from pathlib import Path

import joblib
import pandas as pd

from config import FEATURE_COLUMNS, MODEL_DIR, RISK_THRESHOLDS


def risk_category(probability: float) -> str:
    for upper_bound, label in RISK_THRESHOLDS:
        if probability < upper_bound:
            return label
    return "Very High"


def predict_risk(patient: dict, model_path: str | Path = MODEL_DIR / "risk_model.pkl") -> dict:
    model = joblib.load(model_path)
    row = pd.DataFrame([{column: patient[column] for column in FEATURE_COLUMNS}])
    probability = float(model.predict_proba(row)[0, 1])
    return {"probability": probability, "category": risk_category(probability), "model_name": model.named_steps["model"].__class__.__name__}


def feature_contributions(patient: dict, model_path: str | Path = MODEL_DIR / "risk_model.pkl") -> list[dict]:
    model = joblib.load(model_path)
    preprocessor = model.named_steps["preprocessor"]
    estimator = model.named_steps["model"]
    transformed = preprocessor.transform(pd.DataFrame([{column: patient[column] for column in FEATURE_COLUMNS}]))[0]
    names = preprocessor.get_feature_names_out()
    if hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_ * abs(transformed)
    else:
        values = abs(estimator.coef_[0] * transformed)
    ranked = sorted(zip(names, values), key=lambda item: item[1], reverse=True)
    return [{"feature": name, "contribution": round(float(value), 4)} for name, value in ranked[:6]]
