import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from config import MODEL_DIR, RAW_DATA_PATH, REPORT_DIR
from ml.preprocessing import build_preprocessor, load_and_validate, save_preprocessor, split_dataset


def evaluate_model(model, X_test, y_test) -> dict:
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": round(accuracy_score(y_test, predictions), 4),
        "precision": round(precision_score(y_test, predictions, zero_division=0), 4),
        "recall": round(recall_score(y_test, predictions, zero_division=0), 4),
        "f1": round(f1_score(y_test, predictions, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_test, probabilities), 4),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "classification_report": classification_report(y_test, predictions, output_dict=True, zero_division=0),
    }


def main() -> None:
    frame = load_and_validate(RAW_DATA_PATH)
    X_train, X_test, y_train, y_test = split_dataset(frame)
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=250, max_depth=14, min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.08, random_state=42),
    }
    results = {}
    fitted = {}
    for name, estimator in models.items():
        pipeline = Pipeline([("preprocessor", build_preprocessor()), ("model", estimator)])
        pipeline.fit(X_train, y_train)
        results[name] = evaluate_model(pipeline, X_test, y_test)
        fitted[name] = pipeline

    # Keep screening recall important while preventing an overly broad model from degrading accuracy.
    eligible = [name for name, metric in results.items() if metric["accuracy"] >= 0.90]
    selected_name = max(eligible or list(results), key=lambda name: (results[name]["recall"], results[name]["roc_auc"], results[name]["f1"]))
    selected_model = fitted[selected_name]
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    joblib.dump(selected_model, MODEL_DIR / "risk_model.pkl")
    save_preprocessor(selected_model.named_steps["preprocessor"], MODEL_DIR / "scaler.pkl")
    metadata = {"selected_model": selected_name, "selection_strategy": "highest test recall among models with at least 90% test accuracy, then ROC-AUC and F1", "features": list(X_train.columns), "metrics": results}
    (MODEL_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (REPORT_DIR / "model_results.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    selected_probabilities = selected_model.predict_proba(X_test)[:, 1]
    false_positive, true_positive, _ = roc_curve(y_test, selected_probabilities)
    plt.figure(figsize=(7, 5))
    plt.plot(false_positive, true_positive, label=f"{selected_name} (AUC={results[selected_name]['roc_auc']:.3f})")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("Test ROC curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "roc_curve.png", dpi=140)
    plt.close()
    print(json.dumps({"selected_model": selected_name, "metrics": results[selected_name]}, indent=2))


if __name__ == "__main__":
    main()
