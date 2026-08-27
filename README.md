# AI-Based Patient Health Risk Prediction and Treatment Prioritization

An educational clinical decision-support prototype for estimating diabetes-related risk, classifying clinical review priority, and demonstrating scheduling under limited review slots. It is not a diagnostic or treatment-prescription system.

## Problem and objectives

Healthcare systems may face difficulties in identifying patients who require earlier clinical attention when large numbers of patient assessments must be processed. This project develops an AI-based clinical decision-support prototype that uses supervised machine learning to estimate health risk, fuzzy logic to determine patient priority, and optimization techniques to demonstrate efficient scheduling and healthcare resource allocation.

The project compares Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting using accuracy, precision, recall, F1, ROC-AUC, and confusion matrices. Selection prioritizes held-out test recall, then ROC-AUC and F1, because this is a screening demonstration. The fuzzy system combines predicted risk, an indicator-derived clinical concern score, and comorbidity. A greedy scheduler maximizes priority score subject to 10 daily review slots.
compares Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting using accuracy, precision, recall, F1, ROC-AUC, and confusion matrices. Selection prioritizes held-out test recall among models achieving at least 90% test accuracy, then ROC-AUC and F1, because this is a screening demonstration. The fuzzy system combines predicted risk, an indicator-derived clinical concern score, and comorbidity. A greedy scheduler maximizes priority score subject to 10 daily review slots.

## Dataset

Source: [Kaggle Diabetes Prediction Dataset](https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset). The original CSV is stored unchanged at `data/raw/diabetes_prediction_dataset.csv`. Features are gender, age, hypertension, heart disease, smoking history, BMI, HbA1c level, and blood glucose level; `diabetes` is the target.

## Setup and run

```powershell
venv\Scripts\activate
pip install -r requirements.txt
python -m ml.prepare_data
python -m ml.train
python -m pytest
python app.py
```

Open `http://127.0.0.1:5000`. Pages include assessment, result, history, analytics, model performance, and the 10-slot review queue. EDA charts and model metrics are written to `reports/`.

## Architecture

`ml/` contains leakage-safe preprocessing, EDA, training, and prediction. `fuzzy/` contains scikit-fuzzy membership functions and rules. `optimization/` contains explainable priority scheduling. `database/` contains SQLite schema and parameterized access. `templates/` and `static/` provide the Flask dashboard.

## SDG connection

SDG 3: demonstrates earlier risk identification and clinical review prioritization. SDG 10: demonstrates a consistent, data-driven resource allocation mechanism. The prototype does not claim to eliminate inequality or establish clinical effectiveness.

## Limitations and disclaimer

The model is trained on one public dataset, uses project-defined risk thresholds and weights, and has not been clinically validated. Model feature contribution is not causation. No prescriptions, drug dosages, diagnoses, or treatment recommendations are generated. Professional clinical judgment remains essential.

## Future scope

External validation, calibration, fairness analysis, privacy review, model monitoring, richer clinical features, authenticated access, and a clinically governed evaluation would be required before any real-world use.
