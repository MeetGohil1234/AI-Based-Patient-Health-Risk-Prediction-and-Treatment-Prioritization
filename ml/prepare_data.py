import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from config import RAW_DATA_PATH, REPORT_DIR, PROCESSED_DIR
from ml.preprocessing import load_and_validate, save_processed_splits, split_dataset


def run_eda(frame: pd.DataFrame, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    plots = {
        "class_distribution": ("diabetes", "Diabetes class distribution"),
        "age_distribution": ("age", "Age distribution"),
        "bmi_distribution": ("bmi", "BMI distribution"),
        "blood_glucose_distribution": ("blood_glucose_level", "Blood glucose distribution"),
        "hba1c_distribution": ("HbA1c_level", "HbA1c distribution"),
    }
    for filename, (column, title) in plots.items():
        plt.figure(figsize=(8, 5))
        sns.histplot(data=frame, x=column, hue="diabetes" if column != "diabetes" else None, discrete=column == "diabetes")
        plt.title(title)
        plt.tight_layout()
        plt.savefig(output_dir / f"{filename}.png", dpi=140)
        plt.close()

    for column, filename in [("hypertension", "hypertension_vs_diabetes"), ("heart_disease", "heart_disease_vs_diabetes"), ("smoking_history", "smoking_vs_diabetes")]:
        plt.figure(figsize=(8, 5))
        sns.countplot(data=frame, x=column, hue="diabetes")
        plt.title(f"{column} vs diabetes")
        plt.tight_layout()
        plt.savefig(output_dir / f"{filename}.png", dpi=140)
        plt.close()

    plt.figure(figsize=(9, 7))
    sns.heatmap(frame.select_dtypes("number").corr(), annot=True, fmt=".2f", cmap="RdYlBu_r")
    plt.title("Numeric feature correlation")
    plt.tight_layout()
    plt.savefig(output_dir / "correlation_heatmap.png", dpi=140)
    plt.close()

    return {
        "shape": list(frame.shape),
        "missing_values": frame.isna().sum().to_dict(),
        "duplicate_rows": int(frame.duplicated().sum()),
        "class_distribution": frame["diabetes"].value_counts().sort_index().to_dict(),
        "numeric_summary": frame.describe().round(3).to_dict(),
        "categorical_values": {column: sorted(frame[column].dropna().unique().tolist()) for column in ["gender", "smoking_history"]},
    }


def main() -> None:
    frame = load_and_validate(RAW_DATA_PATH)
    train_x, test_x, train_y, test_y = split_dataset(frame)
    save_processed_splits(train_x, test_x, train_y, test_y, PROCESSED_DIR)
    summary = run_eda(frame, REPORT_DIR / "eda")
    (REPORT_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Prepared {len(frame):,} rows: {len(train_x):,} train / {len(test_x):,} test")


if __name__ == "__main__":
    main()
