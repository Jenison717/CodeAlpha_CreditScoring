from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "financial_history.csv"
OUTPUT_DIR = PROJECT_DIR / "output"
RANDOM_STATE = 42


def create_dataset() -> pd.DataFrame:
    feature_names = [
        "annual_income",
        "debt_to_income_ratio",
        "payment_history_score",
        "credit_utilization",
        "late_payment_count",
        "credit_age_months",
        "savings_ratio",
    ]
    x, y = make_classification(
        n_samples=5000,
        n_features=len(feature_names),
        n_informative=7,
        n_redundant=0,
        n_clusters_per_class=2,
        weights=[0.55, 0.45],
        class_sep=1.2,
        random_state=RANDOM_STATE,
    )
    frame = pd.DataFrame(x, columns=feature_names)
    frame["creditworthy"] = y
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(DATA_PATH, index=False)
    return frame


def metrics(y_true: np.ndarray, y_pred: np.ndarray, probabilities: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
    }


def main() -> None:
    data = create_dataset()
    x = data.drop(columns=["creditworthy"])
    y = data["creditworthy"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
    )

    models = {
        "logistic_regression": Pipeline(
            [
                ("scale", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=12,
            min_samples_leaf=3,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }

    results = {}
    fitted = {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        probabilities = model.predict_proba(x_test)[:, 1]
        predictions = model.predict(x_test)
        results[name] = metrics(y_test, predictions, probabilities)
        fitted[name] = model

    best_name = max(results, key=lambda name: results[name]["roc_auc"])
    best_model = fitted[best_name]
    best_predictions = best_model.predict(x_test)
    best_probabilities = best_model.predict_proba(x_test)[:, 1]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "dataset": "Synthetic financial-history dataset",
        "rows": len(data),
        "features": list(x.columns),
        "test_rows": len(x_test),
        "models": results,
        "selected_model": best_name,
        "selected_metrics": metrics(y_test, best_predictions, best_probabilities),
    }
    (OUTPUT_DIR / "metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    joblib.dump(best_model, OUTPUT_DIR / "best_model.joblib")

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(
        confusion_matrix(y_test, best_predictions),
        display_labels=["Not Creditworthy", "Creditworthy"],
    ).plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title(f"{best_name.replace('_', ' ').title()} Confusion Matrix")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
