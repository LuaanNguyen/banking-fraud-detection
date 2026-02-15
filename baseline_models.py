"""
baseline_models.py
-------------------
Train and evaluate classical ML models on tabular (non-graph) features.
Models: Logistic Regression, SVM, Random Forest, XGBoost.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from evaluation import evaluate_model, print_model_report

warnings.filterwarnings("ignore")

RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------
def get_models() -> list[tuple[str, object]]:
    """Return a list of (name, estimator) tuples.

    Notes:
        - LinearSVC is used instead of RBF-SVC for scalability on large
          datasets. CalibratedClassifierCV wraps it so we can obtain
          probability estimates for ROC-AUC.
    """
    return [
        (
            "Logistic Regression",
            LogisticRegression(
                max_iter=1000,
                random_state=RANDOM_STATE,
                solver="lbfgs",
                n_jobs=-1,
            ),
        ),
        (
            "SVM (Linear)",
            CalibratedClassifierCV(
                LinearSVC(
                    max_iter=5000,
                    random_state=RANDOM_STATE,
                    dual="auto",
                ),
                cv=3,
            ),
        ),
        (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=200,
                max_depth=15,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
        (
            "XGBoost",
            XGBClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                use_label_encoder=False,
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=-1,
                verbosity=0,
            ),
        ),
    ]


# ---------------------------------------------------------------------------
# Training + evaluation pipeline
# ---------------------------------------------------------------------------
def train_and_evaluate(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    tag: str = "Baseline",
) -> list[dict]:
    """Train all models and return a list of evaluation-result dicts."""
    print(f"\n{'='*60}")
    print(f"  TRAINING {tag.upper()} MODELS")
    print(f"{'='*60}")

    results = []
    models = get_models()

    for name, model in models:
        print(f"\n  Training {name} …", end=" ", flush=True)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_prob = (
            model.predict_proba(X_test)[:, 1]
            if hasattr(model, "predict_proba")
            else None
        )

        # Full classification report
        print_model_report(name, y_test.values, y_pred)

        # Structured metrics
        result = evaluate_model(name, y_test.values, y_pred, y_prob)
        results.append(result)
        print(f"  ✓ {name} done.")

    return results
