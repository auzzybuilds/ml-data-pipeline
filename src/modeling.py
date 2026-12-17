"""Candidate models, metrics and model selection."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from src.features import build_preprocessor

MODEL_NAMES = ("logistic_regression", "hist_gradient_boosting")
DEFAULT_THRESHOLD = 0.5


def build_pipeline(model_name: str, seed: int = 42) -> Pipeline:
    """Return an unfitted preprocessing + classifier pipeline."""
    if model_name == "logistic_regression":
        classifier = LogisticRegression(max_iter=2000, random_state=seed)
    elif model_name == "hist_gradient_boosting":
        classifier = HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.06,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
            random_state=seed,
        )
    else:
        raise ValueError(f"unknown model: {model_name}")
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", classifier),
        ]
    )


def evaluate_pipeline(
    pipeline: Pipeline,
    features: Any,
    target: Any,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, Any]:
    """Compute classification metrics at a fixed probability threshold."""
    probabilities = pipeline.predict_proba(features)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(target, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "accuracy": round(float(accuracy_score(target, predictions)), 4),
        "precision": round(float(precision_score(target, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(target, predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(target, predictions, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(target, probabilities)), 4),
        "average_precision": round(float(average_precision_score(target, probabilities)), 4),
        "predicted_positive_rate": round(float(np.mean(predictions)), 4),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
    }


def select_best_model(validation_metrics: dict[str, dict[str, Any]]) -> str:
    """Select the candidate with the highest validation ROC AUC."""
    if not validation_metrics:
        raise ValueError("validation_metrics is empty")
    return max(validation_metrics, key=lambda name: validation_metrics[name]["roc_auc"])
