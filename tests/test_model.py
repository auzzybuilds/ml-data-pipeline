from __future__ import annotations

import json

import joblib
import pytest

from src.features import FEATURE_COLUMNS, TARGET, clean_adult_frame, split_features_target
from src.modeling import (
    MODEL_NAMES,
    build_pipeline,
    evaluate_pipeline,
    select_best_model,
)
from src.train import train_and_evaluate
from tests.conftest import make_raw_adult


def test_build_pipeline_rejects_unknown_model() -> None:
    with pytest.raises(ValueError, match="unknown model"):
        build_pipeline("magic")


def test_evaluate_pipeline_returns_consistent_metrics(cleaned_adult) -> None:
    features, target = split_features_target(cleaned_adult)
    pipeline = build_pipeline("logistic_regression", seed=42)
    pipeline.fit(features, target)
    metrics = evaluate_pipeline(pipeline, features, target)
    assert metrics["threshold"] == 0.5
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"):
        assert 0.0 <= metrics[key] <= 1.0
    matrix = metrics["confusion_matrix"]
    assert sum(matrix.values()) == len(cleaned_adult)
    assert set(matrix) == {"true_negative", "false_positive", "false_negative", "true_positive"}


def test_select_best_model_uses_roc_auc() -> None:
    metrics = {
        "logistic_regression": {"roc_auc": 0.81},
        "hist_gradient_boosting": {"roc_auc": 0.88},
    }
    assert select_best_model(metrics) == "hist_gradient_boosting"
    with pytest.raises(ValueError):
        select_best_model({})


def test_train_and_evaluate_end_to_end_on_synthetic_files(tmp_path) -> None:
    data_dir = tmp_path / "data"
    artifacts_dir = tmp_path / "artifacts"
    reports_dir = tmp_path / "reports"
    data_dir.mkdir()

    train_raw = make_raw_adult(n=260, seed=11)
    test_raw = make_raw_adult(n=90, seed=99)
    train_raw.to_csv(data_dir / "adult.data", header=False, index=False)
    test_with_periods = test_raw.copy()
    test_with_periods[TARGET] = test_with_periods[TARGET] + "."
    with (data_dir / "adult.test").open("w") as handle:
        handle.write("|1x3 Cross validator\n")
        test_with_periods.to_csv(handle, header=False, index=False)

    report = train_and_evaluate(
        data_dir=data_dir,
        artifacts_dir=artifacts_dir,
        reports_dir=reports_dir,
        seed=42,
    )

    assert (artifacts_dir / "model.joblib").exists()
    assert (reports_dir / "metrics.json").exists()
    saved = json.loads((reports_dir / "metrics.json").read_text())
    assert saved["dataset"]["train_rows"] == 260
    assert saved["dataset"]["test_rows"] == 90
    assert set(saved["validation"]) == set(MODEL_NAMES)
    assert saved["selected_model"] in MODEL_NAMES
    assert saved["test"]["confusion_matrix"]
    assert saved["timings_seconds"]["total"] > 0
    assert report["selected_model"] == saved["selected_model"]

    bundle = joblib.load(artifacts_dir / "model.joblib")
    assert bundle["feature_columns"] == FEATURE_COLUMNS
    features, _ = split_features_target(clean_adult_frame(test_raw))
    probabilities = bundle["pipeline"].predict_proba(features.iloc[:3])[:, 1]
    assert len(probabilities) == 3
    assert all(0.0 <= float(value) <= 1.0 for value in probabilities)
