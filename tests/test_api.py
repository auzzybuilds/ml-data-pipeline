from __future__ import annotations

import json

import joblib
import pytest
from fastapi.testclient import TestClient

from src.api import create_app
from src.features import FEATURE_COLUMNS, split_features_target
from src.modeling import build_pipeline

VALID_PAYLOAD = {
    "age": 37,
    "workclass": "Private",
    "education_num": 13,
    "marital_status": "Married-civ-spouse",
    "occupation": "Exec-managerial",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "capital_gain": 0,
    "capital_loss": 0,
    "hours_per_week": 40,
    "native_country": "United-States",
}


@pytest.fixture
def model_bundle(tmp_path, cleaned_adult):
    features, target = split_features_target(cleaned_adult)
    pipeline = build_pipeline("logistic_regression", seed=42)
    pipeline.fit(features, target)
    bundle = {
        "pipeline": pipeline,
        "model_name": "logistic_regression",
        "threshold": 0.5,
        "feature_columns": FEATURE_COLUMNS,
        "trained_at": "2026-01-01T00:00:00+00:00",
        "sklearn_version": "test",
    }
    model_path = tmp_path / "model.joblib"
    joblib.dump(bundle, model_path)
    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "test": {"accuracy": 0.8, "roc_auc": 0.85},
                "dataset": {"name": "synthetic", "train_rows": len(cleaned_adult)},
            }
        )
    )
    return model_path, metrics_path


@pytest.fixture
def client(model_bundle):
    model_path, metrics_path = model_bundle
    application = create_app(model_path=model_path, metrics_path=metrics_path)
    with TestClient(application) as test_client:
        yield test_client


def test_health_and_model_info(client) -> None:
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {
        "status": "ok",
        "model_loaded": True,
        "model_name": "logistic_regression",
        "threshold": 0.5,
    }

    info = client.get("/model-info")
    assert info.status_code == 200
    data = info.json()
    assert data["model_name"] == "logistic_regression"
    assert data["feature_columns"] == FEATURE_COLUMNS
    assert data["test_metrics"]["accuracy"] == 0.8
    assert data["dataset"]["name"] == "synthetic"


def test_predict_returns_probability_and_label(client) -> None:
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200
    data = response.json()
    assert data["prediction"] in {"<=50K", ">50K"}
    assert 0.0 <= data["probability_over_50k"] <= 1.0
    assert data["threshold"] == 0.5
    assert data["model_name"] == "logistic_regression"


def test_predict_accepts_unseen_categories(client) -> None:
    payload = {**VALID_PAYLOAD, "workclass": "Space-force", "native_country": "Atlantis"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert 0.0 <= response.json()["probability_over_50k"] <= 1.0


def test_predict_rejects_invalid_payloads(client) -> None:
    assert client.post("/predict", json={**VALID_PAYLOAD, "age": 5}).status_code == 422
    assert client.post("/predict", json={**VALID_PAYLOAD, "hours_per_week": 200}).status_code == 422
    missing = dict(VALID_PAYLOAD)
    missing.pop("education_num")
    assert client.post("/predict", json=missing).status_code == 422


def test_missing_model_returns_503(tmp_path) -> None:
    application = create_app(
        model_path=tmp_path / "missing.joblib",
        metrics_path=tmp_path / "missing.json",
    )
    with TestClient(application) as test_client:
        health = test_client.get("/health")
        assert health.status_code == 503
        prediction = test_client.post("/predict", json=VALID_PAYLOAD)
        assert prediction.status_code == 503
        assert "could not load model" in prediction.json()["detail"]
