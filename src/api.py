"""FastAPI prediction service for the trained income model."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = ROOT / "artifacts" / "model.joblib"
DEFAULT_METRICS_PATH = ROOT / "reports" / "metrics.json"


class PredictionRequest(BaseModel):
    age: int = Field(ge=17, le=100, examples=[37])
    workclass: str = Field(min_length=1, examples=["Private"])
    education_num: int = Field(ge=1, le=16, examples=[13])
    marital_status: str = Field(min_length=1, examples=["Married-civ-spouse"])
    occupation: str = Field(min_length=1, examples=["Exec-managerial"])
    relationship: str = Field(min_length=1, examples=["Husband"])
    race: str = Field(min_length=1, examples=["White"])
    sex: str = Field(min_length=1, examples=["Male"])
    capital_gain: float = Field(ge=0, examples=[0])
    capital_loss: float = Field(ge=0, examples=[0])
    hours_per_week: float = Field(ge=1, le=99, examples=[40])
    native_country: str = Field(min_length=1, examples=["United-States"])


class PredictionResponse(BaseModel):
    prediction: str
    probability_over_50k: float
    threshold: float
    model_name: str


def _load_metrics(metrics_path: Path) -> dict[str, Any] | None:
    if not metrics_path.exists():
        return None
    try:
        return json.loads(metrics_path.read_text())
    except (OSError, ValueError):
        return None


def create_app(
    model_path: Path | str | None = None,
    metrics_path: Path | str | None = None,
) -> FastAPI:
    resolved_model_path = Path(
        model_path or os.getenv("MODEL_PATH") or DEFAULT_MODEL_PATH
    )
    resolved_metrics_path = Path(
        metrics_path or os.getenv("METRICS_PATH") or DEFAULT_METRICS_PATH
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.model_path = resolved_model_path
        app.state.metrics_path = resolved_metrics_path
        app.state.bundle = None
        app.state.load_error = None
        try:
            app.state.bundle = joblib.load(resolved_model_path)
        except Exception as exc:
            app.state.load_error = f"could not load model at {resolved_model_path}: {exc}"
        yield

    app = FastAPI(
        title="Income Prediction API",
        description=(
            "Serves predictions from a model trained on the UCI Adult dataset. "
            "Predictions are for demonstration only and must not be used for real decisions."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    def require_bundle() -> dict[str, Any]:
        bundle = app.state.bundle
        if bundle is None:
            raise HTTPException(
                status_code=503,
                detail=app.state.load_error or "model is not loaded; run python -m src.train",
            )
        return bundle

    @app.get("/health")
    def health() -> dict[str, Any]:
        bundle = app.state.bundle
        if bundle is None:
            raise HTTPException(
                status_code=503,
                detail=app.state.load_error or "model is not loaded; run python -m src.train",
            )
        return {
            "status": "ok",
            "model_loaded": True,
            "model_name": bundle["model_name"],
            "threshold": bundle["threshold"],
        }

    @app.get("/model-info")
    def model_info() -> dict[str, Any]:
        bundle = require_bundle()
        report = _load_metrics(app.state.metrics_path)
        return {
            "model_name": bundle["model_name"],
            "threshold": bundle["threshold"],
            "feature_columns": bundle["feature_columns"],
            "trained_at": bundle.get("trained_at"),
            "sklearn_version": bundle.get("sklearn_version"),
            "test_metrics": report.get("test") if report else None,
            "dataset": report.get("dataset") if report else None,
        }

    @app.post("/predict", response_model=PredictionResponse)
    def predict(request: PredictionRequest) -> PredictionResponse:
        bundle = require_bundle()
        feature_columns = bundle["feature_columns"]
        row = request.model_dump()
        frame = pd.DataFrame([{column: row[column] for column in feature_columns}])
        probability = float(bundle["pipeline"].predict_proba(frame)[0, 1])
        threshold = float(bundle["threshold"])
        prediction = ">50K" if probability >= threshold else "<=50K"
        return PredictionResponse(
            prediction=prediction,
            probability_over_50k=round(probability, 4),
            threshold=threshold,
            model_name=bundle["model_name"],
        )

    return app


app = create_app()
