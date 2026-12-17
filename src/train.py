"""Train, select and evaluate income models on the UCI Adult dataset."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split

from src.features import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET,
    load_adult_csv,
    split_features_target,
)
from src.modeling import (
    DEFAULT_THRESHOLD,
    MODEL_NAMES,
    build_pipeline,
    evaluate_pipeline,
    select_best_model,
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = ROOT / "data" / "raw"
DEFAULT_ARTIFACTS_DIR = ROOT / "artifacts"
DEFAULT_REPORTS_DIR = ROOT / "reports"


def _missing_counts(frame: pd.DataFrame) -> dict[str, int]:
    return {column: int(frame[column].isna().sum()) for column in FEATURE_COLUMNS}


def train_and_evaluate(
    data_dir: Path | str = DEFAULT_DATA_DIR,
    artifacts_dir: Path | str = DEFAULT_ARTIFACTS_DIR,
    reports_dir: Path | str = DEFAULT_REPORTS_DIR,
    seed: int = 42,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, Any]:
    """Run the full training workflow and write the model and metrics report."""
    data_path = Path(data_dir)
    artifacts_path = Path(artifacts_dir)
    reports_path = Path(reports_dir)
    artifacts_path.mkdir(parents=True, exist_ok=True)
    reports_path.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    train_frame = load_adult_csv(data_path / "adult.data", is_test=False)
    test_frame = load_adult_csv(data_path / "adult.test", is_test=True)
    load_seconds = time.perf_counter() - started

    if len(train_frame) == 0 or len(test_frame) == 0:
        raise ValueError("training and test frames must not be empty")

    train_split, validation_split = train_test_split(
        train_frame,
        test_size=0.2,
        random_state=seed,
        stratify=train_frame[TARGET],
    )
    train_split = train_split.reset_index(drop=True)
    validation_split = validation_split.reset_index(drop=True)

    x_train, y_train = split_features_target(train_split)
    x_validation, y_validation = split_features_target(validation_split)

    validation_metrics: dict[str, dict[str, Any]] = {}
    validation_timings: dict[str, float] = {}
    for model_name in MODEL_NAMES:
        pipeline = build_pipeline(model_name, seed=seed)
        fit_started = time.perf_counter()
        pipeline.fit(x_train, y_train)
        fit_seconds = time.perf_counter() - fit_started
        validation_metrics[model_name] = evaluate_pipeline(
            pipeline, x_validation, y_validation, threshold=threshold
        )
        validation_timings[model_name] = round(fit_seconds, 3)
        print(
            f"[validation] {model_name}: "
            f"roc_auc={validation_metrics[model_name]['roc_auc']:.4f} "
            f"f1={validation_metrics[model_name]['f1']:.4f} "
            f"precision={validation_metrics[model_name]['precision']:.4f} "
            f"recall={validation_metrics[model_name]['recall']:.4f} "
            f"fit={fit_seconds:.2f}s"
        )

    selected_model = select_best_model(validation_metrics)

    x_full_train, y_full_train = split_features_target(train_frame)
    x_test, y_test = split_features_target(test_frame)

    final_pipeline = build_pipeline(selected_model, seed=seed)
    final_fit_started = time.perf_counter()
    final_pipeline.fit(x_full_train, y_full_train)
    final_fit_seconds = time.perf_counter() - final_fit_started

    test_started = time.perf_counter()
    test_metrics = evaluate_pipeline(final_pipeline, x_test, y_test, threshold=threshold)
    test_seconds = time.perf_counter() - test_started

    trained_at = datetime.now(timezone.utc).isoformat()
    model_path = artifacts_path / "model.joblib"
    bundle = {
        "pipeline": final_pipeline,
        "model_name": selected_model,
        "threshold": threshold,
        "feature_columns": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "trained_at": trained_at,
        "sklearn_version": sklearn.__version__,
        "seed": seed,
    }
    joblib.dump(bundle, model_path)

    report: dict[str, Any] = {
        "dataset": {
            "name": "UCI Adult (Census Income)",
            "source": "https://archive.ics.uci.edu/dataset/2/adult",
            "train_rows": int(len(train_frame)),
            "test_rows": int(len(test_frame)),
            "train_positive_rate": round(float(train_frame[TARGET].mean()), 4),
            "test_positive_rate": round(float(test_frame[TARGET].mean()), 4),
            "feature_count": len(FEATURE_COLUMNS),
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "dropped_columns": ["fnlwgt", "education"],
            "missing_values_train": _missing_counts(train_frame),
            "missing_values_test": _missing_counts(test_frame),
        },
        "split": {
            "validation_fraction_of_official_train": 0.2,
            "inner_train_rows": int(len(train_split)),
            "validation_rows": int(len(validation_split)),
            "seed": seed,
        },
        "validation": validation_metrics,
        "selection_metric": "roc_auc",
        "selected_model": selected_model,
        "threshold": threshold,
        "test": test_metrics,
        "timings_seconds": {
            "load_and_clean": round(load_seconds, 3),
            "validation_fits": validation_timings,
            "final_fit": round(final_fit_seconds, 3),
            "test_evaluation": round(test_seconds, 3),
            "total": round(time.perf_counter() - started, 3),
        },
        "model_artifact": {
            "path": f"{artifacts_path.name}/{model_path.name}",
            "bytes": model_path.stat().st_size,
        },
        "environment": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "trained_at": trained_at,
    }
    report_path = reports_path / "metrics.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")

    print(
        f"[test] {selected_model}: "
        f"accuracy={test_metrics['accuracy']:.4f} "
        f"precision={test_metrics['precision']:.4f} "
        f"recall={test_metrics['recall']:.4f} "
        f"f1={test_metrics['f1']:.4f} "
        f"roc_auc={test_metrics['roc_auc']:.4f}"
    )
    print(f"saved model to {model_path} ({model_path.stat().st_size:,} bytes)")
    print(f"saved report to {report_path}")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args(argv)
    try:
        train_and_evaluate(
            data_dir=args.data_dir,
            artifacts_dir=args.artifacts_dir,
            reports_dir=args.reports_dir,
            seed=args.seed,
            threshold=args.threshold,
        )
    except Exception as exc:
        print(f"training failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
