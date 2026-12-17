"""Data loading, cleaning and feature preprocessing for the Adult dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAW_COLUMNS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country",
    "income",
]

NUMERIC_FEATURES = [
    "age",
    "education_num",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
]

CATEGORICAL_FEATURES = [
    "workclass",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native_country",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "income"
POSITIVE_LABEL = ">50K"
NEGATIVE_LABEL = "<=50K"


def clean_adult_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Clean a raw Adult frame and return only model features plus target.

    - strips whitespace around values
    - treats "?" and empty strings as missing
    - removes the trailing period from test-set labels (">50K." -> ">50K")
    - drops fnlwgt (census sampling weight) and education (duplicate of
      education_num)
    """
    missing_columns = [column for column in RAW_COLUMNS if column not in frame.columns]
    if missing_columns:
        raise ValueError(f"missing required columns: {missing_columns}")

    cleaned = frame.copy()
    for column in NUMERIC_FEATURES:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    for column in CATEGORICAL_FEATURES:
        series = cleaned[column].astype("string").str.strip()
        series = series.replace({"": pd.NA, "?": pd.NA})
        # sklearn's imputers expect object arrays with np.nan, not pandas NA.
        cleaned[column] = series.astype(object).where(series.notna(), np.nan)

    labels = cleaned[TARGET].astype("string").str.strip().str.rstrip(".")
    cleaned[TARGET] = labels.map({NEGATIVE_LABEL: 0, POSITIVE_LABEL: 1})
    if cleaned[TARGET].isna().any():
        bad = sorted(set(labels[cleaned[TARGET].isna()].dropna().tolist()))
        raise ValueError(f"unexpected income labels: {bad}")

    cleaned[TARGET] = cleaned[TARGET].astype("int64")
    return cleaned[FEATURE_COLUMNS + [TARGET]].reset_index(drop=True)


def load_adult_csv(path: Path | str, is_test: bool = False) -> pd.DataFrame:
    """Read an Adult CSV file and return the cleaned frame."""
    frame = pd.read_csv(
        path,
        names=RAW_COLUMNS,
        skiprows=1 if is_test else 0,
        skipinitialspace=True,
        na_values=["?"],
        keep_default_na=True,
    )
    return clean_adult_frame(frame)


def split_features_target(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return frame[FEATURE_COLUMNS].copy(), frame[TARGET].astype("int64").copy()


def build_preprocessor() -> ColumnTransformer:
    """Build the shared feature pipeline used by every candidate model."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
