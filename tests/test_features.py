from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET,
    build_preprocessor,
    clean_adult_frame,
    load_adult_csv,
    split_features_target,
)


def raw_row(**overrides):
    row = {
        "age": 39,
        "workclass": "State-gov",
        "fnlwgt": 77516,
        "education": "Bachelors",
        "education_num": 13,
        "marital_status": "Never-married",
        "occupation": "Adm-clerical",
        "relationship": "Not-in-family",
        "race": "White",
        "sex": "Male",
        "capital_gain": 2174,
        "capital_loss": 0,
        "hours_per_week": 40,
        "native_country": "United-States",
        "income": "<=50K",
    }
    row.update(overrides)
    return row


def test_clean_adult_frame_strips_missing_and_test_labels() -> None:
    frame = pd.DataFrame(
        [
            raw_row(workclass=" ? ", income=" <=50K. "),
            raw_row(occupation="?", income=">50K.", age=" 50 "),
        ]
    )
    cleaned = clean_adult_frame(frame)
    assert list(cleaned.columns) == FEATURE_COLUMNS + [TARGET]
    assert "fnlwgt" not in cleaned.columns
    assert "education" not in cleaned.columns
    assert pd.isna(cleaned.loc[0, "workclass"])
    assert pd.isna(cleaned.loc[1, "occupation"])
    assert cleaned["income"].tolist() == [0, 1]
    assert cleaned.loc[1, "age"] == 50


def test_clean_adult_frame_rejects_unknown_label() -> None:
    frame = pd.DataFrame([raw_row(income="maybe")])
    with pytest.raises(ValueError, match="unexpected income labels"):
        clean_adult_frame(frame)


def test_clean_adult_frame_requires_all_columns() -> None:
    frame = pd.DataFrame([raw_row()]).drop(columns=["age"])
    with pytest.raises(ValueError, match="missing required columns"):
        clean_adult_frame(frame)


def test_load_adult_csv_skips_test_header_and_parses_labels(tmp_path) -> None:
    test_file = tmp_path / "adult.test"
    rows = [
        raw_row(income="<=50K."),
        raw_row(income=">50K.", age=51),
    ]
    lines = ["|1x3 Cross validator"]
    for row in rows:
        lines.append(", ".join(str(row[column]) for column in row))
    test_file.write_text("\n".join(lines) + "\n")

    loaded = load_adult_csv(test_file, is_test=True)
    assert len(loaded) == 2
    assert loaded["income"].tolist() == [0, 1]
    assert loaded["age"].tolist() == [39, 51]


def test_preprocessor_handles_missing_values_and_unseen_categories(cleaned_adult) -> None:
    features, target = split_features_target(cleaned_adult)
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(features)
    assert transformed.shape[0] == len(cleaned_adult)
    assert transformed.shape[1] > len(FEATURE_COLUMNS)
    assert np.isfinite(transformed).all()

    unseen = features.iloc[[0]].copy()
    unseen["age"] = unseen["age"].astype(float)
    unseen.loc[:, "workclass"] = "Space-force"
    unseen.loc[:, "age"] = np.nan
    unseen.loc[:, "native_country"] = "Atlantis"
    transformed_unseen = preprocessor.transform(unseen)
    assert transformed_unseen.shape[0] == 1
    assert np.isfinite(transformed_unseen).all()
    assert set(NUMERIC_FEATURES).issubset(FEATURE_COLUMNS)
    assert set(CATEGORICAL_FEATURES).issubset(FEATURE_COLUMNS)
    assert target.nunique() == 2
