from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import RAW_COLUMNS, clean_adult_frame


def make_raw_adult(n: int = 240, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.integers(19, 65, n)
    education_num = rng.integers(6, 17, n)
    hours = rng.integers(20, 61, n)
    capital_gain = rng.choice([0, 0, 0, 0, 5000, 10000], n)
    capital_loss = rng.choice([0, 0, 0, 0, 1500], n)
    workclass = rng.choice(
        ["Private", "Self-emp-not-inc", "Local-gov", "?"], n, p=[0.6, 0.15, 0.2, 0.05]
    )
    marital_status = rng.choice(
        ["Married-civ-spouse", "Never-married", "Divorced"], n, p=[0.5, 0.35, 0.15]
    )
    occupation = rng.choice(
        ["Exec-managerial", "Adm-clerical", "Craft-repair", "?"], n, p=[0.3, 0.3, 0.35, 0.05]
    )
    relationship = rng.choice(["Husband", "Not-in-family", "Unmarried"], n)
    race = rng.choice(["White", "Black", "Asian-Pac-Islander"], n, p=[0.7, 0.2, 0.1])
    sex = rng.choice(["Male", "Female"], n)
    native_country = rng.choice(["United-States", "Mexico", "Canada"], n, p=[0.8, 0.1, 0.1])
    high_income = ((age > 38) & (education_num >= 12) & (hours >= 35)) | (capital_gain >= 5000)
    income = np.where(high_income, ">50K", "<=50K")
    frame = pd.DataFrame(
        {
            "age": age,
            "workclass": workclass,
            "fnlwgt": rng.integers(10_000, 400_000, n),
            "education": "Some-college",
            "education_num": education_num,
            "marital_status": marital_status,
            "occupation": occupation,
            "relationship": relationship,
            "race": race,
            "sex": sex,
            "capital_gain": capital_gain,
            "capital_loss": capital_loss,
            "hours_per_week": hours,
            "native_country": native_country,
            "income": income,
        }
    )
    return frame[RAW_COLUMNS]


@pytest.fixture
def raw_adult() -> pd.DataFrame:
    return make_raw_adult()


@pytest.fixture
def cleaned_adult(raw_adult: pd.DataFrame) -> pd.DataFrame:
    return clean_adult_frame(raw_adult)
