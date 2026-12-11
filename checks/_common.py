# SPDX-FileCopyrightText: 2026 Lisardo Prieto González
# SPDX-License-Identifier: MIT
"""Data and settings shared by the checks of every topic.

Everything that decides a number of the slides (seeds, folds, columns, how
a derived dataset is built) comes from course.json, so it is written down
once. Each topic's script imports what it needs from here.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = Path(__file__).resolve().parent
DATASETS = HERE.parent / "datasets"
COURSE = json.loads((HERE / "course.json").read_text(encoding="utf-8"))
SEED = COURSE["seed"]


def cv(kind: str = "cv"):
    """The folds of the course: "cv" (5), "inner_cv" (3) or "repeated_cv"."""
    if kind == "repeated_cv":
        return RepeatedStratifiedKFold(**COURSE["repeated_cv"])
    return KFold(**COURSE[kind])


def churn() -> pd.DataFrame:
    """Overfit Gym, as it comes."""
    return pd.read_csv(DATASETS / "churn" / "churn.csv")


def churn_xy(columns: list[str] | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Attributes and class of Overfit Gym (all attributes by default)."""
    gym = churn()
    target = COURSE["churn"]["target"]
    X = gym.drop(columns=target) if columns is None else gym[columns]
    return X, gym[target]


def rare() -> pd.DataFrame:
    """The rare version of 05.3, built as course.json says."""
    gym = churn()
    spec, target = COURSE["rare"], COURSE["churn"]["target"]
    cancels = gym[gym[target] == "yes"]
    chosen = cancels.sample(spec["cancellations"], random_state=spec["random_state"]).index
    return gym[(gym[target] == "no") | gym.index.isin(chosen)]  # filtered: original order


def rents() -> pd.DataFrame:
    """Gradient Falls, with has_lift also as a 0/1 column 'lift'."""
    flats = pd.read_csv(DATASETS / "rents" / "rents.csv")
    flats["lift"] = (flats[COURSE["rents"]["lift"]] == "yes").astype(int)
    return flats


def noise(rows: int) -> pd.DataFrame:
    """The random columns of 05.1."""
    spec = COURSE["noise"]
    values = np.random.default_rng(spec["random_state"]).standard_normal((rows, spec["columns"]))
    return pd.DataFrame(values, columns=[f"noise_{i}" for i in range(spec["columns"])])


def prep(
    numeric: list[str] | None = None, categorical: list[str] | None = None
) -> ColumnTransformer:
    """The preprocessing of 03.2: impute and scale, one-hot encode."""
    numeric = COURSE["churn"]["numeric"] if numeric is None else numeric
    categorical = COURSE["churn"]["categorical"] if categorical is None else categorical
    return ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
                ),
                numeric,
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )
