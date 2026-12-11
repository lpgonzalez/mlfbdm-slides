# SPDX-FileCopyrightText: 2026 Lisardo Prieto González
# SPDX-License-Identifier: MIT
"""Numbers of deck 02.3 (decision trees). See run.py."""

import numpy as np
import pandas as pd
from _common import COURSE, DATASETS, churn, cv, rents
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


def entropy(labels) -> float:
    shares = pd.Series(labels).value_counts(normalize=True)
    return float(-(shares * np.log2(shares)).sum())


def split_entropy(data, column, target="play") -> float:
    return sum(len(b) / len(data) * entropy(b[target]) for _, b in data.groupby(column))


def best_threshold(data, column) -> tuple[float, float]:
    values = np.sort(data[column].unique())
    candidates = (values[:-1] + values[1:]) / 2
    scores = [split_entropy(data.assign(below=data[column] <= t), "below") for t in candidates]
    best = int(np.argmin(scores))
    return candidates[best], scores[best]


def compute() -> dict:
    out = {}
    tennis = pd.read_csv(DATASETS / "tennis" / "tennis.csv")
    before = entropy(tennis["play"])
    out["entropy_before"] = before
    out["entropy_sky"] = split_entropy(tennis, "sky")
    out["gain_sky"] = before - out["entropy_sky"]
    for column in ["humidity", "temperature"]:
        t, h = best_threshold(tennis, column)
        out[f"threshold_{column}"] = t
        out[f"entropy_{column}"] = h
        out[f"gain_{column}"] = before - h
    out["entropy_windy"] = split_entropy(tennis, "windy")
    out["gain_windy"] = before - out["entropy_windy"]

    gym = churn()
    gym["monthly"] = (gym["contract"] == "monthly").astype(int)
    cols = COURSE["churn"]["five"] + ["monthly"]
    X, y = gym[cols], gym[COURSE["churn"]["target"]]
    tree = lambda d: DecisionTreeClassifier(max_depth=d, random_state=42)  # noqa: E731
    out["tree_depth2"] = cross_val_score(tree(2), X, y, cv=cv()).mean()
    out["tree_depth1"] = cross_val_score(tree(1), X, y, cv=cv()).mean()
    out["trivial"] = cross_val_score(DummyClassifier(), X, y, cv=cv()).mean()
    five = COURSE["churn"]["five"]
    out["knn"] = cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(15)),
                                 gym[five], y, cv=cv()).mean()  # fmt: skip

    flats = rents()
    num = COURSE["rents"]["numeric"] + ["lift"]
    Xr, yr = flats[num], flats[COURSE["rents"]["target"]]
    mae = "neg_mean_absolute_error"
    out["tree_mae"] = -cross_val_score(DecisionTreeRegressor(max_depth=6, random_state=42), Xr, yr,
                                       cv=cv(), scoring=mae).mean()  # fmt: skip
    out["knn_mae"] = -cross_val_score(make_pipeline(StandardScaler(), KNeighborsRegressor(5)),
                                      flats[COURSE["rents"]["numeric"]], yr, cv=cv(), scoring=mae).mean()  # fmt: skip
    out["mean_mae"] = -cross_val_score(DummyRegressor(), Xr, yr, cv=cv(), scoring=mae).mean()
    small = DecisionTreeRegressor(max_depth=2, random_state=42).fit(Xr, yr)
    leaves = [i for i in range(small.tree_.node_count) if small.tree_.children_left[i] == -1]
    for n, leaf in enumerate(leaves, start=1):
        out[f"leaf_{n}"] = (small.tree_.value[leaf][0][0], int(small.tree_.n_node_samples[leaf]))
    return out
