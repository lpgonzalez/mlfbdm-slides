# SPDX-FileCopyrightText: 2026 Lisardo Prieto González
# SPDX-License-Identifier: MIT
"""Numbers of deck 02.2 (model evaluation). See run.py."""

import numpy as np
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.proportion import proportion_confint

from _common import COURSE, churn_xy, cv, rents


def knn(k=15):
    return make_pipeline(StandardScaler(), KNeighborsClassifier(k))


def compute() -> dict:
    X, y = churn_xy(COURSE["churn"]["five"])
    out = {}
    # Holdout: a stratified third for testing.
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=1 / 3, stratify=y, random_state=42)
    accuracy = knn().fit(Xa, ya).score(Xb, yb)
    out["holdout"] = accuracy
    low, high = proportion_confint(round(accuracy * len(yb)), len(yb), method="wilson")
    out["holdout_ci"] = (low, high)
    # 30 random (unstratified) splits.
    runs = [
        knn().fit(a, c).score(b, d)
        for a, b, c, d in (
            train_test_split(X, y, test_size=1 / 3, random_state=s) for s in range(30)
        )
    ]
    out["thirty_splits"] = (min(runs), max(runs))
    # 5-fold cross-validation.
    scores = cross_val_score(knn(), X, y, cv=cv())
    for i, s in enumerate(scores, start=1):
        out[f"fold_{i}"] = s
    out["cv_mean"] = scores.mean()
    out["cv_print"] = (scores.mean(), scores.std())
    seeds = [
        cross_val_score(knn(), X, y, cv=KFold(5, shuffle=True, random_state=s)).mean()
        for s in range(5)
    ]
    out["seeds_range"] = (min(seeds), max(seeds))
    # Share of cancellations in each test fold.
    for name, splitter in [
        ("kfold", cv()),
        ("stratified", StratifiedKFold(5, shuffle=True, random_state=42)),
    ]:
        for i, (_, test) in enumerate(splitter.split(X, y), start=1):
            out[f"{name}_share_{i}"] = round(100 * (y.iloc[test] == "yes").mean(), 1)
    out["trivial"] = cross_val_score(DummyClassifier(), X, y, cv=cv()).mean()
    # Regression, Gradient Falls.
    flats = rents()
    Xr, yr = flats[COURSE["rents"]["numeric"]], flats[COURSE["rents"]["target"]]
    for name, model in [
        ("knn", make_pipeline(StandardScaler(), KNeighborsRegressor(5))),
        ("mean", DummyRegressor()),
    ]:
        res = cross_validate(
            model,
            Xr,
            yr,
            cv=cv(),
            scoring=["neg_mean_absolute_error", "neg_root_mean_squared_error", "r2"],
        )
        out[f"{name}_mae"] = -res["test_neg_mean_absolute_error"].mean()
        out[f"{name}_rmse"] = -res["test_neg_root_mean_squared_error"].mean()
        out[f"{name}_r2"] = res["test_r2"].mean()
    out["mean_rent"] = yr.mean()
    pred = cross_val_predict(
        make_pipeline(StandardScaler(), KNeighborsRegressor(5)), Xr, yr, cv=cv()
    )
    out["median_abs_error"] = float(np.median(np.abs(pred - yr)))
    return out
