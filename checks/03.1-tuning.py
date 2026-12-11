# SPDX-FileCopyrightText: 2026 Lisardo Prieto González
# SPDX-License-Identifier: MIT
"""Numbers of deck 03.1 (overfitting and tuning). See run.py."""

import optuna
import pandas as pd
from scipy.stats import randint
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from _common import COURSE, churn_xy, cv, rents

KS = [1, 5, 15, 31, 61]


def knn(k=15):
    return make_pipeline(StandardScaler(), KNeighborsClassifier(k))


def compute() -> dict:
    X, y = churn_xy(COURSE["churn"]["five"])
    out = {}
    # Three partitions: 60/20/20, stratified, seed 42.
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    X_tr, X_va, y_tr, y_va = train_test_split(
        X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=42
    )
    valid = {k: knn(k).fit(X_tr, y_tr).score(X_va, y_va) for k in KS}
    for k, v in valid.items():
        out[f"valid_k{k}"] = v
    out["valid_test"] = knn(max(valid, key=valid.get)).fit(X_rest, y_rest).score(X_test, y_test)
    # Inner 3-fold CV on the 800 of training + validation.
    inner = cv("inner_cv")
    table = pd.DataFrame(
        {
            k: [
                knn(k).fit(X_rest.iloc[a], y_rest.iloc[a]).score(X_rest.iloc[b], y_rest.iloc[b])
                for a, b in inner.split(X_rest)
            ]
            for k in KS
        }
    )
    for k in KS:
        for fold in range(3):
            out[f"inner_k{k}_fold{fold + 1}"] = table[k][fold]
        out[f"inner_k{k}_mean"] = table[k].mean()
    best = int(table.mean().idxmax())
    out["inner_test"] = knn(best).fit(X_rest, y_rest).score(X_test, y_test)
    # GridSearchCV on a stratified third.
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=1 / 3, random_state=42, stratify=y)
    search = GridSearchCV(knn(), {"kneighborsclassifier__n_neighbors": KS}, cv=inner).fit(Xa, ya)
    out["grid_inner"] = (
        search.best_params_["kneighborsclassifier__n_neighbors"],
        search.best_score_,
    )
    out["grid_test"] = search.score(Xb, yb)
    # Nested CV, 50 values of k.
    many = range(1, 100, 2)
    nested_search = GridSearchCV(knn(), {"kneighborsclassifier__n_neighbors": many}, cv=inner)
    nested = cross_val_score(nested_search, X, y, cv=cv())
    out["nested_folds"] = tuple(nested)
    out["nested"] = nested.mean()
    out["final_k"] = nested_search.fit(X, y).best_params_["kneighborsclassifier__n_neighbors"]
    out["shortcut"] = max(cross_val_score(knn(k), X, y, cv=cv()).mean() for k in many)
    # Gradient Falls: grid, random and Bayesian search of a regression tree.
    flats = rents()
    Xr, yr = flats[COURSE["rents"]["numeric"] + ["lift"]], flats[COURSE["rents"]["target"]]
    mae = "neg_mean_absolute_error"
    grid = GridSearchCV(
        DecisionTreeRegressor(random_state=42),
        {"max_depth": [2, 4, 6, 8], "min_samples_leaf": [1, 5, 10, 20]},
        scoring=mae,
        cv=cv(),
    ).fit(Xr, yr)
    res = pd.DataFrame(grid.cv_results_)
    for _, row in res.iterrows():
        out[f"grid_leaf{row['param_min_samples_leaf']}_depth{row['param_max_depth']}"] = -row[
            "mean_test_score"
        ]
    space = {
        "max_depth": randint(2, 16),
        "min_samples_leaf": randint(1, 31),
        "criterion": ["squared_error", "absolute_error"],
    }
    rand = RandomizedSearchCV(
        DecisionTreeRegressor(random_state=42),
        space,
        n_iter=20,
        scoring=mae,
        random_state=42,
        cv=cv(),
    ).fit(Xr, yr)
    out["random"] = -rand.best_score_

    def objective(trial):
        tree = DecisionTreeRegressor(
            max_depth=trial.suggest_int("max_depth", 2, 15),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 30),
            criterion=trial.suggest_categorical("criterion", ["squared_error", "absolute_error"]),
            random_state=42,
        )
        return -cross_val_score(tree, Xr, yr, cv=cv(), scoring=mae).mean()

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=20)
    out["optuna"] = study.best_value
    return out
