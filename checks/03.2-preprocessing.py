# SPDX-FileCopyrightText: 2026 Lisardo Prieto González
# SPDX-License-Identifier: MIT
"""Numbers of deck 03.2 (preprocessing and pipelines). See run.py."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
    TargetEncoder,
)

from _common import COURSE, churn, churn_xy, cv, prep, rents


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.shares_ = X.iloc[:, 0].value_counts(normalize=True)
        return self

    def transform(self, X):
        return X.iloc[:, 0].map(self.shares_).fillna(0).to_frame()


def compute() -> dict:
    out = {}
    gym = churn()
    y = gym[COURSE["churn"]["target"]]
    five, numeric = COURSE["churn"]["five"], COURSE["churn"]["numeric"]
    # Scalers on days_since_last_visit.
    days = gym[["days_since_last_visit"]]
    for name, scaler in [("standard", StandardScaler()), ("robust", RobustScaler())]:
        v = pd.Series(scaler.fit_transform(days)[:, 0])
        out[f"{name}_range"] = (v.min(), v.max())
        out[f"{name}_negatives"] = (v < 0).mean()
    squeezed = pd.Series(MinMaxScaler().fit_transform(days)[:, 0])
    out["minmax_middle"] = tuple(squeezed.quantile([0.25, 0.75]))
    knn = lambda s: make_pipeline(s, KNeighborsClassifier(15))  # noqa: E731
    out["knn_minmax"] = cross_val_score(knn(MinMaxScaler()), gym[five], y, cv=cv()).mean()
    out["knn_standard"] = cross_val_score(knn(StandardScaler()), gym[five], y, cv=cv()).mean()
    out["knn_robust"] = cross_val_score(knn(RobustScaler()), gym[five], y, cv=cv()).mean()
    # Missing age.
    complete = gym.dropna(subset=["age"])
    out["delete_rows"] = cross_val_score(
        knn(StandardScaler()), complete[numeric], complete["churn"], cv=cv()
    ).mean()
    out["delete_rows_n"] = len(complete)
    out["mean_age"] = gym["age"].mean()
    out["median_age"] = gym["age"].median()
    for name, imputer in [
        ("mean", SimpleImputer(strategy="mean")),
        ("median", SimpleImputer(strategy="median")),
        ("indicator", SimpleImputer(strategy="median", add_indicator=True)),
        ("iterative", IterativeImputer(random_state=42)),
    ]:
        out[f"impute_{name}"] = cross_val_score(
            make_pipeline(imputer, StandardScaler(), KNeighborsClassifier(15)),
            gym[numeric],
            y,
            cv=cv(),
        ).mean()
    # Gradient Falls: 20% of the sizes hidden (default_rng(42).random < 0.2).
    flats = rents()
    num = COURSE["rents"]["numeric"] + ["lift"]
    yr = flats[COURSE["rents"]["target"]]
    rng = np.random.default_rng(42)
    hidden = rng.random(len(flats)) < 0.2
    gaps = flats[num].copy()
    gaps.loc[hidden, "size_m2"] = np.nan
    true = flats["size_m2"].to_numpy()
    by_median = SimpleImputer(strategy="median").fit_transform(gaps)[:, 0]
    by_model = IterativeImputer(random_state=42).fit_transform(gaps)[:, 0]
    out["size_error_median"] = np.abs(by_median[hidden] - true[hidden]).mean()
    out["size_error_model"] = np.abs(by_model[hidden] - true[hidden]).mean()
    for flat in ["F0050", "F0036", "F0060", "F0099"]:
        i = int(np.flatnonzero(flats["flat_id"] == flat)[0])
        out[f"flat_{flat}"] = (int(flats["rooms"][i]), true[i], by_median[i], by_model[i])
    mae = "neg_mean_absolute_error"

    def reg(imputer):
        """Imputer (if any) + scaling + KNN regression, k = 10."""
        return make_pipeline(
            *([imputer] if imputer else []), StandardScaler(), KNeighborsRegressor(10)
        )

    out["rent_median"] = -cross_val_score(
        reg(SimpleImputer(strategy="median")), gaps, yr, cv=cv(), scoring=mae
    ).mean()
    out["rent_model"] = -cross_val_score(
        reg(IterativeImputer(random_state=42)), gaps, yr, cv=cv(), scoring=mae
    ).mean()
    out["rent_true"] = -cross_val_score(reg(None), flats[num], yr, cv=cv(), scoring=mae).mean()
    # Rooms hidden too (the next 20% of the same generator).
    hidden_rooms = rng.random(len(flats)) < 0.2
    two = gaps.copy()
    two.loc[hidden_rooms, "rooms"] = np.nan
    by_rounds = IterativeImputer(random_state=42).fit_transform(two)[:, 0]
    by_median2 = SimpleImputer(strategy="median").fit_transform(two)[:, 0]
    for name, group in [("only", hidden & ~hidden_rooms), ("both", hidden & hidden_rooms)]:
        out[f"rounds_{name}"] = (
            np.abs(by_median2[group] - true[group]).mean(),
            np.abs(by_rounds[group] - true[group]).mean(),
        )
    # Target encoding by hand, m = 10.
    overall = yr.mean()
    old_town = flats[flats["district"] == "Old Town"]["rent_eur"]
    out["overall_rent"] = overall
    out["old_town_mean"] = old_town.mean()
    out["old_town_encoded"] = (len(old_town) * old_town.mean() + 10 * overall) / (
        len(old_town) + 10
    )
    out["small_district"] = (2 * 2000 + 10 * overall) / 12
    shares = flats["district"].value_counts(normalize=True)
    out["share_sigmoid"] = shares["Sigmoid Hills"]
    out["share_bias"] = shares["Bias Bay"]
    # Encodings, the distance hidden: encode, then scale everything, KNN k = 10.
    no_distance = ["size_m2", "rooms", "floor", "year_built", "lift"]
    appearance = {d: i for i, d in enumerate(pd.unique(flats["district"]))}
    flats["district_code"] = flats["district"].map(appearance)
    encoders = {
        "left_out": None,
        "alphabetical": OrdinalEncoder(),
        "appearance": "code",
        "onehot": OneHotEncoder(),
        "target": TargetEncoder(
            target_type="continuous", cv=KFold(5, shuffle=True, random_state=42)
        ),
        "frequency": FrequencyEncoder(),
    }
    for name, encoder in encoders.items():
        steps = [("num", "passthrough", no_distance)]
        if encoder == "code":
            steps.append(("district", "passthrough", ["district_code"]))
        elif encoder is not None:
            steps.append(("district", encoder, ["district"]))
        model = make_pipeline(ColumnTransformer(steps), StandardScaler(), KNeighborsRegressor(10))
        out[f"encoding_{name}"] = -cross_val_score(model, flats, yr, cv=cv(), scoring=mae).mean()
    with_distance = no_distance + ["distance_centre_km"]
    for name, steps in [
        ("distance_alone", [("num", "passthrough", with_distance)]),
        (
            "distance_onehot",
            [("num", "passthrough", with_distance), ("district", OneHotEncoder(), ["district"])],
        ),
    ]:
        model = make_pipeline(ColumnTransformer(steps), StandardScaler(), KNeighborsRegressor(10))
        out[name] = -cross_val_score(model, flats, yr, cv=cv(), scoring=mae).mean()
    # Leakage: scaling before splitting.
    out["leak_scaling"] = cross_val_score(
        KNeighborsClassifier(15), StandardScaler().fit_transform(gym[five]), y, cv=cv()
    ).mean()
    out["inside_scaling"] = out["knn_standard"]
    # Pipelines.
    out["first_pipeline"] = cross_val_score(
        make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), KNeighborsClassifier(15)),
        gym[numeric],
        y,
        cv=cv(),
    ).mean()
    members, _ = churn_xy()
    model = Pipeline([("prep", prep()), ("knn", KNeighborsClassifier(15))])
    scores = cross_val_score(model, members, y, cv=cv())
    out["column_folds"] = tuple(scores)
    out["column_mean"] = scores.mean()
    grid = {
        "prep__num__scale": [StandardScaler(), RobustScaler()],
        "knn__n_neighbors": [5, 15, 31, 61],
    }
    search = GridSearchCV(model, grid, cv=KFold(3, shuffle=True, random_state=42))
    out["tuned"] = cross_val_score(search, members, y, cv=cv()).mean()
    search.fit(members, y)
    out["tuned_params"] = (
        search.best_params_["knn__n_neighbors"],
        type(search.best_params_["prep__num__scale"]).__name__,
    )
    new = pd.DataFrame(
        [
            {
                "customer_id": "C1001",
                "age": None,
                "tenure_months": 3,
                "contract": "monthly",
                "monthly_fee": 52.0,
                "payment": "card",
                "visits_per_week": 0.5,
                "days_since_last_visit": 25,
                "complaints_3m": 2,
                "signup_weekday": "Mon",
            }
        ]
    )
    out["new_member_proba"] = tuple(search.best_estimator_.predict_proba(new)[0])
    return out
