# SPDX-FileCopyrightText: 2026 Lisardo Prieto González
# SPDX-License-Identifier: MIT
"""Numbers of deck 02.1 (KNN). See run.py."""

import pandas as pd
from _common import COURSE, churn_xy, cv
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def compute() -> dict:
    X, y = churn_xy(COURSE["churn"]["five"])
    out = {
        "trivial": cross_val_score(DummyClassifier(), X, y, cv=cv()).mean(),
        "knn_raw": cross_val_score(KNeighborsClassifier(15), X, y, cv=cv()).mean(),
        "knn_scaled": cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(15)),
                                      X, y, cv=cv()).mean(),  # fmt: skip
    }
    # The code slide: four attributes, trained on everybody, one new member.
    cols = ["tenure_months", "visits_per_week", "days_since_last_visit", "complaints_3m"]
    X4, y4 = churn_xy(cols)
    knn = make_pipeline(StandardScaler(), KNeighborsClassifier(15)).fit(X4, y4)
    out["new_member_proba"] = tuple(knn.predict_proba(pd.DataFrame([[3, 0.5, 40, 2]], columns=cols))[0])
    return out
