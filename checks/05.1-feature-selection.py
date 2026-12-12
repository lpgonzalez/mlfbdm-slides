# SPDX-FileCopyrightText: 2026 Lisardo Prieto González
# SPDX-License-Identifier: MIT
"""Numbers of deck 05.1 (feature selection). See run.py."""

import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from _common import COURSE, churn_xy, cv, noise, prep

NUMERIC, CATEGORICAL = COURSE["churn"]["numeric"], COURSE["churn"]["categorical"]


def knn_pipeline(numeric=NUMERIC, categorical=CATEGORICAL, select=None) -> Pipeline:
    steps = [("prep", prep(numeric, categorical))] + ([("select", select)] if select else [])
    return Pipeline(steps + [("knn", KNeighborsClassifier(15))])


def compute() -> dict:
    out = {}
    members, y = churn_xy()
    encoder = prep().fit(members)
    encoded = pd.DataFrame(
        encoder.transform(members),
        columns=[c.split("__")[1] for c in encoder.get_feature_names_out()],
    )
    f_scores = dict(zip(encoded.columns, f_classif(encoded, y)[0], strict=True))
    mi = dict(zip(encoded.columns, mutual_info_classif(encoded, y, random_state=42), strict=True))
    for column in [
        "days_since_last_visit",
        "complaints_3m",
        "visits_per_week",
        "contract_monthly",
        "monthly_fee",
        "tenure_months",
        "signup_weekday_Mon",
        "age",
    ]:
        out[f"score_{column}"] = (f_scores[column], mi[column])
    out["mi_thursday"] = mi["signup_weekday_Thu"]
    out["all_columns"] = cross_val_score(knn_pipeline(), members, y, cv=cv()).mean()
    search = GridSearchCV(
        knn_pipeline(select=SelectKBest(f_classif)),
        {"select__k": [3, 5, 8, 10, 13, 17]},
        cv=cv("inner_cv"),
    )
    out["nested_k"] = cross_val_score(search, members, y, cv=cv()).mean()
    search.fit(members, y)
    out["nested_print"] = (out["nested_k"], search.best_params_["select__k"])
    extra = noise(len(members))
    noisy, noisy_numeric = pd.concat([members, extra], axis=1), NUMERIC + list(extra.columns)
    out["with_noise"] = cross_val_score(knn_pipeline(noisy_numeric), noisy, y, cv=cv()).mean()
    out["noise_best10"] = cross_val_score(
        knn_pipeline(noisy_numeric, select=SelectKBest(f_classif, k=10)), noisy, y, cv=cv()
    ).mean()
    fee = members.groupby("contract")["monthly_fee"].mean()
    out["fee_by_contract"] = (fee["monthly"], fee["annual"])
    # Forward selection by hand, over the 9 original attributes, with a
    # logistic regression: KNN on these attributes has many members at the
    # same distance, and which ones enter the 15 neighbours depends on the
    # system, so the steps would change from one computer to another.
    chosen, candidates = [], NUMERIC + CATEGORICAL
    while len(chosen) < len(candidates):
        scores = {}
        for attribute in (a for a in candidates if a not in chosen):
            group = chosen + [attribute]
            model = Pipeline(
                [
                    ("prep", prep([c for c in group if c in NUMERIC],
                                  [c for c in group if c in CATEGORICAL])),
                    ("logreg", LogisticRegression(max_iter=1000)),
                ]
            )  # fmt: skip
            scores[attribute] = cross_val_score(model, members, y, cv=cv()).mean()
        best = max(scores, key=scores.get)
        chosen.append(best)
        if len(chosen) in (1, 2, 3, 6, 7, 9):  # the steps the slide shows
            out[f"forward_{len(chosen)}"] = (best, scores[best])
    return out
