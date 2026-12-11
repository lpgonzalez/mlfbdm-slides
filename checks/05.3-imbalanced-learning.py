# SPDX-FileCopyrightText: 2026 Lisardo Prieto González
# SPDX-License-Identifier: MIT
"""Numbers of deck 05.3 (imbalanced classes). See run.py. Takes about three minutes."""

import numpy as np
from imblearn.over_sampling import SMOTE, SMOTENC, RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    TunedThresholdClassifierCV,
    cross_val_predict,
    cross_val_score,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from _common import churn_xy, cv, prep, rare

STRATEGIES = [
    "Nothing",
    "Class weights",
    "Undersampling",
    "Oversampling",
    "SMOTE",
    "Threshold (tuned)",
]


def build(model, strategy):
    """One model with one strategy, as in the notebook (None if it does not apply)."""
    if strategy == "Class weights":
        if not hasattr(model, "class_weight"):
            return None
        return ImbPipeline([("prep", prep()), ("m", model.set_params(class_weight="balanced"))])
    if strategy == "Threshold (tuned)":
        return TunedThresholdClassifierCV(
            ImbPipeline([("prep", prep()), ("m", model)]), scoring="balanced_accuracy", cv=5
        )
    sampler = {
        "Undersampling": RandomUnderSampler(random_state=42),
        "Oversampling": RandomOverSampler(random_state=42),
        "SMOTE": SMOTE(random_state=42),
    }.get(strategy)
    return ImbPipeline(
        [("prep", prep())] + ([("resample", sampler)] if sampler else []) + [("m", model)]
    )


def compute() -> dict:
    out = {}
    small = rare()
    X_rare, y_rare = small.drop(columns="churn"), small["churn"]
    y_rare01 = (y_rare == "yes").astype(int)
    out["rare_share"] = (y_rare == "yes").mean()
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_rare, y_rare, test_size=0.3, stratify=y_rare, random_state=42
    )
    knn = Pipeline([("prep", prep()), ("knn", KNeighborsClassifier(15))]).fit(X_tr, y_tr)
    out["rare_knn"] = knn.score(X_te, y_te)
    out["rare_trivial"] = (y_te == "no").mean()
    for i, (_, test) in enumerate(KFold(5, shuffle=True, random_state=42).split(X_rare), start=1):
        out[f"kfold_count_{i}"] = int((y_rare.iloc[test] == "yes").sum())
    # Real gym, KNN on a 70/30 split.
    members, y = churn_xy()
    G_tr, G_te, g_tr, g_te = train_test_split(
        members, y, test_size=0.3, stratify=y, random_state=42
    )
    knn_gym = Pipeline([("prep", prep()), ("knn", KNeighborsClassifier(15))]).fit(G_tr, g_tr)
    pred = knn_gym.predict(G_te)
    (tp, fn), (fp, tn) = confusion_matrix(g_te, pred, labels=["yes", "no"])
    out["recall"] = (tp, tp + fn, tp / (tp + fn))
    out["specificity"] = (tn, tn + fp, tn / (tn + fp))
    out["precision"] = (tp, tp + fp, tp / (tp + fp))
    out["bac_f1"] = (balanced_accuracy_score(g_te, pred), f1_score(g_te, pred, pos_label="yes"))
    report = classification_report(g_te, pred).splitlines()
    out["report_no"], out["report_yes"] = report[2], report[3]
    proba = knn_gym.predict_proba(G_te)[:, 1]
    for member in ["C0176", "C0419", "C0607"]:
        i = int(np.flatnonzero(G_te["customer_id"].to_numpy() == member)[0])
        out[f"member_{member}"] = (round(proba[i] * 15), proba[i])
    # Logistic regression on every member, cross_val_predict.
    y01 = (y == "yes").astype(int)
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    lr = Pipeline([("prep", prep()), ("lr", LogisticRegression(max_iter=1000))])
    p_lr = cross_val_predict(lr, members, y01, cv=skf, method="predict_proba")[:, 1]
    for t in [0.5, 0.2]:
        tpr, tnr = (p_lr[y01 == 1] >= t).mean(), (p_lr[y01 == 0] < t).mean()
        out[f"threshold_{t}"] = (t, tpr, tnr, (tpr + tnr) / 2)
    out["auc"] = roc_auc_score(y01, p_lr)
    # The rare version, logistic regression with class weights.
    weighted = Pipeline(
        [("prep", prep()), ("lr", LogisticRegression(max_iter=1000, class_weight="balanced"))]
    )
    res = cross_validate(
        weighted, X_rare, y_rare01, cv=cv("repeated_cv"), scoring=["roc_auc", "recall", "precision"]
    )
    out["rare_auc"], out["rare_recall"], out["rare_precision"] = (
        res[f"test_{m}"].mean() for m in ["roc_auc", "recall", "precision"]
    )
    # Tuned threshold on the real gym.
    lr.fit(G_tr, g_tr)
    tuned = TunedThresholdClassifierCV(lr, scoring="balanced_accuracy", cv=5).fit(G_tr, g_tr)
    out["tuned"] = (tuned.best_threshold_, balanced_accuracy_score(g_te, tuned.predict(G_te)))
    out["untuned"] = balanced_accuracy_score(g_te, lr.predict(G_te))
    # Class weights.
    out["weights_gym"] = tuple(
        compute_class_weight("balanced", classes=np.array(["no", "yes"]), y=y)
    )
    out["weights_rare"] = tuple(
        compute_class_weight("balanced", classes=np.array(["no", "yes"]), y=y_rare)
    )
    # SMOTE and categorical attributes.
    encoded = prep().fit_transform(X_rare)
    onehot = np.array([n.startswith("cat__") for n in prep().fit(X_rare).get_feature_names_out()])
    smote_X, _ = SMOTE(random_state=42).fit_resample(encoded, y_rare)
    created = smote_X[len(encoded) :][:, onehot]
    out["impossible"] = (~np.isin(created, [0, 1]).all(axis=1)).mean()
    repeated = cv("repeated_cv")
    smote_knn = ImbPipeline(
        [("prep", prep()), ("smote", SMOTE(random_state=42)), ("knn", KNeighborsClassifier(15))]
    )
    raw = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), prep().transformers[0][2]),
            ("cat", "passthrough", prep().transformers[1][2]),
        ]
    )
    smotenc_knn = ImbPipeline(
        [
            ("raw", raw),
            ("smote", SMOTENC(categorical_features=[6, 7, 8], random_state=42)),
            (
                "prep",
                ColumnTransformer(
                    [
                        ("num", StandardScaler(), list(range(6))),
                        ("cat", OneHotEncoder(handle_unknown="ignore"), [6, 7, 8]),
                    ]
                ),
            ),
            ("knn", KNeighborsClassifier(15)),
        ]
    )
    out["smote_vs_smotenc"] = tuple(
        cross_val_score(m, X_rare, y_rare, cv=repeated, scoring="balanced_accuracy").mean()
        for m in (smote_knn, smotenc_knn)
    )
    # The table: three models, six strategies, on the rare version.
    models = {
        "lr": LogisticRegression(max_iter=1000),
        "knn": KNeighborsClassifier(15),
        "rf": RandomForestClassifier(200, random_state=42),
    }
    for strategy in STRATEGIES:
        row = []
        for model in models.values():
            pipeline = build(clone(model), strategy)
            row.append(
                None
                if pipeline is None
                else cross_val_score(
                    pipeline, X_rare, y_rare01, cv=repeated, scoring="balanced_accuracy"
                ).mean()
            )
        out[f"table_{strategy}"] = tuple(row)
    aucs = [
        cross_val_score(
            build(LogisticRegression(max_iter=1000), s),
            X_rare,
            y_rare01,
            cv=repeated,
            scoring="roc_auc",
        ).mean()
        for s in STRATEGIES[:5]
    ]
    out["auc_range"] = (min(aucs), max(aucs))
    out["real_gym_lr"] = cross_val_score(
        build(LogisticRegression(max_iter=1000), "Nothing"),
        members,
        y01,
        cv=repeated,
        scoring="balanced_accuracy",
    ).mean()
    return out
