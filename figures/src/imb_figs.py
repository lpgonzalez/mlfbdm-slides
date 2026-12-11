# SPDX-FileCopyrightText: 2026 Lisardo Prieto González
# SPDX-License-Identifier: MIT
"""Figures for 05.3, imbalanced classes on the Overfit Gym data."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from _common import MUTED, C, ds_title, plt, save

warnings.filterwarnings("ignore")
DATA = Path(__file__).resolve().parents[2] / "datasets"
INK = "#1B1E33"

gym = pd.read_csv(DATA / "churn" / "churn.csv")
y = (gym["churn"] == "yes").astype(int)
num = [
    "age",
    "tenure_months",
    "monthly_fee",
    "visits_per_week",
    "days_since_last_visit",
    "complaints_3m",
]
cat = ["contract", "payment", "signup_weekday"]
numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
prep = ColumnTransformer(
    [("num", numeric, num), ("cat", OneHotEncoder(handle_unknown="ignore"), cat)]
)
cv = StratifiedKFold(5, shuffle=True, random_state=42)


def oof(model):
    """Probability of cancelling for every member, each one predicted by a
    model that did not see it (cross_val_predict)."""
    pipe = Pipeline([("prep", prep), ("m", model)])
    return cross_val_predict(pipe, gym, y, cv=cv, method="predict_proba")[:, 1]


p_lr = oof(LogisticRegression(max_iter=1000))
p_knn = oof(KNeighborsClassifier(15))

# 1. Probabilities of each class and two thresholds.
bins = np.linspace(0, 1, 26)
fig, ax = plt.subplots(figsize=(6.0, 3.1))
ax.hist(p_lr[y == 0], bins, color=MUTED, alpha=0.45, label="Stays (771)")
ax.hist(p_lr[y == 1], bins, color=C[1], alpha=0.75, label="Cancels (229)")
for t, ls, txt in [(0.5, "-", "0.5 (default)"), (0.2, "--", "0.2")]:
    ax.axvline(t, color=INK, lw=1.4, ls=ls)
    ax.text(t + 0.01, ax.get_ylim()[1] * 0.9, txt, fontsize=9)
ax.set_xlabel("Probability of cancelling given by the model")
ax.set_ylabel("Members")
ax.legend(loc="center right")
ds_title(ax, "Overfit Gym", "logistic regression, cross-validated")
save(fig, "imb_threshold")
for t in (0.5, 0.2):
    tpr, tnr = (p_lr[y == 1] >= t).mean(), (p_lr[y == 0] < t).mean()
    print(f"  t={t}: TPR={tpr:.2f} TNR={tnr:.2f} BAC={(tpr + tnr) / 2:.3f}")

# 2. ROC curves, with the two thresholds marked on the logistic regression.
fig, ax = plt.subplots(figsize=(4.4, 3.6))
for p, name, col in [(p_lr, "Logistic regression", C[0]), (p_knn, "KNN, k = 15", C[2])]:
    fpr, tpr, _ = roc_curve(y, p)
    ax.plot(fpr, tpr, color=col, lw=1.8, label=f"{name} (AUC {roc_auc_score(y, p):.2f})")
ax.plot([0, 1], [0, 1], color=MUTED, ls=":", lw=1.2, label="Trivial model (AUC 0.50)")
for t, mk in [(0.5, "o"), (0.2, "s")]:
    tpr, fpr = (p_lr[y == 1] >= t).mean(), (p_lr[y == 0] >= t).mean()
    ax.scatter(fpr, tpr, color=INK, marker=mk, zorder=3, s=30)
    ax.annotate(
        f"threshold {t}", (fpr, tpr), xytext=(8, -12), textcoords="offset points", fontsize=9
    )
ax.set_xlabel("False positive rate (1 - TNR)")
ax.set_ylabel("True positive rate (TPR)")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.02)
ax.set_aspect("equal")
ax.legend(loc="lower right", fontsize=8)
ds_title(ax, "Overfit Gym", "")
save(fig, "imb_roc")

# 3. What each resampling does to the class counts of the rare version
# (all 771 who stay, 40 who cancel).
stays, cancels = 771, 40
rows = [
    ("Original", stays, cancels, 0),
    ("Undersampling", cancels, cancels, 0),
    ("Oversampling", stays, stays, 0),
    ("SMOTE", stays, cancels, stays - cancels),
]
fig, ax = plt.subplots(figsize=(6.0, 2.6))
for i, (name, s, lo, synth) in enumerate(rows):
    yy = len(rows) - 1 - i
    ax.barh(yy + 0.18, s, height=0.34, color=MUTED, alpha=0.45)
    ax.barh(yy - 0.18, lo, height=0.34, color=C[1], alpha=0.75)
    if synth:
        ax.barh(
            yy - 0.18,
            synth,
            left=lo,
            height=0.34,
            color=C[1],
            alpha=0.3,
            hatch="///",
            edgecolor=C[1],
        )
    ax.text(s + 10, yy + 0.18, str(s), va="center", fontsize=9)
    copies = " (copies)" if name == "Oversampling" else ""
    label = (
        f"{lo} + {synth} synthetic"
        if synth
        else f"{lo if name != 'Oversampling' else stays}{copies}"
    )
    ax.text(
        (lo + synth if synth else (stays if name == "Oversampling" else lo)) + 10,
        yy - 0.18,
        label,
        va="center",
        fontsize=9,
    )
ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)])
ax.set_xlim(0, 1200)
ax.set_xlabel("Members in the training data")
ax.legend(
    handles=[
        Patch(color=MUTED, alpha=0.45, label="Stays"),
        Patch(color=C[1], alpha=0.75, label="Cancels"),
    ],
    loc="upper right",
    fontsize=8,
)
ds_title(ax, "Overfit Gym", "rare version")
save(fig, "imb_resampling")
