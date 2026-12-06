# SPDX-FileCopyrightText: 2026 Lisardo Prieto González
# SPDX-License-Identifier: MIT
"""Figures for 04.2, bagging and random forests."""

import csv
import warnings
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from _common import DS, MUTED, C, ds_title, plt, save

warnings.filterwarnings("ignore")
ACCENT = "#B3470A"  # accent in the theme
DATA = Path(__file__).resolve().parents[2] / "datasets"
rng = np.random.default_rng(42)

# 1. Why averaging helps: deep trees trained on bootstrap samples of the
# same made-up data disagree wildly; the average of 100 of them is closer to
# the true curve (dashed). Error: mean distance to that curve.
x = np.sort(rng.uniform(0, 6, 60))
y = np.sin(x) + rng.normal(0, 0.35, x.size)
xs = np.linspace(0, 6, 400).reshape(-1, 1)
preds = []
for _ in range(100):
    idx = rng.integers(0, x.size, x.size)
    t = DecisionTreeRegressor().fit(x[idx].reshape(-1, 1), y[idx])
    preds.append(t.predict(xs))
preds = np.array(preds)
fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.8), sharey=True)
for ax in axes:
    ax.scatter(x, y, s=10, color=MUTED, zorder=3)
    ax.plot(xs, np.sin(xs), color=MUTED, lw=1, ls="--")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("$x$")
for p, col in zip(preds[:3], (C[0], C[1], C[2]), strict=True):
    axes[0].plot(xs, p, color=col, lw=1.2, alpha=0.9)
truth = np.sin(xs[:, 0])
err_one = np.abs(preds[:10] - truth).mean()
err_avg = np.abs(preds.mean(axis=0) - truth).mean()
axes[0].set_title(f"Three deep trees: error {err_one:.2f}", fontsize=10)
axes[1].plot(xs, preds[0], color=C[1], lw=0.8, alpha=0.6)
axes[1].plot(xs, preds.mean(axis=0), color=C[0], lw=2.2)
axes[1].set_title(f"One tree (orange), average of 100 (blue): error {err_avg:.2f}", fontsize=10)
axes[0].set_ylabel("$y$")
fig.tight_layout(w_pad=1.5)
save(fig, "ens_average")

# Overfit Gym, with the preprocessing of 03.2.
with open(DATA / "churn" / "churn.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
num = ["age", "tenure_months", "monthly_fee", "visits_per_week", "days_since_last_visit",
       "complaints_3m"]  # fmt: skip
cat = ["contract", "payment", "signup_weekday"]
import pandas as pd  # noqa: E402  (only for the column transformer)

gym = pd.DataFrame(rows)
for c in num:
    gym[c] = pd.to_numeric(gym[c].replace("", np.nan))
yg = gym["churn"]
numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
prep = ColumnTransformer(
    [("num", numeric, num), ("cat", OneHotEncoder(handle_unknown="ignore"), cat)]
)

# 2. Out-of-bag accuracy against the number of trees: it levels off, and
# adding trees never makes it worse.
Xp = prep.fit_transform(gym)
sizes = [5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 500]
rf = RandomForestClassifier(min_samples_leaf=5, oob_score=True, warm_start=True, random_state=42)
oob = []
for n in sizes:
    rf.set_params(n_estimators=n)
    rf.fit(Xp, yg)
    oob.append(rf.oob_score_)
fig, ax = plt.subplots(figsize=(5.0, 2.7))
ax.plot(sizes, oob, color=C[0], marker="o", ms=4, lw=2)
ax.set_xscale("log")
ax.set_xticks(sizes[::2], [str(s) for s in sizes[::2]])
ax.set_xlabel("Number of trees")
ax.set_ylabel("Out-of-bag accuracy")
ds_title(ax, "Overfit Gym", "random forest")
fig.tight_layout()
save(fig, "ens_oob_trees")
print("  oob:", dict(zip(sizes, np.round(oob, 3), strict=True)))

# 3. Two ways of measuring importance. Impurity (left) adds up how much
# each attribute cleans the nodes; permutation (right) shuffles each
# attribute in the test data and measures how much accuracy drops. Age has
# nothing to do with churn in this dataset.
Xtr, Xte, ytr, yte = train_test_split(gym, yg, test_size=0.3, random_state=42, stratify=yg)
forest = RandomForestClassifier(n_estimators=500, min_samples_leaf=5, random_state=42)
model = Pipeline([("prep", prep), ("rf", forest)])
model.fit(Xtr, ytr)
names = model["prep"].get_feature_names_out()
mdi = pd.Series(model["rf"].feature_importances_, index=names)
mdi = mdi.groupby(lambda n: next(c for c in num + cat if c in n)).sum()
perm = permutation_importance(model, Xte[num + cat], yte, n_repeats=20, random_state=42)
perm = pd.Series(perm.importances_mean, index=num + cat)
order = perm.sort_values().index
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0), sharey=True)
titles = ("Impurity (feature_importances_)", "Permutation (accuracy lost)")
for ax, s, title in zip(axes, (mdi, perm), titles, strict=True):
    cols = [ACCENT if n == "age" else C[0] for n in order]
    ax.barh(range(len(order)), s[order], color=cols)
    ax.set_title(title, fontsize=10)
    ax.axvline(0, color=MUTED, lw=0.6)
axes[0].set_yticks(range(len(order)), order, fontsize=8)
fig.tight_layout(w_pad=1.5)
save(fig, "ens_importance")
print("  mdi:", mdi.round(3).to_dict())
print("  perm:", perm.round(3).to_dict())
_ = DS

# 4. Bootstrap samples as tables: rows (instances) drawn at random with
# replacement, all the columns (attributes) kept. Repeated rows in orange;
# under each sample, the rows it left out (its out-of-bag instances).
samples = [[1, 2, 2, 4, 5, 6], [1, 3, 3, 4, 6, 6], [2, 3, 4, 4, 5, 5]]
cols = ["$x_1$", "$x_2$", "$x_3$", "$x_4$", "$y$"]
fig, axes = plt.subplots(1, 4, figsize=(6.4, 2.7))


def table(ax, ids, title, repeated=()):
    ax.set_xlim(-1.2, len(cols))
    ax.set_ylim(-1.6, len(ids) + 1)
    ax.axis("off")
    for j, c in enumerate(cols):
        ax.text(j + 0.5, len(ids) + 0.35, c, ha="center", fontsize=11, color=MUTED)
    for i, r in enumerate(ids):
        yy = len(ids) - 1 - i
        col = ACCENT if r in repeated else C[0]
        ax.add_patch(plt.Rectangle((0, yy), len(cols), 0.86, color=col, alpha=0.18, lw=0))
        ax.text(-0.35, yy + 0.43, str(r), ha="right", va="center", fontsize=12, color=col)
    ax.set_title(title, fontsize=12)


table(axes[0], [1, 2, 3, 4, 5, 6], "Data")
for k, (ax, smp) in enumerate(zip(axes[1:], samples, strict=True)):
    rep = {r for r in smp if smp.count(r) > 1}
    table(ax, smp, f"Sample {k + 1}", rep)
    out = sorted(set(range(1, 7)) - set(smp))
    ax.text(len(cols) / 2, -0.9, "left out: " + ", ".join(map(str, out)), ha="center",
            fontsize=11, color=MUTED)  # fmt: skip
fig.tight_layout(w_pad=0.5)
save(fig, "ens_bootstrap")
