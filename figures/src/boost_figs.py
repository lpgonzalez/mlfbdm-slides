# SPDX-FileCopyrightText: 2026 Lisardo Prieto González
# SPDX-License-Identifier: MIT
"""Figures for 04.3, boosting."""

import csv
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from _common import MUTED, C, ds_title, plt, save

warnings.filterwarnings("ignore")
ACCENT = "#B3470A"  # accent in the theme
DATA = Path(__file__).resolve().parents[2] / "datasets"
rng = np.random.default_rng(42)

# 1. AdaBoost by hand on ten made-up points on a line, with stumps (one
# threshold each). Point size: its weight. Each round: the stump, its
# weighted error and its say (alpha). Last row: the weighted vote.
xp = np.arange(1, 11) / 10
yp = np.array([1, 1, 1, -1, -1, -1, -1, 1, 1, 1])


def best_stump(w):
    best = None
    for thr in np.arange(0.05, 1.06, 0.1):
        for sign in (1, -1):
            pred = np.where(xp < thr, sign, -sign)
            err = w[pred != yp].sum()
            if best is None or err < best[0]:
                best = (err, thr, sign)
    return best


w = np.full(10, 0.1)
rounds = []
for _ in range(3):
    err, thr, sign = best_stump(w)
    alpha = 0.5 * np.log((1 - err) / err)
    pred = np.where(xp < thr, sign, -sign)
    rounds.append((w.copy(), thr, sign, err, alpha, pred))
    w = w * np.exp(-alpha * yp * pred)
    w = w / w.sum()
score = sum(a * p for _, _, _, _, a, p in rounds)
fig, axes = plt.subplots(4, 1, figsize=(6.6, 4.4), sharex=True)
for k, (ax, (wk, thr, _sign, err, alpha, pred)) in enumerate(zip(axes, rounds, strict=False)):
    for v in (-1, 1):
        mask = yp == v
        ax.scatter(xp[mask], np.zeros(mask.sum()), s=wk[mask] * 900, color=C[0] if v < 0 else C[1],
                   marker="o" if v < 0 else "s", zorder=3)  # fmt: skip
    ax.axvspan(0, thr, color=C[1] if _sign > 0 else C[0], alpha=0.10, lw=0)
    ax.axvspan(thr, 1.05, color=C[0] if _sign > 0 else C[1], alpha=0.10, lw=0)
    ax.axvline(thr, color=MUTED, lw=1.5, ls="--")
    wrong = pred != yp
    ax.scatter(xp[wrong], np.zeros(wrong.sum()), s=wk[wrong] * 900 + 160, facecolor="none",
               edgecolor=ACCENT, lw=1.4, zorder=4)  # fmt: skip
    ax.set_yticks([])
    ax.set_ylim(-1, 1)
    ax.set_ylabel(f"Round {k + 1}", fontsize=9)
    ax.text(1.07, 0, f"error {err:.2f}\n" + rf"$\alpha$ = {alpha:.2f}", va="center", fontsize=9)
ax = axes[3]
for v in (-1, 1):
    mask = yp == v
    ax.scatter(xp[mask], np.zeros(mask.sum()), s=60, color=C[0] if v < 0 else C[1],
               marker="o" if v < 0 else "s", zorder=3)  # fmt: skip
for x0, s0 in zip(xp, score, strict=True):
    ax.text(x0, 0.45, f"{s0:+.2f}", ha="center", fontsize=8, color=MUTED)
ax.set_yticks([])
ax.set_ylim(-1, 1)
ax.set_ylabel("Vote", fontsize=9)
ax.set_xlim(0.0, 1.05)
ax.set_xticks([])
ax.set_xlabel("$x$")
fig.tight_layout(h_pad=0.3)
save(fig, "boost_ada_rounds")
for k, (_, thr, sign, err, alpha, _) in enumerate(rounds):
    print(f"  round {k + 1}: threshold {thr:.2f} sign {sign} error {err:.3f} alpha {alpha:.3f}")
print("  vote:", np.round(score, 2), "all right:", bool((np.sign(score) == yp).all()))

# 2. The say of a model, alpha, against its weighted error.
eps = np.linspace(0.02, 0.6, 300)
fig, ax = plt.subplots(figsize=(4.0, 2.5))
ax.plot(eps, 0.5 * np.log((1 - eps) / eps), color=C[0], lw=2)
ax.axhline(0, color=MUTED, lw=0.6)
ax.axvline(0.5, color=MUTED, lw=0.8, ls=":")
ax.text(0.51, 1.2, "coin toss", fontsize=8, color=MUTED)
ax.set_xlabel(r"Weighted error $\varepsilon$")
ax.set_ylabel(r"Say $\alpha$")
fig.tight_layout()
save(fig, "boost_alpha")

# Overfit Gym, with the preprocessing of 03.2, 70% train and 30% test.
with open(DATA / "churn" / "churn.csv", encoding="utf-8") as f:
    gym = pd.DataFrame(list(csv.DictReader(f)))
num = ["age", "tenure_months", "monthly_fee", "visits_per_week", "days_since_last_visit",
       "complaints_3m"]  # fmt: skip
cat = ["contract", "payment", "signup_weekday"]
for c in num:
    gym[c] = pd.to_numeric(gym[c].replace("", np.nan))
numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
prep = ColumnTransformer(
    [("num", numeric, num), ("cat", OneHotEncoder(handle_unknown="ignore"), cat)]
)
Xtr, Xte, ytr, yte = train_test_split(gym, gym["churn"], test_size=0.3, random_state=42,
                                      stratify=gym["churn"])  # fmt: skip
Ptr, Pte = prep.fit_transform(Xtr), prep.transform(Xte)

# 3. AdaBoost with stumps on Overfit Gym: accuracy against the number of
# stumps, on the training and on the test data.
ada = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=1000, random_state=42)
ada.fit(Ptr, ytr)
tr = list(ada.staged_score(Ptr, ytr))
te = list(ada.staged_score(Pte, yte))
ns = np.arange(1, len(tr) + 1)
fig, ax = plt.subplots(figsize=(5.4, 2.8))
ax.plot(ns, tr, color=C[1], lw=1.8, label="Training data")
ax.plot(ns, te, color=C[0], lw=1.8, label="Test data")
best = int(np.argmax(te)) + 1
ax.axvline(best, color=MUTED, lw=0.8, ls=":")
ax.set_xscale("log")
ax.set_xlabel("Number of stumps")
ax.set_ylabel("Accuracy")
ax.legend(fontsize=8, frameon=False, loc="lower right")
ds_title(ax, "Overfit Gym", "AdaBoost with stumps")
fig.tight_layout()
save(fig, "boost_ada_curve")
print(f"  ada: best test {max(te):.3f} at {best}, at 1000: train {tr[-1]:.3f} test {te[-1]:.3f}")

# 4. Gradient boosting by hand on made-up data: start with the mean, fit a
# small tree to what is still wrong (the residuals), add a fraction of it,
# repeat.
x = np.sort(rng.uniform(0, 6, 80))
y = np.sin(x) + 0.3 * x + rng.normal(0, 0.2, x.size)
xs = np.linspace(0, 6, 400)
lr = 0.1
F = np.full(x.size, y.mean())
Fs = np.full(xs.size, y.mean())
curves = {0: Fs.copy()}
for t in range(1, 101):
    h = DecisionTreeRegressor(max_depth=2).fit(x.reshape(-1, 1), y - F)
    F += lr * h.predict(x.reshape(-1, 1))
    Fs += lr * h.predict(xs.reshape(-1, 1))
    if t in (1, 10, 100):
        curves[t] = Fs.copy()
fig, axes = plt.subplots(1, 4, figsize=(8.4, 2.4), sharey=True)
for ax, (t, cv) in zip(axes, curves.items(), strict=True):
    ax.scatter(x, y, s=8, color=MUTED, zorder=3)
    ax.plot(xs, cv, color=C[0], lw=2)
    ax.set_title({0: "Start: the mean", 1: "After 1 tree"}.get(t, f"After {t} trees"), fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
fig.tight_layout(w_pad=0.6)
save(fig, "boost_gb_steps")

# 5. Learning rate on Gradient Falls: test MAE against the number of
# trees (depth 3), for three learning rates.
with open(DATA / "rents" / "rents.csv", encoding="utf-8") as f:
    rents = pd.DataFrame(list(csv.DictReader(f)))
rnum = ["size_m2", "distance_centre_km", "rooms", "floor", "year_built"]
for c in rnum + ["rent_eur"]:
    rents[c] = pd.to_numeric(rents[c])
rcat = ["has_lift", "district"]
rprep = ColumnTransformer(
    [("num", StandardScaler(), rnum), ("cat", OneHotEncoder(handle_unknown="ignore"), rcat)]
)
Rtr, Rte, rtr, rte = train_test_split(rents, rents["rent_eur"], test_size=0.3, random_state=42)
Qtr, Qte = rprep.fit_transform(Rtr), rprep.transform(Rte)
fig, ax = plt.subplots(figsize=(5.4, 2.8))
for lrate, col in ((1.0, C[1]), (0.1, C[0]), (0.01, C[2])):
    gb = GradientBoostingRegressor(
        n_estimators=2000, learning_rate=lrate, max_depth=3, random_state=42
    )
    gb.fit(Qtr, rtr)
    mae = [np.abs(p - rte).mean() for p in gb.staged_predict(Qte)]
    ax.plot(np.arange(1, 2001), mae, color=col, lw=1.8, label=f"learning rate {lrate:g}")
    print(
        f"  lr {lrate}: best MAE {min(mae):.0f} at {int(np.argmin(mae)) + 1}, at 2000 {mae[-1]:.0f}"
    )
ax.set_xscale("log")
ax.set_ylim(80, 400)
ax.set_xlabel("Number of trees")
ax.set_ylabel("Test MAE (€)")
ax.legend(fontsize=8, frameon=False)
ds_title(ax, "Gradient Falls", "gradient boosting")
fig.tight_layout()
save(fig, "boost_lr")
