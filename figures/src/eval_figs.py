# SPDX-FileCopyrightText: 2026 Lisardo Prieto González
# SPDX-License-Identifier: MIT
"""Figures for 02.2, model evaluation, on the course datasets."""

from pathlib import Path

import numpy as np
from sklearn.model_selection import (
    KFold,
    ShuffleSplit,
    cross_val_predict,
    cross_val_score,
    learning_curve,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from _common import MUTED, C, plt, save

ACCENT = "#B3470A"  # accent in the theme
DATA = Path(__file__).resolve().parents[2] / "datasets"
CV = KFold(5, shuffle=True, random_state=42)


def read(name: str, cols: list[str], target: str) -> tuple[np.ndarray, np.ndarray]:
    lines = (DATA / name / f"{name}.csv").read_text(encoding="utf-8").splitlines()
    header = lines[0].split(",")
    rows = [line.split(",") for line in lines[1:]]
    X = np.array([[float(r[header.index(c)]) for c in cols] for r in rows])
    y = np.array([r[header.index(target)] for r in rows])
    return X, y


def knn(k: int = 15):
    return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))


gym_cols = ["tenure_months", "monthly_fee", "visits_per_week", "days_since_last_visit"]
X, y = read("churn", [*gym_cols, "complaints_3m"], "churn")
majority = np.mean(y == "no")

# 1. Accuracy on the training data against cross-validation, for each k.
ks = list(range(1, 62, 2))
train_acc = [knn(k).fit(X, y).score(X, y) for k in ks]
cv_acc = [cross_val_score(knn(k), X, y, cv=CV).mean() for k in ks]
fig, ax = plt.subplots(figsize=(6.4, 3.2))
ax.plot(ks, train_acc, color=C[1], lw=2, marker="o", ms=3, label="On the training data")
ax.plot(ks, cv_acc, color=C[0], lw=2, marker="s", ms=3, label="On new data (cross-validation)")
ax.axhline(majority, color=MUTED, lw=1.2, ls="--")
ax.text(61, majority - 0.006, f"Always 'stays': {majority:.1%}", ha="right", va="top", fontsize=8,
        color=MUTED)  # fmt: skip
ax.set_xlabel("k (number of neighbours)")
ax.set_ylabel("Accuracy")
ax.set_ylim(0.74, 1.01)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.legend(loc="upper right", fontsize=8)
fig.tight_layout()
save(fig, "eval_k_curve")

# 2. Thirty holdout splits of the same data, each with a different seed.
accs = []
for seed in range(30):
    a, b, c, d = train_test_split(X, y, test_size=1 / 3, random_state=seed)
    accs.append(knn().fit(a, c).score(b, d))
fig, ax = plt.subplots(figsize=(6.4, 1.9))
ax.scatter(accs, np.zeros(len(accs)) + np.random.default_rng(42).uniform(-0.25, 0.25, len(accs)),
           s=28, color=C[0], alpha=0.8)  # fmt: skip
ax.axvline(np.mean(accs), color=ACCENT, lw=1.8)
ax.text(np.mean(accs), 0.42, f" mean {np.mean(accs):.1%}", color=ACCENT, fontsize=8, va="bottom")
ax.set_ylim(-0.5, 0.75)
ax.set_yticks([])
ax.set_xlabel("Accuracy on the test partition")
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.spines["left"].set_visible(False)
fig.tight_layout()
save(fig, "eval_holdout_spread")
print(f"  holdout from {min(accs):.1%} to {max(accs):.1%}")

# 3. How precise an accuracy measured on N test instances is: half the
# width of its 95% confidence interval (Wilson score interval).
n = np.linspace(30, 3000, 400)
z = 1.96
fig, ax = plt.subplots(figsize=(5.2, 3.2))
for f, color in ((0.75, C[1]), (0.90, C[0]), (0.95, C[2])):
    half = z * np.sqrt(f * (1 - f) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    ax.plot(n, half, color=color, lw=2, label=f"accuracy {f:.0%}")
ax.set_xscale("log")
ax.set_xticks([30, 100, 300, 1000, 3000])
ax.set_xticklabels(["30", "100", "300", "1000", "3000"])
ax.set_xlabel("Instances in the test partition")
ax.set_ylabel("Margin of error (±)")
ax.yaxis.set_major_locator(plt.MultipleLocator(0.02))
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.legend(fontsize=8)
fig.tight_layout()
save(fig, "eval_ci_width")

# 4. Rents: prediction against actual value, each flat predicted by a model
# that did not see it (cross-validation).
Xr, yr = read("rents", ["size_m2", "distance_centre_km", "rooms", "floor", "year_built"],
              "rent_eur")  # fmt: skip
yr = yr.astype(float)
model = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5))
pred = cross_val_predict(model, Xr, yr, cv=CV)
err = np.abs(pred - yr)
big = err > np.quantile(err, 0.985)
fig, ax = plt.subplots(figsize=(4.6, 3.4))
ax.scatter(yr[~big], pred[~big], s=9, color=C[2], alpha=0.6)
ax.scatter(yr[big], pred[big], s=26, color=ACCENT, label="Largest errors")
lim = [0, max(yr.max(), pred.max()) * 1.03]
ax.plot(lim, lim, color=MUTED, lw=1.2, ls="--")
ax.text(lim[1] * 0.97, lim[1] * 0.9, "perfect\nprediction", ha="right", fontsize=8, color=MUTED)
ax.set_xlim(lim)
ax.set_ylim(lim)
ax.set_xlabel("Actual rent (€)")
ax.set_ylabel("Predicted rent (€)")
ax.legend(loc="upper left", fontsize=8)
fig.tight_layout()
save(fig, "eval_pred_vs_actual")

# 5. Learning curve: accuracy on new data as the training set grows. Each
# point averages 30 random splits with 250 members for testing.
sizes = [20, 40, 60, 100, 150, 200, 300, 400, 500, 600, 750]
curve = learning_curve(knn(), X, y, train_sizes=sizes,
                       cv=ShuffleSplit(30, test_size=0.25, random_state=42))  # fmt: skip
mean, std = curve[2].mean(axis=1), curve[2].std(axis=1)
fig, ax = plt.subplots(figsize=(5.4, 3.2))
ax.fill_between(sizes, mean - std, mean + std, color=C[0], alpha=0.15, lw=0)
ax.plot(sizes, mean, color=C[0], lw=2, marker="o", ms=4)
ax.axhline(majority, color=MUTED, lw=1.2, ls="--")
ax.text(750, majority - 0.004, f"Always 'stays': {majority:.1%}", ha="right", va="top", fontsize=8,
        color=MUTED)  # fmt: skip
ax.axvspan(500, 760, color="#DCDFEA", alpha=0.5, lw=0)
ax.text(630, 0.845, "barely\nimproves", ha="center", fontsize=8, color=MUTED)
ax.set_xlim(0, 760)
ax.set_ylim(0.74, 0.87)
ax.set_xlabel("Members used for training")
ax.set_ylabel("Accuracy on new members")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
fig.tight_layout()
save(fig, "eval_learning_curve")
for s_, m_ in zip(sizes, mean, strict=True):
    print(f"    {s_:>4} members: {m_:.1%}")
