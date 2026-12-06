# SPDX-FileCopyrightText: 2026 Lisardo Prieto González
# SPDX-License-Identifier: MIT
"""Figures for 02.3, decision trees, on the course datasets."""

from pathlib import Path

import numpy as np
from matplotlib.colors import ListedColormap
from sklearn.model_selection import KFold, cross_validate
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from _common import MUTED, C, ds_title, plt, save

ACCENT = "#B3470A"  # accent in the theme
DATA = Path(__file__).resolve().parents[2] / "datasets"
CV = KFold(5, shuffle=True, random_state=42)


def read(name: str) -> dict[str, np.ndarray]:
    """A course dataset as a dict of columns (numbers where possible)."""
    lines = (DATA / name / f"{name}.csv").read_text(encoding="utf-8").splitlines()
    header = lines[0].split(",")
    cols = list(zip(*[line.split(",") for line in lines[1:]], strict=True))
    out = {}
    for h, col in zip(header, cols, strict=True):
        try:
            out[h] = np.array([float(v) if v else np.nan for v in col])
        except ValueError:
            out[h] = np.array(col)
    return out


gym = read("churn")
cancel = gym["churn"] == "yes"

# 1. Regions of a classification tree, for three depths: always boxes with
# sides parallel to the axes.
X2 = np.c_[gym["days_since_last_visit"], gym["visits_per_week"]]
xx, yy = np.meshgrid(np.linspace(-1, 60, 400), np.linspace(0, 6.2, 300))
regions = ListedColormap(["#D7E8F4", "#FBEBCB"])  # pale C[0], pale C[1]
fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.0), sharey=True)
for ax, depth in zip(axes, (1, 3, 12), strict=True):
    tree = DecisionTreeClassifier(max_depth=depth, random_state=42).fit(X2, cancel)
    zz = tree.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, zz, levels=[-0.5, 0.5, 1.5], cmap=regions)
    ax.scatter(*X2[~cancel].T, s=5, color=C[0], alpha=0.5)
    ax.scatter(*X2[cancel].T, s=8, color=C[1], marker="^", alpha=0.8)
    ax.set_title(f"max_depth = {depth}  ({tree.get_n_leaves()} leaves)")
    ax.set_xlim(-1, 60)
    ax.set_ylim(0, 6.2)
    ax.set_xlabel("Days since last visit")
axes[0].set_ylabel("Visits per week")
fig.tight_layout(w_pad=1.5)
save(fig, "tree_regions")

# 2. Training data against cross-validation, for each depth: churn
# (accuracy) and rents (MAE).
gym_X = np.c_[gym["tenure_months"], gym["monthly_fee"], gym["visits_per_week"],
              gym["days_since_last_visit"], gym["complaints_3m"],
              gym["contract"] == "monthly"]  # fmt: skip
flats = read("rents")
flat_X = np.c_[flats["size_m2"], flats["distance_centre_km"], flats["rooms"], flats["floor"],
               flats["year_built"], flats["has_lift"] == "yes"]  # fmt: skip
depths = list(range(1, 16))
fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.1))
cls_train, cls_cv, reg_train, reg_cv = [], [], [], []
for d in depths:
    r = cross_validate(DecisionTreeClassifier(max_depth=d, random_state=42), gym_X, cancel, cv=CV,
                       return_train_score=True)  # fmt: skip
    cls_train.append(r["train_score"].mean())
    cls_cv.append(r["test_score"].mean())
    r = cross_validate(DecisionTreeRegressor(max_depth=d, random_state=42), flat_X,
                       flats["rent_eur"], cv=CV, scoring="neg_mean_absolute_error",
                       return_train_score=True)  # fmt: skip
    reg_train.append(-r["train_score"].mean())
    reg_cv.append(-r["test_score"].mean())
ax = axes[0]
ax.plot(depths, cls_train, color=C[1], lw=2, marker="o", ms=3, label="On the training data")
ax.plot(depths, cls_cv, color=C[0], lw=2, marker="s", ms=3, label="On new data (cross-validation)")
ax.axhline(np.mean(~cancel), color=MUTED, lw=1.2, ls="--")
ds_title(ax, "Overfit Gym", "accuracy (higher is better)")
ax.set_xlabel("max_depth")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.legend(loc="upper left", fontsize=8)
ax = axes[1]
ax.plot(depths, reg_train, color=C[1], lw=2, marker="o", ms=3)
ax.plot(depths, reg_cv, color=C[0], lw=2, marker="s", ms=3)
ds_title(ax, "Gradient Falls", "MAE in € (lower is better)")
ax.set_xlabel("max_depth")
fig.tight_layout(w_pad=2)
save(fig, "tree_depth_curve")
best = int(np.argmin(reg_cv))
print(f"  churn: best depth {depths[int(np.argmax(cls_cv))]} ({max(cls_cv):.1%})")
print(f"  rents: best depth {depths[best]} (MAE {reg_cv[best]:.0f})")

# 3. A regression tree predicts a constant in each leaf: rent from size in
# Kernel Park, for three depths.
kp = flats["district"] == "Kernel Park"
Xs = flats["size_m2"][kp].reshape(-1, 1)
ys = flats["rent_eur"][kp]
grid = np.linspace(Xs.min(), Xs.max(), 600).reshape(-1, 1)
fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.8), sharey=True)
for ax, depth in zip(axes, (1, 2, 6), strict=True):
    tree = DecisionTreeRegressor(max_depth=depth, random_state=42).fit(Xs, ys)
    ax.scatter(Xs, ys, s=8, color=C[2], alpha=0.6)
    ax.plot(grid, tree.predict(grid), color=ACCENT, lw=1.8)
    ax.set_title(f"max_depth = {depth}  ({tree.get_n_leaves()} leaves)")
    ax.set_xlabel("Size (m²)")
axes[0].set_ylabel("Monthly rent (€)")
fig.tight_layout(w_pad=1.5)
save(fig, "tree_regression_steps")

# 4. Regression tree against model tree, on a small made-up example: salary
# by age, for data miners and for everybody else.
ages = np.arange(20, 51, 5)
miner = 2000 + (ages - 20) * 100
other = 2000 + (ages - 20) * 10
fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.0), sharey=True)
for ax, title in zip(axes, ("Regression tree (depth 2)", "Model tree"), strict=True):
    ax.scatter(ages, miner, s=36, color=C[0], label="Data miners", zorder=3)
    ax.scatter(ages, other, s=36, color=C[1], marker="s", label="Others", zorder=3)
    ax.set_title(title)
    ax.set_xlabel("Age")
    ax.set_xlim(17, 53)
# Regression tree: one average per leaf (data miner?, then age <= 30?).
for values, color in ((miner, C[0]), (other, C[1])):
    young, old = values[ages <= 30].mean(), values[ages > 30].mean()
    axes[0].hlines([young, old], [18, 32.5], [32.5, 52], color=color, lw=2.2)
    axes[0].text(25, young + 120, f"{young:.0f}", ha="center", fontsize=8, color=color)
    axes[0].text(42, old + 120, f"{old:.0f}", ha="center", fontsize=8, color=color)
axes[0].axvline(32.5, color=MUTED, lw=1, ls=":")
# Model tree: a straight line per leaf, which here fits exactly.
line_ages = np.array([18, 52])
axes[1].plot(line_ages, 2000 + (line_ages - 20) * 100, color=C[0], lw=2.2)
axes[1].plot(line_ages, 2000 + (line_ages - 20) * 10, color=C[1], lw=2.2)
axes[0].set_ylabel("Monthly salary (€)")
axes[0].legend(loc="upper left", fontsize=8)
fig.tight_layout(w_pad=2)
save(fig, "tree_model_vs_regression")
