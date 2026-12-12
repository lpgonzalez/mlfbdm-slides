# SPDX-FileCopyrightText: 2026 Lisardo Prieto González
# SPDX-License-Identifier: MIT
"""Figures for 02.1: the feature space and KNN, on the course datasets."""

from pathlib import Path

import numpy as np

from _common import MUTED, C, plt, save

ACCENT = "#B3470A"  # accent in the theme
DATA = Path(__file__).resolve().parents[2] / "datasets"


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


def question(ax, x, y, size=380):
    ax.scatter(x, y, s=size, color="white", edgecolor=ACCENT, lw=2, zorder=5)
    ax.text(x, y, "?", ha="center", va="center", fontsize=13, weight="bold", color=ACCENT, zorder=6)


gym = read("churn")
flats = read("rents")
stay, cancel = gym["churn"] == "no", gym["churn"] == "yes"

# 1. Feature space, classification: each member is a point.
fig, ax = plt.subplots(figsize=(4.6, 3.3))
x, y = gym["days_since_last_visit"], gym["tenure_months"]
ax.scatter(x[stay], y[stay], s=10, color=C[0], alpha=0.6, label="Stays")
ax.scatter(x[cancel], y[cancel], s=14, color=C[1], marker="^", alpha=0.8, label="Cancels")
ax.set_xlim(-2, 60)
ax.set_ylim(0, 72)
ax.set_xlabel("Days since last visit")
ax.set_ylabel("Months as a member")
ax.legend(loc="upper right", fontsize=8)
fig.tight_layout()
save(fig, "knn_space_churn")

# 2. Feature space, regression: rent against size in one district.
kp = flats["district"] == "Kernel Park"
fig, ax = plt.subplots(figsize=(4.6, 3.3))
ax.scatter(flats["size_m2"][kp], flats["rent_eur"][kp], s=12, color=C[2], alpha=0.8)
ax.set_xlabel("Size (m²)")
ax.set_ylabel("Monthly rent (€)")
fig.tight_layout()
save(fig, "knn_space_rents")

# 3. Majority vote: the prediction can change with k. Points placed by hand
# so that k=3 says "triangle" and k=5 says "square".
new = np.array([0.0, 0.0])
tri = np.array([[0.55, 0.35], [-0.35, 0.6], [1.6, 1.3], [-1.7, 1.2], [1.9, -0.9]])
sqr = np.array([[0.4, -0.75], [-1.05, -0.45], [1.0, 0.85], [-0.4, -1.4], [-1.5, 1.9], [2.2, 0.2]])
dist = np.linalg.norm(np.vstack([tri, sqr]) - new, axis=1)
r3, r5 = np.sort(dist)[2] + 0.12, np.sort(dist)[4] + 0.12
fig, ax = plt.subplots(figsize=(4.4, 3.4))
for r, label in ((r3, "k = 3"), (r5, "k = 5")):
    ax.add_patch(plt.Circle(new, r, fill=False, ls="--", lw=1.3, color=MUTED))
    ax.text(
        new[0] + r * 0.72, new[1] - r * 0.72, label, fontsize=9, color=MUTED, ha="left", va="top"
    )
ax.scatter(*tri.T, s=70, marker="^", color=C[1], label="Triangle", zorder=3)
ax.scatter(*sqr.T, s=60, marker="s", color=C[2], label="Square", zorder=3)
question(ax, *new, size=300)
ax.set_aspect("equal")
ax.set_xlim(-2.4, 2.8)
ax.set_ylim(-2.0, 2.3)
ax.set_xticks([])
ax.set_yticks([])
ax.legend(loc="upper right", fontsize=8)
fig.tight_layout()
save(fig, "knn_vote")

# 4. Regression with k=1 and k=15: rent from size only, in Kernel Park.
X = flats["size_m2"][kp].reshape(-1, 1)
yr = flats["rent_eur"][kp]
grid = np.linspace(X.min(), X.max(), 500).reshape(-1, 1)
fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.5), sharey=True)
# What KNeighborsRegressor predicts, written out so that ties are broken
# always the same way. Sizes are whole square metres, so many flats are at
# the same distance from a point of the grid, and which of them enter the k
# nearest depends on the system. A stable sort keeps them in the order of
# the table.
dist = np.abs(grid - X.ravel())
for ax, k in zip(axes, (1, 15), strict=True):
    nearest = np.argsort(dist, axis=1, kind="stable")[:, :k]
    ax.scatter(X, yr, s=10, color=C[2], alpha=0.6)
    ax.plot(grid, yr[nearest].mean(axis=1), color=ACCENT, lw=1.6)
    ax.set_title(f"k = {k}")
    ax.set_xlabel("Size (m²)")
axes[0].set_ylabel("Monthly rent (€)")
fig.tight_layout(w_pad=2)
save(fig, "knn_regression_k")
