# SPDX-FileCopyrightText: 2026 Lisardo Prieto González
# SPDX-License-Identifier: MIT
"""Two small pictures for the introduction: a new instance to classify among
three classes, and the next value of a share price to predict."""

import numpy as np

from _common import MUTED, C, plt, save

ACCENT = "#B3470A"  # accent in the theme

rng = np.random.default_rng(3)

# Classification: three classes (circle, triangle, square) and a new point,
# drawn as an accent pentagon so it does not look like any of them. As in the
# regression picture, a "?" marker points to what the model has to decide.
fig, ax = plt.subplots(figsize=(4.2, 3.2))
new = np.array([4.4, 5.3])
groups = [
    ((2.5, 7.0), "o", C[0], "Circle"),
    ((7.5, 7.0), "^", C[1], "Triangle"),
    ((5.0, 2.5), "s", C[2], "Square"),
]
for centre, marker, color, name in groups:
    pts = rng.normal(centre, 1.0, (18, 2))
    # Keep the neighbourhood of the new point clear, so it is not read as
    # belonging to whatever class happens to sit right under it.
    pts = pts[np.linalg.norm(pts - new, axis=1) > 1.4]
    ax.scatter(*pts.T, s=45, marker=marker, color=color, label=name)
ask = np.array([5.6, 9.0])
ax.plot(*np.c_[ask, new], color=MUTED, lw=1.5, ls="--", zorder=2)
ax.scatter(*new, s=260, marker="p", color=ACCENT, zorder=3)
ax.scatter(*ask, s=420, color="white", edgecolor=ACCENT, lw=2, zorder=3)
ax.text(*ask, "?", ha="center", va="center", fontsize=15, weight="bold", color=ACCENT, zorder=4)
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.set_xticks([])
ax.set_yticks([])
ax.set_xlabel("Attribute 1")
ax.set_ylabel("Attribute 2")
ax.legend(loc="lower right", fontsize=8)
fig.tight_layout()
save(fig, "intro_classification")

# Regression: a share price over the last 30 days, and tomorrow's value.
fig, ax = plt.subplots(figsize=(4.2, 3.2))
days = np.arange(1, 31)
price = 20 + np.cumsum(rng.normal(0.08, 0.45, days.size))
ax.plot(days, price, color=C[2], lw=2, marker="o", ms=3)
nxt = (31.5, price[-1] + 1.0)
ax.plot([30, nxt[0]], [price[-1], nxt[1]], color=MUTED, lw=1.5, ls="--")
ax.scatter(*nxt, s=420, color="white", edgecolor=ACCENT, lw=2, zorder=3)
ax.text(*nxt, "?", ha="center", va="center", fontsize=15, weight="bold", color=ACCENT, zorder=4)
ax.set_xlim(0, 33)
ax.set_ylim(price.min() - 0.5, nxt[1] + 1.0)
ax.set_xlabel("Day")
ax.set_ylabel("Share price (€)")
fig.tight_layout()
save(fig, "intro_regression")
