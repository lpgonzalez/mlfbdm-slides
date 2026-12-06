# SPDX-FileCopyrightText: 2026 Lisardo Prieto González
# SPDX-License-Identifier: MIT
"""The three tasks of the course at a glance: classification, regression, clustering."""

import numpy as np

from _common import MUTED, C, plt, save

rng = np.random.default_rng(11)
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))

# Classification: two groups of customers and the boundary between them.
ax = axes[0]
stay = rng.normal([3.0, 6.5], [1.3, 1.4], (40, 2))
cancel = rng.normal([7.0, 3.0], [1.3, 1.4], (40, 2))
ax.scatter(*stay.T, s=18, color=C[0], label="Stays")
ax.scatter(*cancel.T, s=22, color=C[1], marker="^", label="Cancels")
ax.plot([1.0, 9.5], [0.5, 9.5], color=MUTED, lw=1.5, ls="--")
ax.set_title("Classification: a category")
ax.set_xlabel("Days without buying")
ax.set_ylabel("Purchases per month")
ax.legend(loc="lower left", fontsize=8)

# Regression: rent grows with size, and the model is a line.
ax = axes[1]
m2 = rng.uniform(30, 140, 50)
rent = 300 + 9 * m2 + rng.normal(0, 120, 50)
xs = np.linspace(30, 140, 100)
ax.scatter(m2, rent, s=18, color=C[2])
ax.plot(xs, 300 + 9 * xs, color=MUTED, lw=1.8)
ax.set_title("Regression: a number")
ax.set_xlabel("Size (m²)")
ax.set_ylabel("Monthly rent (€)")

# Clustering: no labels, the groups have to be found.
ax = axes[2]
centres = [(2.5, 7.0), (7.0, 7.5), (5.0, 2.5)]
for i, c in enumerate(centres):
    pts = rng.normal(c, 0.9, (30, 2))
    ax.scatter(*pts.T, s=18, color=MUTED, alpha=0.75)
    ax.add_patch(plt.Circle(c, 2.0, fill=False, ls="--", lw=1.3, color=C[3 + i % 3]))
ax.set_title("Clustering: groups, no labels")
ax.set_xlabel("Spend on fresh food")
ax.set_ylabel("Spend on ready meals")
ax.set_aspect("equal")

for ax in axes:
    ax.set_xticks([])
    ax.set_yticks([])
axes[0].set_xlim(0, 10)
axes[0].set_ylim(0, 10)
axes[2].set_xlim(0, 10)
axes[2].set_ylim(0, 10)
fig.tight_layout()
save(fig, "intro_tasks")
