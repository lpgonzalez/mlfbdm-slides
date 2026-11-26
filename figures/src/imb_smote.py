# SPDX-FileCopyrightText: 2026 Lisardo Prieto González
# SPDX-License-Identifier: MIT
"""SMOTE in three steps: an instance, its neighbours, a synthetic point."""

import numpy as np

from _common import MUTED, C, plt, save

# Points placed by hand so that every step is easy to see.
mino = np.array(
    [
        [0.0, 0.0],
        [1.3, 0.6],
        [-0.9, 1.0],
        [0.5, -1.2],
        [2.1, 1.5],
        [-2.0, -0.3],
        [-1.7, 1.6],
        [1.9, -1.0],
        [-0.6, -1.6],
        [0.2, 1.7],
    ]
)
p = mino[0]
order = np.argsort(np.linalg.norm(mino - p, axis=1))
neigh = mino[order[1:4]]  # k = 3 nearest minority neighbours
q = neigh[0]
new = p + 0.55 * (q - p)

titles = [
    "1. Pick a minority instance",
    "2. Find its k = 3 nearest\nminority neighbours",
    "3. Choose one neighbour at random;\nnew point at a random place\non the segment to it",
]
fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.1))
for i, ax in enumerate(axes):
    ax.scatter(*mino.T, s=36, color=C[0], zorder=2)
    ax.scatter(*p, s=150, facecolors="none", edgecolors="#1B1E33", lw=1.6, zorder=3)
    if i == 1:
        for nb in neigh:
            ax.plot(*np.c_[p, nb], color=MUTED, lw=1, ls=":", zorder=1)
        ax.scatter(*neigh.T, s=110, facecolors="none", edgecolors=C[1], lw=1.6, zorder=3)
    if i == 2:
        ax.scatter(*q, s=110, facecolors="none", edgecolors=C[1], lw=1.6, zorder=3)
        ax.plot(*np.c_[p, q], color=C[5], lw=1.6, zorder=1)
        ax.scatter(*new, s=160, color=C[5], marker="*", zorder=4)
    ax.set_title(titles[i], fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlim(-2.6, 2.6)
    ax.set_ylim(-2.0, 2.0)
    ax.set_aspect("equal")
save(fig, "imb_smote")
