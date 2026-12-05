# SPDX-FileCopyrightText: 2026 Lisardo Prieto González
# SPDX-License-Identifier: MIT
"""Figures for 02.1: other distances, and neighbours weighted by distance."""

import numpy as np

from _common import MUTED, C, plt, save

ACCENT = "#B3470A"  # accent in the theme

# 1. Two ways of going from A to B in a city of blocks, and the points at
# distance 1 from the centre for three distances.
fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.9))
ax = axes[0]
for v in range(6):
    ax.axvline(v, color="#DCDFEA", lw=1, zorder=0)
    ax.axhline(v, color="#DCDFEA", lw=1, zorder=0)
a, b = np.array([1, 1]), np.array([4, 5])
ax.plot(*np.c_[a, b], color=C[0], lw=2.2, label="Euclidean: 5 blocks")
ax.plot([1, 1, 2, 2, 4, 4], [1, 2, 2, 4, 4, 5], color=C[1], lw=2.2, ls="--",
        label="Manhattan: 3 + 4 = 7 blocks")  # fmt: skip
ax.scatter(*np.c_[a, b], s=60, color="#1B1E33", zorder=3)
ax.text(a[0] - 0.15, a[1] - 0.25, "A", ha="right", va="top", fontsize=11, weight="bold")
ax.text(b[0] + 0.15, b[1] + 0.05, "B", ha="left", va="bottom", fontsize=11, weight="bold")
ax.set_xlim(0, 5.6)
ax.set_ylim(0, 5.6)
ax.set_aspect("equal")
ax.set_xticks([])
ax.set_yticks([])
ax.set_title("Walking in a city of blocks")
ax.legend(loc="lower right", fontsize=8)

ax = axes[1]
t = np.linspace(0, 2 * np.pi, 400)
ax.plot(np.cos(t), np.sin(t), color=C[0], lw=2, label="Euclidean: circle")
ax.plot([1, 0, -1, 0, 1], [0, 1, 0, -1, 0], color=C[1], lw=2, ls="--", label="Manhattan: diamond")
ax.plot([1, -1, -1, 1, 1], [1, 1, -1, -1, 1], color=C[2], lw=2, ls=":", label="Chebyshev: square")
ax.scatter([0], [0], s=40, color="#1B1E33", zorder=3)
ax.set_xlim(-1.5, 1.5)
ax.set_ylim(-1.5, 1.6)
ax.set_aspect("equal")
ax.set_xticks([])
ax.set_yticks([])
ax.set_title("Points at distance 1 from the centre")
ax.legend(loc="upper center", fontsize=7.5, ncol=3, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(w_pad=2)
save(fig, "knn_distances")

# 2. Weighted vote: one square very close, two triangles further away.
new = np.array([0.0, 0.0])
pts = {"sq": np.array([1.0, 0.0]), "t1": np.array([-1.5, 2.0]), "t2": np.array([-1.8, -2.4])}
fig, ax = plt.subplots(figsize=(4.6, 3.4))
# Where to write each label, from the middle of its line, so it does not
# sit on the line itself.
offsets = {"sq": (-0.1, 0.25), "t1": (0.3, 0.0), "t2": (0.3, 0.0)}
for key, p in pts.items():
    d = np.linalg.norm(p - new)
    ax.plot(*np.c_[new, p], color=MUTED, lw=6 / d, alpha=0.7, zorder=1)
    label = f"d = {d:.1f}, weight = {1 / d:.2f}"
    va = "bottom" if key == "sq" else "center"
    ax.text(*((new + p) / 2 + offsets[key]), label, fontsize=8, color=MUTED, ha="left", va=va)
ax.scatter(*pts["sq"], s=110, marker="s", color=C[2], zorder=3, label="Square")
ax.scatter(*np.c_[pts["t1"], pts["t2"]], s=130, marker="^", color=C[1], zorder=3, label="Triangle")
ax.scatter(*new, s=330, color="white", edgecolor=ACCENT, lw=2, zorder=4)
ax.text(*new, "?", ha="center", va="center", fontsize=13, weight="bold", color=ACCENT, zorder=5)
ax.set_aspect("equal")
ax.set_xlim(-2.6, 2.2)
ax.set_ylim(-3.0, 2.6)
ax.set_xticks([])
ax.set_yticks([])
ax.legend(loc="lower right", fontsize=8)
fig.tight_layout()
save(fig, "knn_weighted")

# 3. Chebyshev on a chessboard: a king needs max(|dx|, |dy|) moves to reach
# a square. Each square shows how many moves it takes from the king.
king = (3, 3)
target = (6, 5)
shades = ["#B3470A", "#F3D5C2", "#F8E6DA", "#FBF0E9", "#FDF7F3", "#FFFFFF", "#FFFFFF", "#FFFFFF"]
fig, ax = plt.subplots(figsize=(3.8, 3.8))
for i in range(8):
    for j in range(8):
        d = max(abs(i - king[0]), abs(j - king[1]))
        ax.add_patch(plt.Rectangle((i, j), 1, 1, fc=shades[d], ec="#DCDFEA", lw=0.8))
        if d:
            ax.text(i + 0.5, j + 0.5, str(d), ha="center", va="center", fontsize=9, color=MUTED)
ax.text(
    king[0] + 0.5,
    king[1] + 0.5,
    "K",
    ha="center",
    va="center",
    fontsize=14,
    weight="bold",
    color="white",
)
ax.add_patch(plt.Rectangle(target, 1, 1, fill=False, ec=C[0], lw=2.5))
path = [(3, 3), (4, 4), (5, 5), (6, 5)]
xs, ys = zip(*[(x + 0.5, y + 0.5) for x, y in path], strict=True)
ax.plot(xs, ys, color=C[0], lw=2, marker="o", ms=4)
ax.set_xlim(0, 8)
ax.set_ylim(0, 8)
ax.set_aspect("equal")
ax.axis("off")
fig.tight_layout()
save(fig, "knn_chebyshev")

# 4. Minkowski: the points at distance 1 for several values of p.
fig, ax = plt.subplots(figsize=(3.8, 3.6))
t = np.linspace(0, 2 * np.pi, 800)
for p, color, ls in ((1, C[1], "--"), (1.5, C[3], "-."), (2, C[0], "-"), (4, C[4], "-")):
    r = (np.abs(np.cos(t)) ** p + np.abs(np.sin(t)) ** p) ** (-1 / p)
    ax.plot(r * np.cos(t), r * np.sin(t), color=color, lw=1.8, ls=ls, label=f"p = {p:g}")
ax.plot([1, -1, -1, 1, 1], [1, 1, -1, -1, 1], color=C[2], lw=1.8, ls=":", label="p = \u221e")
ax.scatter([0], [0], s=30, color="#1B1E33", zorder=3)
ax.set_xlim(-1.25, 1.25)
ax.set_ylim(-1.25, 1.25)
ax.set_aspect("equal")
ax.set_xticks([])
ax.set_yticks([])
ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
fig.tight_layout()
save(fig, "knn_minkowski")
