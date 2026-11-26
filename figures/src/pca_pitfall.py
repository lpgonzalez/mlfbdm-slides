# SPDX-FileCopyrightText: 2026 Lisardo Prieto González
# SPDX-License-Identifier: MIT
"""PCA keeps the direction with most variance, which may not separate the classes."""

import numpy as np
from sklearn.decomposition import PCA

from _common import C, plt, save

rng = np.random.default_rng(5)
n = 250
angle = np.deg2rad(30)
R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
a = rng.normal([0, -0.7], [2.2, 0.35], (n, 2)) @ R.T
b = rng.normal([0, 0.7], [2.2, 0.35], (n, 2)) @ R.T
X = np.vstack([a, b])
pca = PCA(2).fit(X)

fig, ax = plt.subplots(figsize=(5.0, 3.4))
ax.scatter(*a.T, s=8, color=C[0], label="Class A")
ax.scatter(*b.T, s=8, color=C[1], marker="^", label="Class B")
for comp, var, name in zip(
    pca.components_, pca.explained_variance_ratio_, ["PC1", "PC2"], strict=True
):
    v = comp * 3.2 * np.sqrt(var)
    ax.annotate(
        "", xy=v, xytext=(0, 0), arrowprops={"arrowstyle": "-|>", "lw": 1.8, "color": "#1B1E33"}
    )
    ax.text(
        *(v * 1.18 + (np.array([0, 0.35]) if name == "PC2" else 0)),
        f"{name}: {var:.0%} of variance",
        fontsize=9,
        ha="center",
        bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.9},
    )
ax.set_aspect("equal")
ax.set_xlim(-5.5, 5.5)
ax.set_ylim(-3.6, 3.6)
ax.set_xlabel("$x_1$")
ax.set_ylabel("$x_2$")
ax.legend(loc="lower right", fontsize=9)
save(fig, "pca_pitfall")
print(pca.explained_variance_ratio_)
