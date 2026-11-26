# SPDX-FileCopyrightText: 2026 Lisardo Prieto González
# SPDX-License-Identifier: MIT
"""Two features that are useless alone but separate the classes together."""

import numpy as np

from _common import C, plt, save

rng = np.random.default_rng(3)
n = 300
t = rng.normal(0, 1.6, (2, n))
noise = rng.normal(0, 0.25, (2, n))
# Two long, parallel clouds along the diagonal, shifted across it.
a = np.c_[t[0] - 0.45 + noise[0], t[0] + 0.45 + noise[1]]
b = np.c_[t[1] + 0.45 + rng.normal(0, 0.25, n), t[1] - 0.45 + rng.normal(0, 0.25, n)]

fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.0), gridspec_kw={"width_ratios": [1, 1, 1.1]})
bins = np.linspace(-5, 5, 26)
for i, ax in enumerate(axes[:2]):
    ax.hist(a[:, i], bins, color=C[0], alpha=0.6, label="Class A")
    ax.hist(b[:, i], bins, color=C[1], alpha=0.6, label="Class B")
    ax.set_xlabel(f"$x_{i + 1}$ alone")
    ax.set_yticks([])
axes[0].legend(loc="upper left", fontsize=9)
ax = axes[2]
ax.scatter(*a.T, s=8, color=C[0], marker="o")
ax.scatter(*b.T, s=8, color=C[1], marker="^")
ax.plot([-5, 5], [-5, 5], color="#1B1E33", lw=1.2, ls="--")
ax.set_xlabel("$x_1$")
ax.set_ylabel("$x_2$")
ax.set_xlim(-5, 5)
ax.set_ylim(-5, 5)
ax.set_aspect("equal")
ax.set_title("Together", fontsize=10)
save(fig, "fs_interaction")
