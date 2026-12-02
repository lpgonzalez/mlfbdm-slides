# SPDX-FileCopyrightText: 2026 Lisardo Prieto González
# SPDX-License-Identifier: MIT
"""Impurity of a two-class node as a function of the proportion p."""

import numpy as np

from _common import RULE, C, plt, save

# Avoid exactly 0 and 1, where log2 is undefined.
p = np.linspace(1e-6, 1 - 1e-6, 400)
entropy = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
gini = 1 - p**2 - (1 - p) ** 2
error = 1 - np.maximum(p, 1 - p)

fig, ax = plt.subplots(figsize=(4.7, 3.0))
ax.axvline(0.5, color=RULE, lw=1, zorder=0)
ax.plot(p, entropy, color=C[0], label="Entropy")
ax.plot(p, gini, color=C[1], label="Gini")
ax.plot(p, error, color=C[2], label="Misclassification")

# Legend in one row above the plot, where it cannot cover any curve.
ax.legend(
    loc="lower center",
    bbox_to_anchor=(0.5, 1.0),
    ncol=3,
    handlelength=1.2,
    columnspacing=1.2,
    borderaxespad=0.2,
)
ax.set_xlabel("Proportion of positive instances, p")
ax.set_ylabel("Impurity")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.08)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
ax.set_yticks([0, 0.5, 1])
save(fig, "impurity_measures")
