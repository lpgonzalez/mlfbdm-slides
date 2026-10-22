# SPDX-FileCopyrightText: 2026 Lisardo Prieto González
# SPDX-License-Identifier: MIT
"""KNN decision boundaries with k=1 and k=15 on a noisy two-class dataset.

Same data (make_moons, random_state=4) as the code snippet and the
cross-validation scores in the template catalogue.
"""

import numpy as np
from matplotlib.colors import ListedColormap
from sklearn.datasets import make_moons
from sklearn.neighbors import KNeighborsClassifier

from _common import MUTED, C, plt, save

X, y = make_moons(n_samples=160, noise=0.33, random_state=4)

# Grid of points covering the plot, to colour each region by its prediction.
xx, yy = np.meshgrid(np.linspace(-1.8, 2.8, 400), np.linspace(-1.4, 1.9, 300))
grid = np.c_[xx.ravel(), yy.ravel()]
region_colours = ListedColormap(["#D7E8F4", "#FBEBCB"])  # pale C[0], pale C[1]

fig, axes = plt.subplots(1, 2, figsize=(6.1, 2.75))
for ax, k in zip(axes, (1, 15), strict=True):
    clf = KNeighborsClassifier(n_neighbors=k).fit(X, y)
    zz = clf.predict(grid).reshape(xx.shape)
    ax.contourf(xx, yy, zz, levels=[-0.5, 0.5, 1.5], cmap=region_colours)
    ax.contour(xx, yy, zz, levels=[0.5], colors=MUTED, linewidths=1)

    # Classes differ in shape as well as colour, for colour-blind readers
    # and for black-and-white printouts.
    for cls, marker in ((0, "o"), (1, "^")):
        ax.scatter(
            X[y == cls, 0],
            X[y == cls, 1],
            s=16,
            c=C[cls],
            marker=marker,
            edgecolors="white",
            linewidths=0.6,
            zorder=3,
            label=f"Class {'AB'[cls]}",
        )

    ax.set_title(f"k = {k}  |  training accuracy {clf.score(X, y):.0%}", fontsize=12)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

axes[0].legend(loc="lower left", handletextpad=0.1, borderaxespad=0.1)
fig.tight_layout(w_pad=2)
save(fig, "knn_k1_vs_k15")
