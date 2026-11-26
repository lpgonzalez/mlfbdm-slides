# SPDX-FileCopyrightText: 2026 Lisardo Prieto González
# SPDX-License-Identifier: MIT
"""Accuracy of KNN and logistic regression as irrelevant features are added."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from _common import C, plt, save

rng = np.random.default_rng(7)
n = 1000
# Two relevant features: two Gaussian classes, best boundary is a line.
X_rel = np.vstack([rng.normal([0, 0], 1, (n, 2)), rng.normal([2, 2], 1, (n, 2))])
y = np.repeat([0, 1], n)

extra = [0, 2, 5, 10, 20, 50, 100]
scores = {"KNN (k=5)": [], "Logistic regression": []}
for m in extra:
    X = np.hstack([X_rel, rng.normal(0, 1, (2 * n, m))])
    for name, model in [
        ("KNN (k=5)", KNeighborsClassifier(5)),
        ("Logistic regression", LogisticRegression(max_iter=1000)),
    ]:
        pipe = make_pipeline(StandardScaler(), model)
        scores[name].append(cross_val_score(pipe, X, y, cv=5).mean())

fig, ax = plt.subplots(figsize=(5.6, 3.3))
for (name, s), color, marker in zip(scores.items(), C, ["o", "s"], strict=False):
    ax.plot(extra, s, color=color, marker=marker, label=name)
ax.set_xscale("symlog", linthresh=2)
ax.set_xticks(extra, [str(e) for e in extra])
ax.set_xlabel("Irrelevant (random) features added")
ax.set_ylabel("Cross-validated accuracy")
ax.set_ylim(0.6, 0.95)
ax.legend(loc="lower left")
save(fig, "fs_irrelevant")
for k, v in scores.items():
    print(k, [round(x, 3) for x in v])
