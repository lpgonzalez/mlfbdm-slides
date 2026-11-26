# SPDX-FileCopyrightText: 2026 Lisardo Prieto González
# SPDX-License-Identifier: MIT
"""Predicted probabilities of each class and where a threshold cuts them."""

import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from _common import MUTED, C, plt, save

X, y = make_classification(
    n_samples=6000, n_features=8, n_informative=4, weights=[0.95], class_sep=0.9, random_state=2
)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, test_size=0.3, random_state=2)
proba = LogisticRegression(max_iter=1000).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]

bins = np.linspace(0, 1, 41)
fig, ax = plt.subplots(figsize=(6.4, 3.2))
ax.hist(proba[y_te == 0], bins, density=True, color=MUTED, alpha=0.45, label="Negatives (95%)")
ax.hist(proba[y_te == 1], bins, density=True, color=C[0], alpha=0.65, label="Positives (5%)")
for t, ls, txt in [(0.5, "-", "default 0.5"), (0.12, "--", "lower threshold 0.12")]:
    ax.axvline(t, color="#1B1E33", lw=1.4, ls=ls)
    ax.text(t + 0.01, ax.get_ylim()[1] * 0.85, txt, fontsize=9)
ax.set_xlabel("Probability of being positive predicted by the model")
ax.set_ylabel("Share of each class")
ax.set_yticks([])
ax.legend(loc="center right")
save(fig, "imb_threshold")
for t in (0.5, 0.12):
    tpr = (proba[y_te == 1] >= t).mean()
    tnr = (proba[y_te == 0] < t).mean()
    print(f"t={t}: TPR={tpr:.2f} TNR={tnr:.2f} BAC={(tpr + tnr) / 2:.2f}")
