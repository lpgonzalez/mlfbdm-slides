# SPDX-FileCopyrightText: 2026 Lisardo Prieto González
# SPDX-License-Identifier: MIT
"""Figures for 05.2, PCA on the course datasets."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from _common import MUTED, C, ds_title, plt, save, stable_signs

warnings.filterwarnings("ignore")
ACCENT = "#B3470A"  # accent in the theme
DATA = Path(__file__).resolve().parents[2] / "datasets"
rng = np.random.default_rng(42)

# 1. Size and rooms of the flats of Gradient Falls, scaled: the two
# principal components (size, and size for the number of rooms).
rents = pd.read_csv(DATA / "rents" / "rents.csv")
Z = StandardScaler().fit_transform(rents[["size_m2", "rooms"]])
pca = PCA().fit(Z)
pca.components_ = stable_signs(pca.components_)
jit = rng.normal(0, 0.04, Z.shape)
fig, ax = plt.subplots(figsize=(4.6, 3.4))
ax.scatter(*(Z + jit).T, s=6, color=C[0], alpha=0.4)
for comp, var, name in zip(pca.components_, pca.explained_variance_ratio_, ("PC1", "PC2"),
                           strict=True):  # fmt: skip
    v = comp * 2.6 * np.sqrt(var)
    ax.annotate("", xy=v, xytext=(0, 0),
                arrowprops={"arrowstyle": "-|>", "lw": 2, "color": ACCENT})  # fmt: skip
    ax.text(*(v * 1.25), f"{name}: {var:.0%}", fontsize=9, ha="center", color=ACCENT,
            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none"})  # fmt: skip
ax.set_aspect("equal")
ax.set_xlabel("Size (scaled)")
ax.set_ylabel("Rooms (scaled)")
ds_title(ax, "Gradient Falls", "800 flats")
fig.tight_layout()
save(fig, "pca_rents")
print("  rents:", pca.explained_variance_ratio_.round(3), pca.components_.round(2).tolist())

# Overfit Gym with the preprocessing of 03.2 (17 columns).
gym = pd.read_csv(DATA / "churn" / "churn.csv")
num = ["age", "tenure_months", "monthly_fee", "visits_per_week", "days_since_last_visit",
       "complaints_3m"]  # fmt: skip
cat = ["contract", "payment", "signup_weekday"]
numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
prep = ColumnTransformer(
    [("num", numeric, num), ("cat", OneHotEncoder(handle_unknown="ignore"), cat)]
)
P = prep.fit_transform(gym)
pg = PCA().fit(P)
evr = pg.explained_variance_ratio_

# 2. Variance explained by each component, and accumulated.
k = np.arange(1, len(evr) + 1)
fig, ax = plt.subplots(figsize=(5.6, 2.8))
ax.bar(k, evr, color=C[0], alpha=0.7, label="Each component")
ax.plot(k, np.cumsum(evr), color=ACCENT, marker="o", ms=3, lw=1.8, label="Accumulated")
ax.axhline(0.95, color=MUTED, lw=0.8, ls=":")
ax.text(1, 0.97, "95%", fontsize=8, color=MUTED)
ax.set_xticks(k)
ax.set_ylim(0, 1.08)
ax.set_xlabel("Component")
ax.set_ylabel("Share of the variance")
ax.legend(fontsize=8, frameon=False, loc="center right")
ds_title(ax, "Overfit Gym", "17 columns after preprocessing")
fig.tight_layout()
save(fig, "pca_gym_variance")
print("  gym:", evr.round(3).tolist(), "95% at", int(np.argmax(np.cumsum(evr) >= 0.95)) + 1)

# 3. The members of Overfit Gym on the first two components, by churn.
T = pg.transform(P)[:, :2]
stay = (gym["churn"] == "no").to_numpy()
fig, ax = plt.subplots(figsize=(4.8, 3.2))
ax.scatter(*T[stay].T, s=6, color=C[0], alpha=0.45, label="Stays")
ax.scatter(*T[~stay].T, s=8, color=C[1], marker="^", alpha=0.7, label="Cancels")
ax.set_xlabel(f"PC1 ({evr[0]:.0%})")
ax.set_ylabel(f"PC2 ({evr[1]:.0%})")
ax.legend(fontsize=8, frameon=False)
ds_title(ax, "Overfit Gym", "1000 members")
fig.tight_layout()
save(fig, "pca_gym_2d")
