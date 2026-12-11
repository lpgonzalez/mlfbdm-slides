# SPDX-FileCopyrightText: 2026 Lisardo Prieto González
# SPDX-License-Identifier: MIT
"""Figures for 06, clustering, on the habits of the Overfit Gym members."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import Circle
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_moons
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from _common import MUTED, C, ds_title, plt, save

warnings.filterwarnings("ignore")
DATA = Path(__file__).resolve().parents[2] / "datasets"
INK = "#1B1E33"

habits = pd.read_csv(DATA / "habits" / "habits.csv")
X = habits.drop(columns=["member_id", "cancelled"])
Z = StandardScaler().fit_transform(X)
km = KMeans(4, n_init=10, random_state=42).fit(Z)
# Segment names, given after reading the profiles; the order of the labels
# is the one KMeans gives with random_state=42.
NAMES = ["Weekend casuals", "Early birds", "Evening classes", "Students"]
COLS = [C[1], C[0], C[2], C[3]]

# 1. K-means step by step on two attributes: arrival hour and session
# minutes (scaled for the algorithm, drawn in their own units).
two = X[["arrival_hour", "session_minutes"]].to_numpy()
sc = StandardScaler().fit(two)
T = sc.transform(two)
# Four members as starting centres, chosen at random (seed 1): two of them
# fall among the students and none among the weekend casuals.
centres = T[np.random.default_rng(1).choice(len(T), 4, replace=False)]
frames = []
previous = None
for _ in range(50):
    lab = np.argmin(((T[:, None, :] - centres[None]) ** 2).sum(-1), axis=1)
    new = np.array([T[lab == k].mean(0) for k in range(4)])
    frames.append((centres.copy(), lab, new))
    if previous is not None and (lab == previous).all():
        break  # no member changed cluster: done
    previous, centres = lab, new
print(f"  k-means on two attributes: {len(frames)} rounds")


def frame(name, cents, lab=None, moved=None, title=""):
    fig, ax = plt.subplots(figsize=(4.8, 3.3))
    if lab is None:
        ax.scatter(*two.T, s=8, color=MUTED, alpha=0.5)
    else:
        for k in range(4):
            ax.scatter(*two[lab == k].T, s=8, color=C[k], alpha=0.55)
    cu = sc.inverse_transform(cents)
    ax.scatter(
        *cu.T, s=170, marker="X", color=[C[k] for k in range(4)], edgecolor=INK, lw=1.2, zorder=3
    )
    if moved is not None:
        mu = sc.inverse_transform(moved)
        for a, b in zip(cu, mu, strict=True):
            ax.annotate("", b, a, arrowprops=dict(arrowstyle="->", color=INK, lw=1.4), zorder=4)
    ax.set_xlabel("Arrival hour")
    ax.set_ylabel("Session (minutes)")
    ax.set_ylim(15, 275)
    ds_title(ax, "Overfit Gym", title)
    save(fig, name)


c0, l0, n0 = frames[0]
frame("clu_kmeans_1", c0, title="1. Four starting centres")
frame("clu_kmeans_2", c0, l0, title="2. Each member to its nearest")
frame("clu_kmeans_3", c0, l0, n0, title="3. Centres move to the mean")
cf, lf, _ = frames[-1]
frame("clu_kmeans_4", cf, lf, title=f"4. Repeat: stable after {len(frames)} rounds")

# 2. Choosing k: inertia (elbow) and silhouette.
ks = range(1, 11)
inertia = [KMeans(k, n_init=10, random_state=42).fit(Z).inertia_ for k in ks]
sil = [silhouette_score(Z, KMeans(k, n_init=10, random_state=42).fit_predict(Z)) for k in ks[1:]]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.0, 2.9))
a1.plot(ks, inertia, "o-", color=C[0])
a1.plot(4, inertia[3], "o", ms=12, mfc="none", mec=C[5], mew=2)
a1.set_xlabel("Number of clusters k")
a1.set_ylabel("Inertia")
ds_title(a1, "Overfit Gym", "the elbow")
a2.plot(list(ks[1:]), sil, "o-", color=C[2])
a2.plot(4, sil[2], "o", ms=12, mfc="none", mec=C[5], mew=2)
a2.set_xlabel("Number of clusters k")
a2.set_ylabel("Mean silhouette")
ds_title(a2, "Overfit Gym", "the silhouette")
for a in (a1, a2):
    a.set_xticks(list(ks))
save(fig, "clu_choose_k")

# 3. The clusters seen through PCA (two components): the app, with real
# segments, and the churn data, where k-means only slices one cloud.
churn = pd.read_csv(DATA / "churn" / "churn.csv")
num = [
    "age",
    "tenure_months",
    "monthly_fee",
    "visits_per_week",
    "days_since_last_visit",
    "complaints_3m",
]
Zc = StandardScaler().fit_transform(churn[num].fillna(churn[num].median()))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.0, 3.0))
pca = PCA(2).fit(Z)
P = pca.transform(Z)
for k in range(4):
    a1.scatter(*P[km.labels_ == k].T, s=7, color=COLS[k], alpha=0.6, label=NAMES[k])
a1.scatter(
    *pca.transform(km.cluster_centers_).T,
    s=120,
    marker="X",
    color=COLS,
    edgecolor=INK,
    lw=1.2,
    zorder=3,
)
ev = pca.explained_variance_ratio_
a1.set_xlabel(f"PC1 ({ev[0]:.0%}): more visits, fewer weekends")
a1.set_ylabel(f"PC2 ({ev[1]:.0%}): later, more classes")
a1.legend(loc="upper left", fontsize=7, ncols=2, handletextpad=0.1, columnspacing=0.6)
ds_title(a1, "Overfit Gym app", "silhouette 0.51")
pc = PCA(2).fit(Zc)
lc = KMeans(4, n_init=10, random_state=42).fit_predict(Zc)
Pc = pc.transform(Zc)
for k in range(4):
    a2.scatter(*Pc[lc == k].T, s=7, color=C[k], alpha=0.6)
evc = pc.explained_variance_ratio_
a2.set_xlabel(f"PC1 ({evc[0]:.0%})")
a2.set_ylabel(f"PC2 ({evc[1]:.0%})")
ds_title(a2, "Overfit Gym churn", "silhouette 0.15")
save(fig, "clu_pca")
print(f"  PCA: {ev[0]:.0%} + {ev[1]:.0%}; churn {evc[0]:.0%} + {evc[1]:.0%}")

# 4. Two moons: k-means cuts them in half, DBSCAN follows them.
M, _ = make_moons(400, noise=0.07, random_state=42)
for name, lab, title in [
    ("clu_moons_kmeans", KMeans(2, n_init=10, random_state=42).fit_predict(M), "k-means, k = 2"),
    ("clu_moons_dbscan", DBSCAN(eps=0.2, min_samples=5).fit_predict(M), "DBSCAN"),
]:
    fig, ax = plt.subplots(figsize=(3.8, 2.6))
    for k in sorted(set(lab)):
        col = MUTED if k == -1 else C[k]
        ax.scatter(*M[lab == k].T, s=9, color=col, alpha=0.7)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title)
    save(fig, name)

# 5. Dendrogram (Ward), the last 30 merges, cut at four clusters.
L = linkage(Z, method="ward")
cut = (L[-4, 2] + L[-3, 2]) / 2
fig, ax = plt.subplots(figsize=(6.4, 3.0))
dendrogram(
    L,
    truncate_mode="lastp",
    p=30,
    color_threshold=cut,
    above_threshold_color=MUTED,
    no_labels=True,
    ax=ax,
)
ax.axhline(cut, color=C[5], ls="--", lw=1.4)
ax.text(ax.get_xlim()[1] * 0.99, cut * 1.04, "cut: 4 clusters", ha="right", fontsize=9, color=C[5])
ax.set_ylabel("Distance when merged")
ax.set_xlabel("Groups of members (the last 30 merges)")
ds_title(ax, "Overfit Gym", "Ward linkage")
save(fig, "clu_dendrogram")

# 6. DBSCAN's three kinds of point, on a few made-up points.
pts = np.array(
    [[0, 0], [0.5, 0.3], [-0.4, 0.4], [0.2, -0.5], [-0.3, -0.35], [0.9, 0.9], [2.4, 0.6]]
)
eps = 0.75
fig, ax = plt.subplots(figsize=(4.4, 2.8))
for p, kind in zip(pts, ["core"] * 5 + ["border", "noise"], strict=True):
    if kind == "core" and (p == pts[0]).all() or kind == "border":
        ax.add_patch(
            Circle(p, eps, fill=False, ls="--", color=C[0] if kind == "core" else C[1], lw=1.2)
        )
col = {"core": C[0], "border": C[1], "noise": MUTED}
for p, kind in zip(pts, ["core"] * 5 + ["border", "noise"], strict=True):
    ax.scatter(*p, s=60, color=col[kind], marker="x" if kind == "noise" else "o", zorder=3)
ax.annotate(
    "core: at least min_samples\nneighbours within eps",
    pts[0],
    (-1.9, 1.15),
    fontsize=8,
    arrowprops=dict(arrowstyle="-", color=MUTED),
)
ax.annotate(
    "border: near a core point,\nbut few neighbours",
    pts[5],
    (1.2, 1.55),
    fontsize=8,
    arrowprops=dict(arrowstyle="-", color=MUTED),
)
ax.annotate(
    "noise: alone", pts[6], (2.0, -0.5), fontsize=8, arrowprops=dict(arrowstyle="-", color=MUTED)
)
ax.set_xlim(-2.0, 3.2)
ax.set_ylim(-1.0, 2.0)
ax.set_aspect("equal")
ax.set_xticks([])
ax.set_yticks([])
save(fig, "clu_dbscan_idea")
