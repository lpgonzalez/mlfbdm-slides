# SPDX-FileCopyrightText: 2026 Lisardo Prieto González
# SPDX-License-Identifier: MIT
"""Figures for 03.1, overfitting and hyper-parameter tuning."""

from pathlib import Path

import numpy as np
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from sklearn.model_selection import KFold, cross_validate
from sklearn.tree import DecisionTreeRegressor

from _common import MUTED, C, plt, save

ACCENT = "#B3470A"  # accent in the theme
DATA = Path(__file__).resolve().parents[2] / "datasets"
rng = np.random.default_rng(42)

# 1. Underfitting and overfitting: a noisy parabola fitted with polynomials
# of degree 1, 2 and 15 (made-up data: temperature read with a bad
# thermometer).
x = np.sort(rng.uniform(-3, 3, 18))
y = 0.8 * x**2 + rng.normal(0, 1.0, x.size)
xs = np.linspace(-3, 3, 400)
fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.8), sharey=True)
titles = ("Degree 1: underfitting", "Degree 2: about right", "Degree 15: overfitting")
for ax, degree, title in zip(axes, (1, 2, 15), titles, strict=True):
    coef = np.polynomial.polynomial.Polynomial.fit(x, y, degree)
    ax.plot(xs, 0.8 * xs**2, color=MUTED, lw=1.2, ls="--")
    ax.plot(xs, coef(xs), color=ACCENT, lw=2)
    ax.scatter(x, y, s=18, color=C[0], zorder=3)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_ylim(-3, 10)
axes[0].set_ylabel("y")
fig.tight_layout(w_pad=1.5)
save(fig, "hp_poly_fit")

# 2. Complexity against error: regression trees on Gradient Falls, with the
# zones of underfitting and overfitting marked.
lines = (DATA / "rents" / "rents.csv").read_text(encoding="utf-8").splitlines()
head = lines[0].split(",")
rows = [line.split(",") for line in lines[1:]]
col = {h: [r[i] for r in rows] for i, h in enumerate(head)}
Xr = np.c_[[np.array(col[c], dtype=float) for c in
            ("size_m2", "distance_centre_km", "rooms", "floor", "year_built")]].T  # fmt: skip
Xr = np.c_[Xr, np.array(col["has_lift"]) == "yes"]
yr = np.array(col["rent_eur"], dtype=float)
depths = list(range(1, 16))
train, valid = [], []
for d in depths:
    r = cross_validate(DecisionTreeRegressor(max_depth=d, random_state=42), Xr, yr,
                       cv=KFold(5, shuffle=True, random_state=42),
                       scoring="neg_mean_absolute_error", return_train_score=True)  # fmt: skip
    train.append(-r["train_score"].mean())
    valid.append(-r["test_score"].mean())
best = depths[int(np.argmin(valid))]
low = min(valid)
fig, ax = plt.subplots(figsize=(5.4, 3.2))
ax.axvspan(0.5, best - 1.5, color=C[0], alpha=0.07, lw=0)
ax.axvspan(best + 1.5, 15.5, color=ACCENT, alpha=0.07, lw=0)
ax.plot(depths, train, color=C[1], lw=2, marker="o", ms=3, label="Training data")
ax.plot(depths, valid, color=C[0], lw=2, marker="s", ms=3, label="Validation (new data)")
ax.axhline(low, color=C[0], lw=0.8, ls=":")
ax.axvline(best, color=MUTED, lw=1, ls=":")
ax.scatter([best], [low], s=90, facecolor="none", edgecolor=ACCENT, lw=1.8, zorder=4)
ax.annotate(f"lowest validation error:\n{low:.0f} € at depth {best}", (best, low),
            xytext=(best + 0.6, 235), fontsize=9, color=ACCENT,
            arrowprops={"arrowstyle": "-", "color": ACCENT, "lw": 0.8})  # fmt: skip
ax.text(2.6, 20, "underfitting", ha="center", fontsize=9, color=C[0])
ax.text(12.5, 20, "overfitting", ha="center", fontsize=9, color=ACCENT)
ax.set_xlim(0.5, 15.5)
ax.set_ylim(0, 345)
ax.set_xticks(depths)
ax.set_xlabel("max_depth (model complexity)")
ax.set_ylabel("MAE (€)")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=9, frameon=False)
fig.tight_layout()
save(fig, "hp_complexity")


# 3. Grid search against random search with the same budget (9 tries), when
# only one of the two hyper-parameters matters (after Bergstra and Bengio).
# Hyper-parameter A changes the score; B does not. Top: the score along A;
# each try is projected onto it and the best one found is marked.
def score(a):
    return np.exp(-((a - 0.62) ** 2) / 0.02)


g = np.linspace(0.15, 0.85, 3)
grid = np.array([(a, b) for a in g for b in g])
rand = rng.uniform(0.05, 0.95, (9, 2))
a = np.linspace(0, 1, 300)
fig = plt.figure(figsize=(7.6, 3.0))
outer = fig.add_gridspec(1, 2, wspace=0.18)
for k, (pts, title) in enumerate(((grid, "Grid search"), (rand, "Random search"))):
    gs = outer[k].subgridspec(2, 1, height_ratios=(1.3, 3), hspace=0.08)
    ax = fig.add_subplot(gs[1])
    top = fig.add_subplot(gs[0], sharex=ax)
    xs_tried = np.unique(pts[:, 0].round(3))
    b = xs_tried[np.argmax(score(xs_tried))]
    ax.scatter(pts[:, 0], pts[:, 1], s=40, color=C[0], zorder=3)
    for p in pts:
        ax.plot([p[0], p[0]], [p[1], 1], color=C[0], lw=0.6, alpha=0.35)
    top.plot(a, score(a), color=C[2], lw=2)
    top.vlines(xs_tried, 0, score(xs_tried), color=C[0], lw=0.6, alpha=0.35)
    top.scatter(xs_tried, score(xs_tried), s=22, color=C[0], zorder=3)
    top.scatter([b], [score(b)], s=130, marker="*", color=ACCENT, zorder=4)
    top.text(0.02, 0.95, f"best found: {score(b):.0%}", fontsize=8, color=ACCENT,
             va="top", transform=top.transAxes)  # fmt: skip
    for axis in (ax, top):
        axis.set_xticks([])
        axis.set_yticks([])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    top.set_ylim(0, 1.15)
    top.set_ylabel("Score", fontsize=8)
    ax.set_xlabel("Hyper-parameter A (changes the score)")
    ax.set_ylabel("Hyper-parameter B (no effect)")
    top.set_title(f"{title}: {len(xs_tried)} values of A")
save(fig, "hp_grid_vs_random")


# 4. Bayesian optimisation in one dimension, step by step (one figure per
# step, shown one after another in class). Top: the true score (unknown),
# the values tried, the surrogate model and its uncertainty. Bottom: the
# acquisition function (expected improvement), whose peak is the next try.
def objective(v):
    return 0.80 + 0.03 * np.sin(1.4 * v) - 0.006 * (v - 2.2) ** 2


vs = np.linspace(0, 5, 400)
tried = [0.5, 2.6, 4.5]
for frame in range(1, 5):
    t = np.array(tried)
    gp = GaussianProcessRegressor(ConstantKernel(1.0) * RBF(0.9), alpha=1e-6,
                                  normalize_y=True, optimizer=None)  # fmt: skip
    gp.fit(t.reshape(-1, 1), objective(t))
    mu, sd = gp.predict(vs.reshape(-1, 1), return_std=True)
    best_y = objective(t).max()
    z = (mu - best_y) / np.maximum(sd, 1e-9)
    ei = (mu - best_y) * norm.cdf(z) + sd * norm.pdf(z)
    nxt = vs[int(np.argmax(ei))]
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(4.6, 3.4), sharex=True,
                                 gridspec_kw={"height_ratios": (2.4, 1)})  # fmt: skip
    ax.plot(vs, objective(vs), color=MUTED, lw=1.2, ls="--", label="True score (unknown)")
    ax.fill_between(vs, mu - 2 * sd, mu + 2 * sd, color=C[0], alpha=0.15, lw=0)
    ax.plot(vs, mu, color=C[0], lw=2, label="Surrogate model")
    ax.scatter(t, objective(t), s=40, color=C[0], zorder=3, label="Tried so far")
    if frame > 1:
        ax.scatter(t[-1:], objective(t[-1:]), s=90, facecolor="none", edgecolor=ACCENT,
                   lw=1.8, zorder=4, label="Last try")  # fmt: skip
    ax.axvline(nxt, color=ACCENT, lw=1.5)
    ax.set_ylim(0.70, 0.86)
    ax.set_yticks([])
    ax.set_ylabel("Validation score")
    ax.set_title(f"Step {frame}: {len(t)} values tried", fontsize=9)
    ax.legend(loc="lower center", fontsize=7.5, ncol=2, frameon=False)
    bx.fill_between(vs, 0, ei, color=ACCENT, alpha=0.25, lw=0)
    bx.plot(vs, ei, color=ACCENT, lw=1.2)
    bx.axvline(nxt, color=ACCENT, lw=1.5)
    bx.text(nxt + 0.08, ei.max() * 0.95, "try next", color=ACCENT, fontsize=8)
    bx.set_yticks([])
    bx.set_ylim(0, ei.max() * 1.25)
    bx.set_ylabel("Promise", fontsize=8)
    bx.set_xlabel("Hyper-parameter value")
    fig.tight_layout(h_pad=0.4)
    save(fig, f"hp_bayes_{frame}")
    print(f"  step {frame}: next {nxt:.2f}")
    tried.append(nxt)
