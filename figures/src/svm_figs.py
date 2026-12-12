# SPDX-FileCopyrightText: 2026 Lisardo Prieto González
# SPDX-License-Identifier: MIT
"""Figures for 04.1, support vector machines (made-up 2-D data)."""

import numpy as np
from sklearn.datasets import make_circles, make_moons
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC, SVR

from _common import MUTED, C, plt, save

ACCENT = "#B3470A"  # accent in the theme
rng = np.random.default_rng(42)


def scatter(ax, X, y, s=28):
    ax.scatter(*X[y == 0].T, s=s, color=C[0], marker="o", zorder=3)
    ax.scatter(*X[y == 1].T, s=s, color=C[1], marker="s", zorder=3)


def bare(ax, xlim=(-3, 3), ylim=(-3, 3)):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")


def svm_lines(ax, model, xlim=(-3, 3), ylim=(-3, 3), margins=True):
    """Boundary (solid) and margins (dashed) of a fitted SVC, by contour."""
    xx, yy = np.meshgrid(np.linspace(*xlim, 300), np.linspace(*ylim, 300))
    zz = model.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    levels, styles = ([-1, 0, 1], ["--", "-", "--"]) if margins else ([0], ["-"])
    ax.contour(xx, yy, zz, levels=levels, colors=MUTED, linestyles=styles, linewidths=1.3)
    return xx, yy, zz


# Two separable groups.
X = np.vstack([rng.normal((-1.2, -0.9), 0.55, (20, 2)), rng.normal((1.2, 1.0), 0.55, (20, 2))])
y = np.repeat([0, 1], 20)

# 1. Many lines separate the two groups: which one?
fig, ax = plt.subplots(figsize=(3.6, 3.2))
scatter(ax, X, y)
xs = np.linspace(-3, 3, 10)
for slope, icpt, col in ((-1.0, 0.0, C[2]), (-0.25, 0.1, C[3]), (-3.0, 0.3, C[4])):
    ax.plot(xs, slope * xs + icpt, color=col, lw=1.8)
bare(ax)
fig.tight_layout()
save(fig, "svm_which_line")

# 2. The maximum margin line, its margins and the support vectors.
model = SVC(kernel="linear", C=1e6).fit(X, y)
fig, ax = plt.subplots(figsize=(3.6, 3.2))
scatter(ax, X, y)
svm_lines(ax, model)
sv = model.support_vectors_
ax.scatter(*sv.T, s=130, facecolor="none", edgecolor=ACCENT, lw=1.8, zorder=4)
bare(ax)
fig.tight_layout()
save(fig, "svm_margin")

# 3. Soft margin: overlapping groups with a small and a large C.
Xo = np.vstack([rng.normal((-0.8, -0.6), 0.8, (40, 2)), rng.normal((0.8, 0.7), 0.8, (40, 2))])
yo = np.repeat([0, 1], 40)
fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2))
for ax, c in zip(axes, (0.01, 100), strict=True):
    m = SVC(kernel="linear", C=c).fit(Xo, yo)
    scatter(ax, Xo, yo, s=20)
    svm_lines(ax, m)
    ax.scatter(*m.support_vectors_.T, s=80, facecolor="none", edgecolor=ACCENT, lw=1.2, zorder=4)
    errors = int((m.predict(Xo) != yo).sum())
    ax.set_title(f"C = {c:g}: {len(m.support_)} support vectors, {errors} errors", fontsize=9)
    bare(ax)
fig.tight_layout(w_pad=2)
save(fig, "svm_soft_margin")

# 4. The kernel idea: a circle in (x1, x2) is a straight line in (x1², x2²).
Xc, yc = make_circles(120, noise=0.08, factor=0.45, random_state=42)
Xc = Xc * 2
fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2))
scatter(axes[0], Xc, yc, s=18)
t = np.linspace(0, 2 * np.pi, 200)
r = np.sqrt(2.0)
axes[0].plot(r * np.cos(t), r * np.sin(t), color=MUTED, lw=1.3)
bare(axes[0], (-2.6, 2.6), (-2.6, 2.6))
axes[0].set_title("Original space: no straight line works", fontsize=9)
V = Xc**2
scatter(axes[1], V, yc, s=18)
v = np.linspace(0, 6, 10)
axes[1].plot(v, 2 * r**2 / 2 - v, color=MUTED, lw=1.3)
axes[1].set_xlim(-0.2, 4.6)
axes[1].set_ylim(-0.2, 4.6)
axes[1].set_xticks([])
axes[1].set_yticks([])
axes[1].set_xlabel("$v_1 = x_1^2$")
axes[1].set_ylabel("$v_2 = x_2^2$")
axes[1].set_title("Transformed space: a straight line", fontsize=9)
fig.tight_layout(w_pad=2)
save(fig, "svm_kernel_trick")

# 5. The RBF kernel: similarity against distance, for three values of gamma.
d = np.linspace(0, 4, 300)
fig, ax = plt.subplots(figsize=(4.4, 2.8))
for g, col in ((0.1, C[0]), (1, C[2]), (10, C[1])):
    ax.plot(d, np.exp(-g * d**2), color=col, lw=2, label=rf"$\gamma$ = {g:g}")
ax.set_xlabel("Distance between the two instances")
ax.set_ylabel("Similarity $K$")
ax.set_ylim(0, 1.05)
ax.legend(fontsize=8, frameon=False)
fig.tight_layout()
save(fig, "svm_rbf_kernel")

# 6. C and gamma together: an RBF SVM on two interleaved moons, trained on
# half of the points; accuracy on that half (train) and on the other half
# (test) in each title.
Xm, ym = make_moons(300, noise=0.35, random_state=5)
Xtr, Xte, ytr, yte = train_test_split(Xm, ym, test_size=0.5, random_state=5)
lim = ((-1.8, 2.8), (-1.4, 1.9))
fig, axes = plt.subplots(3, 3, figsize=(6.4, 4.6), sharex=True, sharey=True)
for i, c in enumerate((0.1, 1, 100)):
    for j, g in enumerate((0.1, 1, 10)):
        ax = axes[i, j]
        m = SVC(C=c, gamma=g).fit(Xtr, ytr)
        xx, yy, zz = svm_lines(ax, m, *lim, margins=False)
        ax.contourf(xx, yy, zz > 0, levels=1, colors=[C[0], C[1]], alpha=0.12)
        scatter(ax, Xtr, ytr, s=6)
        ax.set_xlim(*lim[0])
        ax.set_ylim(*lim[1])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(
            f"train {m.score(Xtr, ytr):.0%}, test {m.score(Xte, yte):.0%}", fontsize=10, pad=2
        )
        if j == 0:
            ax.set_ylabel(f"C = {c:g}", fontsize=11)
        if i == 2:
            ax.set_xlabel(rf"$\gamma$ = {g:g}", fontsize=11)
fig.tight_layout(h_pad=0.6, w_pad=0.4)
save(fig, "svm_c_gamma")

# 7. Support vector regression: the epsilon tube. Points inside cost
# nothing; only those outside (or on the edge) become support vectors.
xr = np.sort(rng.uniform(0, 6, 40))
yr = np.sin(xr) + rng.normal(0, 0.25, xr.size)
eps = 0.3
m = SVR(C=10, epsilon=eps, gamma=0.5).fit(xr.reshape(-1, 1), yr)
xs = np.linspace(0, 6, 300)
ps = m.predict(xs.reshape(-1, 1))
# The support vectors, as the model gives them: points outside the tube or
# on its edge. Guessing them from the distance to the tube would leave the
# points right on the edge to the last decimal, which changes by system.
out = np.isin(np.arange(xr.size), m.support_)
fig, ax = plt.subplots(figsize=(5.2, 2.8))
ax.fill_between(xs, ps - eps, ps + eps, color=C[0], alpha=0.12, lw=0)
ax.plot(xs, ps, color=C[0], lw=2)
ax.plot(xs, ps + eps, color=C[0], lw=0.8, ls="--")
ax.plot(xs, ps - eps, color=C[0], lw=0.8, ls="--")
ax.scatter(xr[~out], yr[~out], s=18, color=MUTED, zorder=3)
ax.scatter(xr[out], yr[out], s=26, color=ACCENT, zorder=3)
ax.annotate("", (5.55, ps[-25] + eps), (5.55, ps[-25] - eps),
            arrowprops={"arrowstyle": "<->", "color": MUTED})  # fmt: skip
ax.text(5.65, ps[-25], r"2$\varepsilon$", va="center", fontsize=9, color=MUTED)
ax.set_xticks([])
ax.set_yticks([])
ax.set_xlabel("$x$")
ax.set_ylabel("$y$")
fig.tight_layout()
save(fig, "svm_svr_tube")
print(f"  support vectors: margin {len(model.support_)}, svr {int(out.sum())} outside")


# 8. What the optimisation looks for: three lines that separate the same
# two groups, each with its own margin (twice the distance to the closest
# point). The SVM keeps the widest.
def line_margin(w, b):
    dist = np.abs(X @ w + b) / np.linalg.norm(w)
    return dist.min()


cands = [
    ("Line A", np.array([0.25, 1.0]), -0.1),
    ("Line B", np.array([3.0, 1.0]), -0.3),
    ("SVM", model.coef_[0], model.intercept_[0]),
]
fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.9))
xs = np.linspace(-3, 3, 50)
for ax, (name, w, b) in zip(axes, cands, strict=True):
    m = line_margin(w, b)
    scatter(ax, X, y, s=16)
    xx, yy = np.meshgrid(np.linspace(-3, 3, 300), np.linspace(-3, 3, 300))
    zz = (w[0] * xx + w[1] * yy + b) / np.linalg.norm(w)
    ax.contourf(xx, yy, np.abs(zz) < m, levels=[0.5, 1.5], colors=[C[2]], alpha=0.18)
    ax.contour(xx, yy, zz, levels=[0], colors=MUTED, linewidths=1.5)
    col = ACCENT if name == "SVM" else MUTED
    ax.set_title(f"{name}: margin {2 * m:.2f}", fontsize=10, color=col)
    bare(ax)
fig.tight_layout(w_pad=1.5)
save(fig, "svm_margin_search")

# 9. The kernel idea in one dimension: orange in the middle, blue at both
# ends. No single threshold on x separates them; adding x² as a second
# coordinate, a horizontal line does.
x1 = np.concatenate([rng.uniform(-3, -1.6, 8), rng.uniform(-1, 1, 10), rng.uniform(1.6, 3, 8)])
y1 = np.array([0] * 8 + [1] * 10 + [0] * 8)
fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8), gridspec_kw={"width_ratios": (1, 1)})
ax = axes[0]
ax.axhline(0, color=MUTED, lw=0.8)
ax.scatter(x1[y1 == 0], np.zeros((y1 == 0).sum()), s=34, color=C[0], zorder=3)
ax.scatter(x1[y1 == 1], np.zeros((y1 == 1).sum()), s=34, color=C[1], marker="s", zorder=3)
ax.set_yticks([])
ax.set_ylim(-1, 1)
ax.set_xlabel("$x$")
ax.set_title("One attribute: no threshold works", fontsize=10)
ax = axes[1]
ax.scatter(x1[y1 == 0], x1[y1 == 0] ** 2, s=34, color=C[0], zorder=3)
ax.scatter(x1[y1 == 1], x1[y1 == 1] ** 2, s=34, color=C[1], marker="s", zorder=3)
ax.axhline(1.7, color=MUTED, lw=1.5)
ax.set_xlabel("$x$")
ax.set_ylabel("$x^2$")
ax.set_title("Add $x^2$: a straight line works", fontsize=10)
fig.tight_layout(w_pad=2)
save(fig, "svm_lift_1d")

# 10. An RBF SVM in one dimension: each support vector adds a bump (up for
# one class, down for the other); the sum decides the class.
m1 = SVC(C=10, gamma=1.0).fit(x1.reshape(-1, 1), y1)
xs = np.linspace(-3.4, 3.4, 400)
fig, ax = plt.subplots(figsize=(7.4, 3.0))
coef = m1.dual_coef_[0]
for c, sv in zip(coef, m1.support_vectors_[:, 0], strict=True):
    ax.plot(xs, c * np.exp(-1.0 * (xs - sv) ** 2), color=C[1] if c > 0 else C[0], lw=0.9, ls="--")
total = m1.decision_function(xs.reshape(-1, 1))
ax.plot(xs, total, color=MUTED, lw=2.2, label="Sum + b: the decision function")
ax.axhline(0, color=MUTED, lw=0.6)
ax.fill_between(xs, -3.2, 3.2, where=total > 0, color=C[1], alpha=0.10, lw=0)
ax.fill_between(xs, -3.2, 3.2, where=total <= 0, color=C[0], alpha=0.06, lw=0)
ax.scatter(x1[y1 == 0], np.full((y1 == 0).sum(), -2.9), s=26, color=C[0], zorder=3)
ax.scatter(x1[y1 == 1], np.full((y1 == 1).sum(), -2.9), s=26, color=C[1], marker="s", zorder=3)
ax.scatter(m1.support_vectors_[:, 0], np.full(len(m1.support_), -2.9), s=110, facecolor="none",
           edgecolor=ACCENT, lw=1.6, zorder=4)  # fmt: skip
ax.set_ylim(-3.2, 3.2)
ax.set_yticks([0])
ax.set_xlabel("$x$")
ax.legend(loc="upper right", fontsize=8, frameon=False)
fig.tight_layout()
save(fig, "svm_rbf_bumps")
print(f"  rbf bumps: {len(m1.support_)} support vectors")
for name, w, b in cands:
    print(f"  {name}: margin {2 * line_margin(w, b):.2f}")

# 11. Back in the original space: the line x² = 1.7 of figure 9 is two
# thresholds, x = -1.3 and x = 1.3. Nothing is undone; the decision is
# simply evaluated at each original x.
t = np.sqrt(1.7)
fig, ax = plt.subplots(figsize=(6.4, 1.5))
ax.axvspan(-3.4, -t, color=C[0], alpha=0.10, lw=0)
ax.axvspan(-t, t, color=C[1], alpha=0.15, lw=0)
ax.axvspan(t, 3.4, color=C[0], alpha=0.10, lw=0)
for v in (-t, t):
    ax.axvline(v, color=MUTED, lw=1.5)
    ax.text(v + (0.08 if v > 0 else -0.08), 0.7, f"x = {v:.1f}".replace("-", "\u2212"),
            ha="left" if v > 0 else "right", fontsize=9, color=MUTED)  # fmt: skip
ax.axhline(0, color=MUTED, lw=0.8)
ax.scatter(x1[y1 == 0], np.zeros((y1 == 0).sum()), s=34, color=C[0], zorder=3)
ax.scatter(x1[y1 == 1], np.zeros((y1 == 1).sum()), s=34, color=C[1], marker="s", zorder=3)
ax.set_xlim(-3.4, 3.4)
ax.set_ylim(-0.6, 1.1)
ax.set_yticks([])
ax.set_xlabel("$x$")
fig.tight_layout()
save(fig, "svm_back_1d")
