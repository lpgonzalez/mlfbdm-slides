# SPDX-FileCopyrightText: 2026 Lisardo Prieto González
# SPDX-License-Identifier: MIT
"""Figures for 03.2, preprocessing and pipelines."""

import csv
from pathlib import Path

import numpy as np

from _common import MUTED, RULE, C, plt, save

DATA = Path(__file__).resolve().parents[2] / "datasets"
rng = np.random.default_rng(42)
ACCENT = "#B3470A"  # accent in the theme

# 1. Three scalers on a skewed attribute with outliers: days since the last
# visit in Overfit Gym. Most members came a few days ago, a few have not
# come for months. The shaded box is the middle half of the members (from
# the first to the third quartile).
with open(DATA / "churn" / "churn.csv", encoding="utf-8") as f:
    days = np.array([float(r["days_since_last_visit"]) for r in csv.DictReader(f)])
q1, med, q3 = np.percentile(days, [25, 50, 75])
scaled = {
    "Min-max": (days - days.min()) / (days.max() - days.min()),
    "Standardisation": (days - days.mean()) / days.std(),
    "Robust": (days - med) / (q3 - q1),
}
fig, ax = plt.subplots(figsize=(6.2, 2.4))
jitter = rng.uniform(-0.18, 0.18, days.size)
for row, v in enumerate(scaled.values()):
    y = 2 - row
    lo, hi = np.percentile(v, [25, 75])
    ax.add_patch(plt.Rectangle((lo, y - 0.3), hi - lo, 0.6, color=C[1], alpha=0.35, lw=0))
    ax.scatter(v, y + jitter, s=5, color=C[0], alpha=0.35, lw=0)
    ax.text(hi + 0.25, y + 0.32, f"middle half: {lo:.2f} to {hi:.2f}", fontsize=8,
            color=MUTED, va="center")  # fmt: skip
ax.set_yticks([2, 1, 0], list(scaled))
ax.set_ylim(-0.6, 2.6)
ax.axvline(0, color=MUTED, lw=0.6, ls=":")
ax.set_xlabel("Days since the last visit, after scaling")
fig.tight_layout()
save(fig, "prep_scalers")


# 2. A cyclical attribute: the day of the week. As one number (Monday 0 to
# Sunday 6), Sunday and Monday are as far apart as they can be; on a circle
# (sine and cosine), every pair of consecutive days is equally close.
days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.0, 2.5), gridspec_kw={"width_ratios": (1.5, 1)})
ax.axhline(0, color=MUTED, lw=0.8)
ax.scatter(range(7), np.zeros(7), s=50, color=C[0], zorder=3)
for i, d in enumerate(days):
    ax.text(i, -0.12, f"{d}\n{i}", ha="center", va="top", fontsize=9)
ax.annotate("", (0, 0.18), (6, 0.18), arrowprops={"arrowstyle": "<->", "color": ACCENT, "lw": 1.5})
ax.text(3, 0.24, "Sun to Mon: 6", ha="center", color=ACCENT, fontsize=9)
ax.annotate("", (0, 0.06), (1, 0.06), arrowprops={"arrowstyle": "<->", "color": C[2], "lw": 1.5})
ax.set_xlim(-0.6, 6.6)
ax.set_ylim(-0.5, 0.4)
ax.axis("off")
ax.set_title("One number: 0 to 6", fontsize=10)
t = 2 * np.pi * np.arange(7) / 7
xs, ys = np.sin(t), np.cos(t)
circle = np.linspace(0, 2 * np.pi, 200)
bx.plot(np.sin(circle), np.cos(circle), color=RULE, lw=1)
bx.scatter(xs, ys, s=50, color=C[0], zorder=3)
for x, y, d in zip(xs, ys, days, strict=True):
    bx.text(1.22 * x, 1.22 * y, d, ha="center", va="center", fontsize=9)
bx.plot([xs[6], xs[0]], [ys[6], ys[0]], color=ACCENT, lw=1.8)
bx.plot([xs[0], xs[1]], [ys[0], ys[1]], color=C[2], lw=1.8)
bx.set_aspect("equal")
bx.set_xlim(-1.45, 1.45)
bx.set_ylim(-1.45, 1.45)
bx.set_xlabel("sine", fontsize=8)
bx.set_ylabel("cosine", fontsize=8)
bx.set_xticks([])
bx.set_yticks([])
bx.set_title("Two numbers: a circle", fontsize=10)
fig.tight_layout(w_pad=2)
save(fig, "prep_cyclical")
