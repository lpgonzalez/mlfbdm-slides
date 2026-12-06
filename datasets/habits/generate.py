# SPDX-FileCopyrightText: 2026 Lisardo Prieto González
# SPDX-License-Identifier: MIT
"""Members of Overfit Gym and how they use it, from the gym's app.

Synthetic data for the clustering topic: the members come from four
segments that are not written anywhere in the file, plus a few odd ones.
Each effect is there on purpose (see README.md).
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from _common import rng, write_csv  # noqa: E402

r = rng()

# (size, age, arrival hour, session minutes, visits per week, share of
# classes, share of weekend visits, probability of cancelling): mean and
# spread of each. The segments are hidden: only the habits are written.
SEGMENTS = [
    # Early birds: weights before work, many visits, rarely cancel.
    (170, (38, 8), (6.8, 0.6), (55, 10), (4.2, 0.8), (0.10, 0.07), (0.10, 0.07), 0.08),
    # Evening classes: after work, group classes.
    (180, (34, 9), (19.0, 0.8), (60, 9), (3.0, 0.7), (0.80, 0.10), (0.15, 0.08), 0.12),
    # Weekend casuals: few, long visits, mostly on weekends.
    (140, (42, 11), (11.0, 1.4), (75, 15), (1.2, 0.4), (0.30, 0.15), (0.80, 0.10), 0.35),
    # Students: long sessions at midday.
    (100, (21, 2.5), (15.0, 1.2), (90, 15), (3.5, 0.9), (0.20, 0.10), (0.30, 0.12), 0.20),
]


def draw(n, spec):
    (mean, sd) = spec
    return r.normal(mean, sd, n)


cols = {k: [] for k in ["age", "hour", "minutes", "visits", "classes", "weekend", "cancelled"]}
for n, age, hour, minutes, visits, classes, weekend, p in SEGMENTS:
    cols["age"].append(draw(n, age))
    cols["hour"].append(draw(n, hour))
    cols["minutes"].append(draw(n, minutes))
    cols["visits"].append(draw(n, visits))
    cols["classes"].append(draw(n, classes))
    cols["weekend"].append(draw(n, weekend))
    cols["cancelled"].append(r.random(n) < p)

# Ten odd members, far from every segment: night owls who come at 2 or 3 in
# the morning, and a few who stay for hours. For outliers and DBSCAN noise.
n = 10
cols["age"].append(r.normal(35, 10, n))
cols["hour"].append(np.r_[r.uniform(1.5, 3.5, 5), r.uniform(9, 20, 5)])
cols["minutes"].append(np.r_[r.uniform(40, 80, 5), r.uniform(200, 260, 5)])
cols["visits"].append(r.uniform(1, 6, n))
cols["classes"].append(r.uniform(0, 1, n))
cols["weekend"].append(r.uniform(0, 1, n))
cols["cancelled"].append(r.random(n) < 0.3)

data = {k: np.concatenate(v) for k, v in cols.items()}
order = r.permutation(len(data["age"]))  # mix the segments
data = {k: v[order] for k, v in data.items()}

age = np.clip(np.round(data["age"]), 16, 75).astype(int)
hour = np.clip(data["hour"], 0, 23.5).round(1)
minutes = np.clip(np.round(data["minutes"]), 20, 300).astype(int)
visits = np.clip(data["visits"], 0.3, 7).round(1)
classes = np.clip(data["classes"], 0, 1).round(2)
weekend = np.clip(data["weekend"], 0, 1).round(2)
cancelled = np.where(data["cancelled"], "yes", "no")

header = ["member_id", "age", "arrival_hour", "session_minutes", "visits_per_week",
          "class_share", "weekend_share", "cancelled"]  # fmt: skip
rows = [
    [f"U{i + 1:03d}", age[i], f"{hour[i]:.1f}", minutes[i], f"{visits[i]:.1f}",
     f"{classes[i]:.2f}", f"{weekend[i]:.2f}", cancelled[i]]
    for i in range(len(age))
]  # fmt: skip
write_csv(HERE / "habits.csv", header, rows)
