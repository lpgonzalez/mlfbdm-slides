# SPDX-FileCopyrightText: 2026 Lisardo Prieto González
# SPDX-License-Identifier: MIT
"""Flats to rent in Gradient Falls, where prices fall away from the centre.

Synthetic data. Each effect below is there on purpose, for a topic of the
course (see README.md).
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from _common import rng, write_csv  # noqa: E402

N = 800
# District, share of the flats, distance to the centre (km) and building years.
DISTRICTS = [
    ("Old Town", 0.15, (0.1, 1.5), (1880, 1960)),
    ("Kernel Park", 0.25, (1.0, 4.0), (1950, 2000)),
    ("Sigmoid Hills", 0.25, (3.0, 7.0), (1965, 2015)),
    ("Random Forest", 0.20, (5.0, 10.0), (1985, 2024)),
    ("Bias Bay", 0.15, (7.0, 14.0), (1970, 2024)),
]

r = rng()
which = r.choice(len(DISTRICTS), N, p=[d[1] for d in DISTRICTS])
district = np.array([DISTRICTS[i][0] for i in which])
dist = np.array([r.uniform(*DISTRICTS[i][2]) for i in which]).round(1)
year = np.array([r.integers(*DISTRICTS[i][3]) for i in which])
size = np.clip(np.round(r.lognormal(np.log(75), 0.35, N)), 25, 220).astype(int)
rooms = np.clip(np.round(size / 28 + r.normal(0, 0.6, N)), 1, 6).astype(int)
floor = np.clip(np.round(r.exponential(2.5, N)), 0, 12).astype(int)
# Newer buildings almost always have a lift; old ones often do not.
has_lift = r.random(N) < np.where(year >= 1975, 0.95, 0.45)

# Price per m2 falls with the distance to the centre (not a straight line).
per_m2 = 9 + 14 * np.exp(-dist / 3.5)
rent = size * per_m2
# High floors are worth more with a lift and less without one (interaction).
rent *= np.where(has_lift, 1 + 0.015 * floor, 1 - 0.05 * np.maximum(floor - 2, 0))
rent *= r.normal(1, 0.08, N)
# A few penthouses and renovated flats far above the rest.
rent *= np.where(r.random(N) < 0.015, r.uniform(1.6, 2.2, N), 1)
rent = (np.round(rent / 5) * 5).astype(int)

header = [
    "flat_id",
    "district",
    "distance_centre_km",
    "size_m2",
    "rooms",
    "floor",
    "has_lift",
    "year_built",
    "rent_eur",
]
rows = [
    [f"F{i + 1:04d}", district[i], f"{dist[i]:.1f}", size[i], rooms[i], floor[i],
     "yes" if has_lift[i] else "no", year[i], rent[i]]
    for i in range(N)
]  # fmt: skip
write_csv(HERE / "rents.csv", header, rows)
