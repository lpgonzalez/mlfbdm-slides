# SPDX-FileCopyrightText: 2026 Lisardo Prieto González
# SPDX-License-Identifier: MIT
"""Customers of Overfit Gym, and whether they cancelled their membership.

Synthetic data. Each effect below is there on purpose, for a topic of the
course (see README.md).
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from _common import rng, write_csv  # noqa: E402

N = 1000
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

r = rng()
monthly = r.random(N) < 0.6
contract = np.where(monthly, "monthly", "annual")
tenure = np.clip(np.round(r.gamma(2.0, 9.0, N)), 1, 72).astype(int)
fee = np.where(monthly, r.uniform(39, 59, N), r.uniform(29, 45, N)).round(2)
visits = np.clip(r.normal(2.4, 1.3, N), 0, 6).round(1)
# People who go less often have gone longer without going.
last_visit = np.clip(np.round(r.exponential(4 + 12 / (visits + 0.5), N)), 0, 120).astype(int)
complaints = r.poisson(0.6, N)
payment = np.where(r.random(N) < 0.55, "card", "direct debit")
age = np.clip(np.round(r.normal(36, 12, N)), 16, 80).astype(int).astype(object)
age[r.random(N) < 0.06] = None  # not everybody gave their age
weekday = r.choice(WEEKDAYS, N)  # irrelevant on purpose

# Probability of cancelling. Complaints only matter on monthly contracts (an
# interaction), and the weekday of sign-up does not matter at all.
logit = (
    -1.6
    + 0.09 * last_visit
    - 0.05 * tenure
    - 0.55 * visits
    + 1.0 * monthly
    + 1.2 * complaints * monthly
    + 0.04 * (fee - 40)
)
churn = np.where(r.random(N) < 1 / (1 + np.exp(-logit)), "yes", "no")

header = [
    "customer_id",
    "age",
    "tenure_months",
    "contract",
    "monthly_fee",
    "payment",
    "visits_per_week",
    "days_since_last_visit",
    "complaints_3m",
    "signup_weekday",
    "churn",
]
rows = [
    [f"C{i + 1:04d}", age[i], tenure[i], contract[i], f"{fee[i]:.2f}", payment[i],
     f"{visits[i]:.1f}", last_visit[i], complaints[i], weekday[i], churn[i]]
    for i in range(N)
]  # fmt: skip
write_csv(HERE / "churn.csv", header, rows)
