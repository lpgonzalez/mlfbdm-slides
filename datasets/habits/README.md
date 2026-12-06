<!--
SPDX-FileCopyrightText: 2026 Lisardo Prieto González
SPDX-License-Identifier: CC-BY-NC-SA-4.0
-->

# Overfit Gym app: member habits

How 600 members of Overfit Gym use it, from the gym's app. For clustering
(topic 06): there is no target to predict. Synthetic data, made by
`generate.py` with seed 42.

| Column | Meaning |
|---|---|
| `member_id` | Identifier, U001 to U600. Not an attribute: leave it out |
| `age` | Age in years |
| `arrival_hour` | Usual time of arrival, in hours (6.5 is half past six) |
| `session_minutes` | Usual length of a visit, in minutes |
| `visits_per_week` | Average visits per week |
| `class_share` | Share of visits to group classes (0 to 1) |
| `weekend_share` | Share of visits on weekends (0 to 1) |
| `cancelled` | `yes` if the member cancelled. Not for clustering: keep it aside to check the clusters afterwards |

These members are not the ones in `churn`: same gym, another sample.

## What is hidden in it

Spoilers: read this after the session.

- **Four segments**, not written in any column: early birds (weights before
  work), evening classes, weekend casuals and students (long sessions at
  midday). k-means with 4 clusters on scaled data finds them.
- **Very different scales**: minutes and years against shares between 0
  and 1. Without scaling, the clusters follow the session length and the
  age, not the segments.
- **Ten odd members**: five night owls who arrive at 2 or 3 in the morning
  and five who stay for hours. Outliers for k-means, noise for DBSCAN.
- **Segments that cancel differently**: about 8% of the early birds and
  31% of the weekend casuals. `cancelled` lets us check that the clusters
  mean something for the business.
