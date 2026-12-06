<!--
SPDX-FileCopyrightText: 2026 Lisardo Prieto González
SPDX-License-Identifier: CC-BY-NC-SA-4.0
-->

# Overfit Gym: customer churn

Members of a gym, and whether they cancelled their membership (*churn*).
Synthetic data, made by `generate.py` with seed 42.

| Column | Meaning |
|---|---|
| `customer_id` | Identifier, C0001 to C1000. Not an attribute: leave it out of the model |
| `age` | Age in years. Missing for about 6% of members |
| `tenure_months` | Months since the member joined |
| `contract` | `monthly` or `annual` |
| `monthly_fee` | Monthly fee in euros (annual contracts are cheaper) |
| `payment` | `card` or `direct debit` |
| `visits_per_week` | Average visits per week |
| `days_since_last_visit` | Days since the last visit |
| `complaints_3m` | Complaints in the last three months |
| `signup_weekday` | Day of the week the member joined |
| `churn` | Target: `yes` if the member cancelled, `no` otherwise |

About 23% of the members cancelled.

## What is hidden in it

- **Very different scales**: euros, days, visits. KNN without scaling is
  dominated by the columns with the largest numbers (topics 02.1 and 03.2).
- **An interaction**: complaints only make members cancel on monthly
  contracts. Decision trees find this naturally (topic 02.3).
- **Missing values** in `age` and **categorical columns** (`contract`,
  `payment`, `signup_weekday`), for preprocessing and pipelines (topic 03.2).
- **An irrelevant column**: `signup_weekday` has nothing to do with churn,
  although by chance some days look different. For feature selection (topic 05.1).
- **Unbalanced classes**: fewer than one in four members cancel (topic 05.3).
