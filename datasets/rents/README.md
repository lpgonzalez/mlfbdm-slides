<!--
SPDX-FileCopyrightText: 2026 Lisardo Prieto González
SPDX-License-Identifier: CC-BY-NC-SA-4.0
-->

# Gradient Falls: flat rents

Flats to rent in Gradient Falls, a city where prices fall as you move away
from the centre, like a model going down a gradient. Synthetic data, made by
`generate.py` with seed 42.

| Column | Meaning |
|---|---|
| `flat_id` | Identifier, F0001 to F0800. Not an attribute: leave it out of the model |
| `district` | `Old Town`, `Kernel Park`, `Sigmoid Hills`, `Random Forest` or `Bias Bay` |
| `distance_centre_km` | Distance to the city centre in km |
| `size_m2` | Floor area in square metres |
| `rooms` | Number of rooms |
| `floor` | Floor (0 is the ground floor) |
| `has_lift` | `yes` or `no` |
| `year_built` | Year the building was built |
| `rent_eur` | Target: monthly rent in euros |

## What is hidden in it

- **A curve, not a line**: the price per square metre falls quickly near the centre
  and slowly further out (topics 02.1 and 02.2).
- **Very different scales**: years, km, m². Again, KNN needs scaling.
- **An interaction**: a high floor raises the rent with a lift and lowers it
  without one (topic 02.3).
- **A categorical column**, `district`, closely related to the distance
  (topics 03.2 and 05.1).
- **Outliers**: about 1.5% of the flats (penthouses, refurbished flats) rent
  for far more than the rest. They make MAE and RMSE tell different stories
  (topic 02.2).
