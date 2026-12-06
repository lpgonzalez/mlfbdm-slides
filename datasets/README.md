<!--
SPDX-FileCopyrightText: 2026 Lisardo Prieto González
SPDX-License-Identifier: CC-BY-NC-SA-4.0
-->

# Datasets

The datasets used throughout the course. The same data come back in every
topic, so each new idea can be compared with the previous ones.

| Folder | Task | Rows | Question |
|---|---|---|---|
| [`churn/`](churn/) | Classification | 1000 | Will this Overfit Gym member cancel? |
| [`rents/`](rents/) | Regression | 800 | How much will this flat in Gradient Falls rent for? |
| [`tennis/`](tennis/) | Classification | 14 | Do we play tennis with this weather? |
| [`habits/`](habits/) | Clustering | 600 | Which kinds of member does Overfit Gym have? |

`churn`, `rents` and `habits` are synthetic: `generate.py` in each folder
builds the CSV with a fixed random seed (42), so running it again gives
exactly the same file. Every effect in them is there on purpose, for a
topic of the course; each README lists them. `tennis` is the classic
textbook example, small enough to build a decision tree by hand.

To regenerate them, from the `slides/` folder:

```
python build.py datasets
```

To load one in Python, straight from GitHub:

```python
import pandas as pd
url = "https://raw.githubusercontent.com/lpgonzalez/mlfbdm-slides/main/datasets/churn/churn.csv"
df = pd.read_csv(url)
```

Missing values are empty cells, which `pandas.read_csv` reads as `NaN`.
