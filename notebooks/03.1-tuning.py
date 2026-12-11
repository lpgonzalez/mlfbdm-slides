# ---
# jupyter:
#   jupytext:
#     formats: py:percent,ipynb
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 03.1 · Overfitting and hyper-parameter tuning
#
# **Machine Learning for Business Decision Making** · Universidad Carlos III de Madrid
#
# [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lpgonzalez/mlfbdm-slides/blob/main/notebooks/03.1-tuning.ipynb)
#
# Companion notebook to the slides of **topic 03.1**. Run it cell by cell
# and read the comments: they are the reference code for your exercises.
#
# **What you will practise**
#
# 1. Parameters and hyper-parameters; underfitting and overfitting.
# 2. Choosing a hyper-parameter with a **validation** partition.
# 3. Choosing it with cross-validation, by hand and with `GridSearchCV`.
# 4. **Nested** cross-validation: an honest estimate of the whole method.
# 5. Searching larger spaces: grid, random and Bayesian search (Optuna).

# %% [markdown]
# ## 0. Setup
#
# ### Initialisation
#
# This notebook uses **Optuna** (section 6.3), which Colab does not always
# include. The next cell installs it; if it is already there, it does
# nothing. Run it once, at the start.

# %%
# %pip install -q optuna

# %% [markdown]
# ### Helpers
#
# The same helper and colours as in the previous notebooks.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Where the datasets are: online, and in your copy of the repository.
DATA_URL = "https://raw.githubusercontent.com/lpgonzalez/mlfbdm-slides/main/datasets"
LOCAL = Path("../datasets")


def load(name):
    """Read datasets/<name>/<name>.csv, from your copy if there is one."""
    local = LOCAL / name / f"{name}.csv"
    if local.exists():
        return pd.read_csv(local)
    try:
        return pd.read_csv(f"{DATA_URL}/{name}/{name}.csv")
    except Exception as error:  # no internet, or the repository is not reachable
        raise RuntimeError(
            f"Could not download the dataset '{name}'. Check your internet "
            f"connection, or upload {name}.csv to Colab and read it with "
            f"pd.read_csv('{name}.csv')."
        ) from error


# Colours of the slides. The palette (Okabe-Ito) can be told apart by
# people with colour blindness, so the plots work for everyone.
BLUE, ORANGE, GREEN, PINK = "#0072B2", "#E69F00", "#009E73", "#CC79A7"
RED = "#B3470A"  # the accent colour of the slides, for what must stand out
GREY = "#5A5F78"  # secondary text and reference lines
plt.rcParams.update(
    {
        "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, GREEN, PINK]),
        "axes.spines.top": False,  # no box around the plot: less ink, same data
        "axes.spines.right": False,
        "axes.edgecolor": "#DCDFEA",
        "axes.labelcolor": GREY,
        "axes.titlecolor": "#000E78",  # titles in UC3M blue, as in the slides
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "xtick.color": GREY,
        "ytick.color": GREY,
        "legend.frameon": False,
        "figure.dpi": 110,
    }
)


def percent(ax, axis="y"):
    """Show the ticks of an axis as percentages (0.8 becomes 80%).

    The ticks are placed at round steps (1, 2 or 5 points, or tens), so
    that no label is rounded to a misleading value.
    """
    target = ax.yaxis if axis == "y" else ax.xaxis
    target.set_major_locator(plt.MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    target.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))


# %% [markdown]
# The two course datasets of the previous topics, prepared as there:
# Overfit Gym for classification (scaled KNN) and Gradient Falls for
# regression (trees).

# %%
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

gym = load("churn")
cols = [
    "tenure_months",
    "monthly_fee",
    "visits_per_week",
    "days_since_last_visit",
    "complaints_3m",
]
X, y = gym[cols], gym["churn"]

rents = load("rents")
rents["lift"] = (rents["has_lift"] == "yes").astype(int)  # the tree needs numbers
num = ["size_m2", "distance_centre_km", "rooms", "floor", "year_built", "lift"]
Xr, yr = rents[num], rents["rent_eur"]


def knn(k=15):
    """Scaled KNN, a fresh (untrained) copy each time."""
    return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))


# %% [markdown]
# ## 1. Parameters and hyper-parameters
#
# - **Parameters**: what the algorithm *learns* from the data (the
#   questions and thresholds of a tree).
# - **Hyper-parameters**: what *we choose before* training (`max_depth`).
#
# Every scikit-learn model lists its hyper-parameters with `get_params()`:

# %%
from sklearn.tree import DecisionTreeRegressor

tree = DecisionTreeRegressor(max_depth=3, random_state=42)
print(tree.get_params())  # hyper-parameters: chosen by us, before fit

tree.fit(Xr, yr)
# Parameters: learned by fit. These are the questions of the first nodes
# (attribute and threshold); -2 marks a leaf, which asks nothing.
print([num[f] if f >= 0 else "leaf" for f in tree.tree_.feature[:4]])
print(tree.tree_.threshold[:4].round(1))

# %% [markdown]
# ## 2. Underfitting and overfitting
#
# Made-up data: a parabola (dashed) measured with noise, like a bad
# thermometer. We fit polynomials of degree 1, 2 and 15. The degree is a
# hyper-parameter: it decides how bendy the curve can be.

# %%
rng = np.random.default_rng(42)  # fixed seed: the same "random" data every time
x = np.sort(rng.uniform(-3, 3, 18))  # 18 points between -3 and 3
noisy = 0.8 * x**2 + rng.normal(0, 1.0, x.size)  # the parabola plus noise
xs = np.linspace(-3, 3, 400)  # many points, to draw smooth curves

fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
titles = ["Degree 1: underfitting", "Degree 2: about right", "Degree 15: overfitting"]
for ax, degree, title in zip(axes, [1, 2, 15], titles):
    curve = np.polynomial.Polynomial.fit(x, noisy, degree)  # fits the polynomial
    ax.plot(xs, 0.8 * xs**2, color=GREY, lw=1.2, ls="--")  # the true pattern
    ax.plot(xs, curve(xs), color=RED, lw=2)  # what the model learns
    ax.scatter(x, noisy, s=18, color=BLUE, zorder=3)
    ax.set_title(title)
    ax.set_ylim(-3, 10)
plt.tight_layout()
plt.show()

# %% [markdown]
# - **Degree 1** is too simple: it misses the pattern even on the training
#   points.
# - **Degree 15** passes through almost every point: it has learned the
#   noise by heart, and between the points it goes wild.
#
# ### 2.1 Finding the right complexity
#
# The same idea with regression trees on Gradient Falls: error on the
# training data and on new data (cross-validation) as `max_depth` grows.

# %%
from sklearn.model_selection import KFold, cross_validate

cv5 = KFold(n_splits=5, shuffle=True, random_state=42)
depths = range(1, 16)
train_mae, valid_mae = [], []
for depth in depths:
    out = cross_validate(
        DecisionTreeRegressor(max_depth=depth, random_state=42),
        Xr,
        yr,
        cv=cv5,
        scoring="neg_mean_absolute_error",
        return_train_score=True,
    )
    train_mae.append(-out["train_score"].mean())  # minus sign back to positive
    valid_mae.append(-out["test_score"].mean())

best = depths[int(np.argmin(valid_mae))]
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.axvspan(0.5, best - 1.5, color=BLUE, alpha=0.07, lw=0)  # zone of underfitting
ax.axvspan(best + 1.5, 15.5, color=RED, alpha=0.07, lw=0)  # zone of overfitting
ax.plot(depths, train_mae, color=ORANGE, marker="o", ms=3, label="Training data")
ax.plot(depths, valid_mae, color=BLUE, marker="s", ms=3, label="Validation (new data)")
ax.axhline(min(valid_mae), color=BLUE, lw=0.8, ls=":")
ax.text(2.6, 20, "underfitting", ha="center", color=BLUE)
ax.text(12.5, 20, "overfitting", ha="center", color=RED)
ax.annotate(
    f"lowest: {min(valid_mae):.0f} € at depth {best}",
    (best, min(valid_mae)),
    xytext=(best + 0.8, 240),
    color=RED,
    arrowprops={"arrowstyle": "->", "color": RED},
)
ax.set_xlabel("max_depth (model complexity)")
ax.set_ylabel("MAE (€)")
ax.legend(loc="upper right")
plt.show()

# %% [markdown]
# The training error always goes down; the validation error goes down,
# then stays up. To find the best value we need data the model has **not**
# trained on.

# %% [markdown]
# ## 3. Tuning with a validation partition
#
# In topic 02.3 we chose `max_depth` by looking at the cross-validation
# result and then reported that same result. That is *cheating a little*:
# the data that helped to choose cannot also evaluate the choice.
#
# The fix: **three** partitions.
#
# | Partition | Share | What for |
# |---|---|---|
# | Training | 60% | train one model per candidate value |
# | Validation | 20% | score them and choose the best value |
# | Test | 20% | evaluate **once** the model retrained with training + validation |

# %%
from sklearn.model_selection import train_test_split

# First set the test apart (20%), then split the rest into training and
# validation (a quarter of 80% is 20% of the total).
X_rest, X_test, y_rest, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
X_train, X_valid, y_train, y_valid = train_test_split(
    X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=42
)
print(f"Training {len(X_train)}, validation {len(X_valid)}, test {len(X_test)}")

ks = [1, 5, 15, 31, 61]
valid_acc = {k: knn(k).fit(X_train, y_train).score(X_valid, y_valid) for k in ks}
for k, acc in valid_acc.items():
    print(f"k = {k:2}: validation {acc:.1%}")

best_k = max(valid_acc, key=valid_acc.get)  # the k with the highest validation accuracy
final = knn(best_k).fit(X_rest, y_rest)  # retrained with training + validation
print(f"\nBest k = {best_k}. Test accuracy: {final.score(X_test, y_test):.1%}")

# %% [markdown]
# Best on validation: $k = 5$; on the test, 79.0%.
#
# > **Careful.** With 200 members for validation, half a point is one
# > member. The differences between $k = 5$ and $k = 15$ are noise.
#
# How much noise? Repeat the same procedure with 20 different splits and
# look at which $k$ wins each time:

# %%
winners = []
for seed in range(20):  # a different split each time
    rest_X, _, rest_y, _ = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )
    tr_X, va_X, tr_y, va_y = train_test_split(
        rest_X, rest_y, test_size=0.25, stratify=rest_y, random_state=seed
    )
    scores = {k: knn(k).fit(tr_X, tr_y).score(va_X, va_y) for k in ks}
    winners.append(max(scores, key=scores.get))

counts = pd.Series(winners).value_counts().reindex(ks, fill_value=0)
fig, ax = plt.subplots(figsize=(6, 2.6))
ax.bar([str(k) for k in ks], counts.values, color=BLUE, width=0.6)
ax.set_xlabel("k chosen on validation")
ax.set_ylabel("Splits (out of 20)")
ax.set_title("The winner depends on the luck of the split")
plt.show()

# %% [markdown]
# Depending on the split, the winner changes. One partition is not enough
# to choose well; cross-validation is better.

# %% [markdown]
# ## 4. Tuning with cross-validation
#
# Instead of one validation partition, split the 800 members of training +
# validation in 3 folds and score each $k$ on each fold. The averages
# decide. First by hand, to see the table of the slides:

# %%
cv3 = KFold(n_splits=3, shuffle=True, random_state=42)
table = pd.DataFrame(
    {
        k: [
            knn(k)
            .fit(X_rest.iloc[tr], y_rest.iloc[tr])
            .score(X_rest.iloc[va], y_rest.iloc[va])
            # one column per k, one row per fold
            for tr, va in cv3.split(X_rest)
        ]
        for k in ks
    },
    index=["Fold 1", "Fold 2", "Fold 3"],
)
table.loc["Average"] = table.mean()
(table * 100).round(1)

# %% [markdown]
# The same table as a heat map: the darker, the higher the accuracy.

# %%
fig, ax = plt.subplots(figsize=(6.5, 2.8))
image = ax.imshow(table.values, cmap="Blues", aspect="auto", vmin=0.70, vmax=0.86)
ax.set_xticks(range(len(ks)), [f"k = {k}" for k in ks])
ax.set_yticks(range(4), table.index)
for i in range(4):
    for j in range(len(ks)):
        value = table.values[i, j]
        ax.text(
            j,
            i,
            f"{value:.1%}",
            ha="center",
            va="center",
            color="white" if value > 0.80 else "black",
        )  # readable on dark cells
ax.axhline(2.5, color="white", lw=3)  # separates the folds from the average
ax.set_title("Each k on each fold")
plt.show()

best_k = int(table.loc["Average"].idxmax())
final = knn(best_k).fit(X_rest, y_rest)
print(f"Best k = {best_k}. Test accuracy: {final.score(X_test, y_test):.1%}")

# %% [markdown]
# Now each value is judged on 800 members, not on 200. Best: $k = 31$.
#
# ### 4.1 The same with GridSearchCV
#
# `GridSearchCV` **is** the two-step method: `fit` tries every value with
# cross-validation (tuning) and then retrains with the best one
# (training). Seen from outside, tuning + training is one learning method.

# %%
from sklearn.model_selection import GridSearchCV

X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=1 / 3, random_state=42, stratify=y
)
search = GridSearchCV(
    knn(),
    # The name: pipeline step, two underscores, hyper-parameter.
    {"kneighborsclassifier__n_neighbors": ks},
    cv=cv3,  # the inner evaluation
)
search.fit(X_tr, y_tr)  # tunes, then retrains with the best k
print(search.best_params_, f"{search.best_score_:.3f}")  # inner result
print(f"Test: {search.score(X_te, y_te):.3f}")  # outer estimate

# %% [markdown]
# `cv_results_` keeps every try. As a table, the useful columns:

# %%
results = pd.DataFrame(search.cv_results_)
results[
    [
        "param_kneighborsclassifier__n_neighbors",
        "mean_test_score",
        "std_test_score",
        "rank_test_score",
    ]
].round(3)

# %% [markdown]
# And with many more values of $k$, as a curve with its spread:

# %%
wide = GridSearchCV(
    knn(), {"kneighborsclassifier__n_neighbors": range(1, 100, 2)}, cv=cv3
)
wide.fit(X_tr, y_tr)
res = pd.DataFrame(wide.cv_results_)
k_values = res["param_kneighborsclassifier__n_neighbors"].astype(int)

fig, ax = plt.subplots(figsize=(7, 3.2))
ax.fill_between(
    k_values,
    res["mean_test_score"] - res["std_test_score"],
    res["mean_test_score"] + res["std_test_score"],
    color=BLUE,
    alpha=0.15,
    lw=0,
)
ax.plot(k_values, res["mean_test_score"], color=BLUE)
best = wide.best_params_["kneighborsclassifier__n_neighbors"]
ax.scatter([best], [wide.best_score_], s=80, color=RED, zorder=3)
ax.annotate(
    f"best: k = {best}",
    (best, wide.best_score_),
    xytext=(best + 10, 0.75),
    color=RED,
    arrowprops={"arrowstyle": "->", "color": RED},
)
ax.set_xlabel("k")
ax.set_ylabel("Accuracy (inner CV)")
ax.set_title("Flat at the top: many values of k are about as good")
percent(ax)
plt.show()

# %% [markdown]
# The top of the curve is flat and the band (one standard deviation
# between folds) is wide: the exact winner is partly luck. A good reason
# not to trust the inner score as the final estimate.

# %% [markdown]
# ## 5. Nested cross-validation
#
# - **Inner** evaluation: inside the method, chooses the hyper-parameters.
# - **Outer** evaluation: outside, estimates how the whole method will do.
#
# With cross-validation in both, it is called **nested cross-validation**.
# In scikit-learn it is one line: `cross_val_score` of a `GridSearchCV`.

# %%
from sklearn.model_selection import cross_val_score

search = GridSearchCV(
    knn(), {"kneighborsclassifier__n_neighbors": range(1, 100, 2)}, cv=cv3
)  # inner
outer = KFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(search, X, y, cv=outer)  # outer: the whole search, five times
print(scores.round(3), f"{scores.mean():.3f}")

search.fit(X, y)  # the final model: tune and train with all the data
print(search.best_params_)

# %% [markdown]
# Each outer fold runs the whole search again and may choose a different
# $k$. The estimate is the mean, 81.4%; the final model, tuned with all
# the data, uses $k = 21$.
#
# ### 5.1 How optimistic is the shortcut?
#
# The shortcut: try 50 values of $k$ with the same 5 folds and report the
# best score. Compare it with the honest nested estimate:

# %%
shortcut = max(cross_val_score(knn(k), X, y, cv=outer).mean() for k in range(1, 100, 2))

fig, ax = plt.subplots(figsize=(6, 1.8))
ax.barh(
    ["Nested CV (honest)", "Best of 50, same folds"],
    [scores.mean(), shortcut],
    color=[RED, GREY],
    height=0.5,
)
for i, v in enumerate([scores.mean(), shortcut]):
    ax.text(v - 0.003, i, f"{v:.1%}", ha="right", va="center", color="white")
# bars start at 0: the difference is small, and it should look small
ax.set_xlim(0, 0.9)
ax.set_xlabel("Estimated accuracy")
percent(ax, "x")
plt.show()

# %% [markdown]
# Half a point of pure luck. Small here, but it grows with the number of
# values and hyper-parameters tried.
#
# > **Good practice.** Report the outer (nested) estimate, and build the
# > final model by running the whole search on all the data.

# %% [markdown]
# ## 6. Searching larger spaces
#
# ### 6.1 Grid search
#
# Every combination. Gradient Falls, regression tree, MAE with 5-fold
# cross-validation; rows `min_samples_leaf`, columns `max_depth`:

# %%
grid = GridSearchCV(
    DecisionTreeRegressor(random_state=42),
    {"max_depth": [2, 4, 6, 8], "min_samples_leaf": [1, 5, 10, 20]},
    scoring="neg_mean_absolute_error",  # scikit-learn maximises: errors are negative
    cv=cv5,
)
grid.fit(Xr, yr)
res = pd.DataFrame(grid.cv_results_)
mae_table = res.pivot(
    index="param_min_samples_leaf", columns="param_max_depth", values="mean_test_score"
).mul(
    -1
)  # back to positive euros

fig, ax = plt.subplots(figsize=(5.5, 3))
ax.imshow(mae_table.values, cmap="Greens_r", aspect="auto")  # darker = lower error
ax.set_xticks(range(4), mae_table.columns)
ax.set_yticks(range(4), mae_table.index)
for i in range(4):
    for j in range(4):
        value = mae_table.values[i, j]
        ax.text(
            j,
            i,
            f"{value:.0f}",
            ha="center",
            va="center",
            color="white" if value < 160 else "black",
            weight="bold" if value == mae_table.values.min() else None,
        )
ax.set_xlabel("max_depth")
ax.set_ylabel("min_samples_leaf")
ax.set_title("MAE (€) of each combination")
plt.show()
print(grid.best_params_, f"MAE {-grid.best_score_:.0f}")

# %% [markdown]
# 16 combinations and 5 folds: 80 trees. With 5 hyper-parameters and 10
# values each it would be 100 000 combinations: the cost explodes.
#
# ### 6.2 Random search
#
# A fixed number of random combinations (the *budget*). The space is
# described with distributions from `scipy.stats`: `randint(2, 16)` draws
# integers from 2 to 15.

# %%
from scipy.stats import randint
from sklearn.model_selection import RandomizedSearchCV

space = {
    "max_depth": randint(2, 16),  # integers 2 to 15
    "min_samples_leaf": randint(1, 31),  # integers 1 to 30
    "criterion": ["squared_error", "absolute_error"],  # a list: picked at random
}
random_search = RandomizedSearchCV(
    DecisionTreeRegressor(random_state=42),
    space,
    n_iter=20,  # the budget: 20 combinations out of 840
    scoring="neg_mean_absolute_error",
    random_state=42,
    cv=cv5,
)
random_search.fit(Xr, yr)
print(random_search.best_params_, f"MAE {-random_search.best_score_:.0f}")

# %% [markdown]
# Better than the whole grid (146 €), because it also tried another
# `criterion`. Where did the 20 tries land?

# %%
tries = pd.DataFrame(random_search.cv_results_)
fig, ax = plt.subplots(figsize=(7, 3.4))
for criterion, marker in [("squared_error", "o"), ("absolute_error", "s")]:
    part = tries[tries["param_criterion"] == criterion]
    points = ax.scatter(
        part["param_max_depth"],
        part["param_min_samples_leaf"],
        c=-part["mean_test_score"],
        cmap="Greens_r",
        vmin=130,
        vmax=260,
        # colour: MAE; shape: criterion
        marker=marker,
        s=80,
        edgecolor=GREY,
    )
    # legend only
    ax.scatter(
        [], [], marker=marker, s=80, color="white", edgecolor=GREY, label=criterion
    )
best = random_search.best_params_
ax.scatter(
    [best["max_depth"]],
    [best["min_samples_leaf"]],
    s=300,
    facecolor="none",
    edgecolor=RED,
    lw=2,
)  # the winner, circled
fig.colorbar(points, ax=ax, label="MAE (€)")
ax.set_xlabel("max_depth")
ax.set_ylabel("min_samples_leaf")
ax.set_title("20 random tries (circled: the best)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=2, title="criterion")
plt.show()

# %% [markdown]
# ### 6.3 Bayesian optimisation with Optuna
#
# Grid and random search are *blind*: they ignore what they have seen.
# Bayesian optimisation fits a model of "score given hyper-parameters" and
# tries next where that model promises most. **Optuna** is the most widely
# used library (installed in section 0).

# %%
import warnings

# a harmless notice of Optuna
warnings.filterwarnings("ignore", message="IProgress not found")
import optuna  # noqa: E402

optuna.logging.set_verbosity(optuna.logging.WARNING)  # no line per trial


def objective(trial):
    """Score of one combination: Optuna proposes it, we measure it."""
    tree = DecisionTreeRegressor(
        max_depth=trial.suggest_int("max_depth", 2, 15),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 30),
        criterion=trial.suggest_categorical(
            "criterion", ["squared_error", "absolute_error"]
        ),
        random_state=42,
    )
    return -cross_val_score(
        tree, Xr, yr, cv=cv5, scoring="neg_mean_absolute_error"
    ).mean()


study = optuna.create_study(
    direction="minimize", sampler=optuna.samplers.TPESampler(seed=42)
)
study.optimize(objective, n_trials=20)  # the same budget as the random search
print(study.best_params, f"MAE {study.best_value:.0f}")

# %% [markdown]
# Here the random search (136 €) beat Optuna (139 €). Is Bayesian search
# not smarter? Two things to know:
#
# - Optuna **starts blind**: its first 10 tries are random, to get to know
#   the space. Only from try 11 on does it choose with what it has learned.
#   With 20 tries, only 10 are "smart".
# - **One run is one sample**: with another seed, the result changes. To
#   compare two search methods, repeat them.
#
# So let us repeat both searches with 10 different seeds and 40 tries each,
# and look at the average of the best MAE found so far, try by try. Many
# combinations come up more than once, so each one is measured only once
# and remembered (`cache`). It takes about half a minute.

# %%
from functools import cache

from sklearn.model_selection import ParameterSampler


@cache  # remembers each result: a combination tried twice is not measured twice
def measure(max_depth, min_samples_leaf, criterion):
    """MAE (€) of one combination, with the same 5 folds as before."""
    tree = DecisionTreeRegressor(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        criterion=criterion,
        random_state=42,
    )
    return -cross_val_score(
        tree, Xr, yr, cv=cv5, scoring="neg_mean_absolute_error"
    ).mean()


tries_per_run, seeds = 40, range(10)
random_runs, optuna_runs = [], []
for seed in seeds:
    # Random search: ParameterSampler draws the combinations from the same space.
    combos = ParameterSampler(space, n_iter=tries_per_run, random_state=seed)
    scores = [
        measure(c["max_depth"], c["min_samples_leaf"], c["criterion"]) for c in combos
    ]
    random_runs.append(np.minimum.accumulate(scores))  # best so far, after each try

    # Optuna, with the same space and budget.
    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed)
    )
    study.optimize(
        lambda t: measure(
            t.suggest_int("max_depth", 2, 15),
            t.suggest_int("min_samples_leaf", 1, 30),
            t.suggest_categorical("criterion", ["squared_error", "absolute_error"]),
        ),
        n_trials=tries_per_run,
    )
    optuna_runs.append(np.minimum.accumulate([t.value for t in study.trials]))

# one row per seed
random_runs, optuna_runs = np.array(random_runs), np.array(optuna_runs)
tries_axis = np.arange(1, tries_per_run + 1)

fig, ax = plt.subplots(figsize=(7, 3.4))
for runs, colour, label in [
    (random_runs, GREY, "Random search"),
    (optuna_runs, GREEN, "Optuna (Bayesian)"),
]:
    ax.plot(
        tries_axis, runs.mean(axis=0), color=colour, lw=2, label=f"{label}, average"
    )
    ax.fill_between(
        tries_axis, runs.min(axis=0), runs.max(axis=0), color=colour, alpha=0.12, lw=0
    )
ax.axvline(10.5, color=GREY, ls=":", lw=1)
ax.text(11, 150, "from here, Optuna learns where to look", color=GREY)
ax.axhline(-grid.best_score_, color=BLUE, ls="--", lw=1)
ax.text(
    tries_per_run,
    -grid.best_score_ - 1.2,
    "best of the 16-point grid",
    ha="right",
    color=BLUE,
)
ax.set_xlabel("Try")
ax.set_ylabel("Best MAE so far (€)")
# zoom in: the first tries are far above, and the end is what matters
ax.set_ylim(132, 152)
ax.set_yticks(range(135, 151, 5))
ax.set_title("10 runs of each search (band: best and worst run)")
ax.legend(loc="lower left")
plt.show()

for n in [10, 20, 40]:
    wins = (optuna_runs[:, n - 1] < random_runs[:, n - 1]).sum()
    print(
        f"After {n:2} tries: random {random_runs[:, n - 1].mean():.1f} €, "
        f"Optuna {optuna_runs[:, n - 1].mean():.1f} €, Optuna better in {wins} of 10 runs"
    )

# %% [markdown]
# - Up to try 10 both are random search, and they end up level.
# - From then on, Optuna improves faster: by try 40 it is ahead in all
#   10 runs.
# - Our first run (Optuna behind at try 20) was one of the unlucky ones.
#
# With few hyper-parameters and cheap tries, the difference is small.
# Bayesian search pays off when each try is expensive (big data, slow
# models), because it wastes fewer tries.
#
# > **Good practice.** Start with a small budget and see how long it takes.
# > If the best value is at the edge of the range, widen the range. And
# > always compare with the default hyper-parameters:

# %%
default = -cross_val_score(
    DecisionTreeRegressor(random_state=42),
    Xr,
    yr,
    cv=cv5,
    scoring="neg_mean_absolute_error",
).mean()
print(f"Default tree (no limits): MAE {default:.0f} €")
print(f"Tuned (random search):    MAE {-random_search.best_score_:.0f} €")

# %% [markdown]
# Remember: these tuned MAE values are inner results. For an honest
# estimate, nest the search (section 5).

# %% [markdown]
# ## 7. Exercises
#
# Each exercise comes with a skeleton: fill in the lines marked `TODO`.
#
# ### Exercise 1: three partitions with a tree
#
# Use the partitions of section 3 (`X_train`, `X_valid`, `X_test`) to
# choose `max_depth` of a `DecisionTreeClassifier` among 1 to 10. Retrain
# with training + validation and evaluate on the test.

# %%
# Exercise 1
from sklearn.tree import DecisionTreeClassifier

valid_scores = {}
for depth in range(1, 11):
    model = None  # TODO: DecisionTreeClassifier(max_depth=depth, random_state=42)
    # TODO: fit on X_train, y_train; store model.score(X_valid, y_valid) in valid_scores[depth]

# TODO: best_depth = max(valid_scores, key=valid_scores.get)
# TODO: retrain on X_rest, y_rest and print the score on X_test, y_test


# %% [markdown]
# ### Exercise 2: two hyper-parameters for KNN
#
# Extend the `GridSearchCV` of section 4.1 to also try
# `kneighborsclassifier__weights` with `["uniform", "distance"]`. How many
# combinations are there? Which one wins?

# %%
# Exercise 2
param_grid = {
    "kneighborsclassifier__n_neighbors": [5, 15, 31, 61],
    # TODO: add "kneighborsclassifier__weights": ["uniform", "distance"]
}
two = None  # TODO: GridSearchCV(knn(), param_grid, cv=cv3)
# TODO: fit on X_tr, y_tr and print best_params_ and best_score_


# %% [markdown]
# ### Exercise 3: an honest estimate for the random search
#
# Nest the `RandomizedSearchCV` of section 6.2 inside an outer 5-fold
# cross-validation (section 5). Is the outer MAE higher or lower than the
# inner 136 €? Why? (It takes about a minute.)

# %%
# Exercise 3
outer_mae = None  # TODO: -cross_val_score(random_search, Xr, yr, cv=outer,
#                              scoring="neg_mean_absolute_error")
# TODO: print its mean


# %% [markdown]
# ## Summary
#
# - Hyper-parameters control **complexity**: too little underfits, too
#   much overfits. The right amount is found on data the model has not
#   seen.
# - Data used to **choose** cannot **evaluate**: validation (inner) to
#   choose, test or nested cross-validation (outer) to estimate.
# - Tuning + training is one method: `GridSearchCV`, `RandomizedSearchCV`
#   or Optuna, run on all the data for the final model.
