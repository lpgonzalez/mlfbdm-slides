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
# # 05.1 · Feature selection
#
# **Machine Learning for Business Decision Making** · Universidad Carlos III de Madrid
#
# [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lpgonzalez/mlfbdm-slides/blob/main/notebooks/05.1-feature-selection.ipynb)
#
# Companion notebook to the slides of **topic 05.1**. Run it cell by cell
# and read the comments: they are the reference code for your exercises.
#
# **The question of this notebook.** A table often has columns that do not
# help: some have nothing to do with what we predict (*irrelevant*), some
# repeat what another column already says (*redundant*). Can we find them,
# drop them, and get a model that is as good or better, and simpler?
#
# **What you will practise**
#
# 1. Why useless columns hurt, especially distance-based models like KNN.
# 2. **Filter** methods: score each column on its own, keep the best.
# 3. Choosing *how many* columns to keep: a hyper-parameter of the
#    pipeline, tuned like any other.
# 4. **Wrapper** methods: let the model itself judge groups of columns.
# 5. Doing it all inside the pipeline, without leaking the test.

# %% [markdown]
# ## 0. Setup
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
# Overfit Gym, with the pipeline of topic 03.2: impute and scale the
# numeric columns, one-hot encode the categorical ones. We write it as a
# function, `prep(...)`, because later we will build it for different
# groups of columns.

# %%
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

gym = load("churn")
members, y = gym.drop(columns="churn"), gym["churn"]  # attributes, and the class
NUMERIC = [
    "age",
    "tenure_months",
    "monthly_fee",
    "visits_per_week",
    "days_since_last_visit",
    "complaints_3m",
]
CATEGORICAL = ["contract", "payment", "signup_weekday"]
cv = KFold(n_splits=5, shuffle=True, random_state=42)  # the folds of every topic


def prep(numeric=NUMERIC, categorical=CATEGORICAL):
    """The preprocessing of topic 03.2, for the columns given."""
    return ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )


baseline = cross_val_score(
    Pipeline([("prep", prep()), ("knn", KNeighborsClassifier(15))]), members, y, cv=cv
).mean()
print(f"KNN with every column: {baseline:.1%}")

# %% [markdown]
# 82.7%, as at the end of 03.2. That is our reference all along.

# %% [markdown]
# ## 1. Why useless columns hurt
#
# ### 1.1 An experiment with made-up data
#
# Two classes that two columns separate well, and then we add columns of
# pure random numbers, more and more. Two models: KNN, which measures
# distances with **every** column, and logistic regression, a linear model
# that gives a weight to each column and can give the random ones a weight
# close to zero.

# %%
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(7)
n = 1000  # instances per class
# Two useful columns: class 0 around (0, 0), class 1 around (2, 2).
useful = np.vstack([rng.normal([0, 0], 1, (n, 2)), rng.normal([2, 2], 1, (n, 2))])
labels = np.repeat([0, 1], n)

extra = [0, 2, 5, 10, 20, 50, 100]  # how many random columns we add
curves = {"KNN (k = 5)": [], "Logistic regression": []}
for m in extra:
    X_made_up = np.hstack([useful, rng.normal(0, 1, (2 * n, m))])  # useful + random
    for name, model in [
        ("KNN (k = 5)", KNeighborsClassifier(5)),
        ("Logistic regression", LogisticRegression(max_iter=1000)),
    ]:
        score = cross_val_score(
            make_pipeline(StandardScaler(), model), X_made_up, labels, cv=5
        )
        curves[name].append(score.mean())

fig, ax = plt.subplots(figsize=(7, 3.3))
for (name, values), colour, marker in zip(curves.items(), [BLUE, ORANGE], ["o", "s"]):
    ax.plot(extra, values, color=colour, marker=marker, label=name)
ax.set_xscale("symlog", linthresh=2)  # a log scale that also shows 0
ax.set_xticks(extra, [str(e) for e in extra])
ax.set_xlabel("Random columns added")
ax.set_ylabel("Accuracy (cross-validation)")
ax.set_title("KNN gets lost in useless columns")
percent(ax)
ax.legend(loc="lower left")
plt.show()

# %% [markdown]
# KNN falls from 90% to about 72%: with 100 random columns, the distance
# between two members is mostly made of noise, and the "nearest"
# neighbours are nearest by chance. Logistic regression barely moves.
#
# ### 1.2 The curse of dimensionality
#
# Even when every column is useful, more columns need much more data. One
# way to see it: with many dimensions, **all points end up about equally
# far from each other**, and "nearest neighbour" loses its meaning.
#
# The experiment: 500 random points; for each one, the distance to its
# nearest and to its farthest neighbour. If the ratio is close to 1, the
# nearest is hardly nearer than the farthest.

# %%
from scipy.spatial.distance import pdist, squareform

dimensions = [1, 2, 5, 10, 20, 50, 100, 500]
ratios = []
for d in dimensions:
    points = np.random.default_rng(0).random((500, d))  # uniform in a cube of side 1
    distances = squareform(pdist(points))  # distance between every pair of points
    np.fill_diagonal(distances, np.nan)  # a point is not its own neighbour
    ratios.append(
        np.nanmean(np.nanmin(distances, axis=1) / np.nanmax(distances, axis=1))
    )

fig, ax = plt.subplots(figsize=(7, 3))
ax.plot(dimensions, ratios, color=BLUE, marker="o")
ax.set_xscale("log")
ax.set_xticks(dimensions, [str(d) for d in dimensions])
ax.set_ylim(0, 1)
ax.set_xlabel("Number of columns (dimensions)")
ax.set_ylabel("Nearest / farthest distance")
ax.set_title("In many dimensions, everybody is equally far")
plt.show()

# %% [markdown]
# With 2 columns the nearest neighbour is very near (ratio close to 0);
# with 500, it is almost as far as the farthest one. The space becomes so
# large and empty that the data cannot fill it: the analogy of the slides,
# a friend on a street, in a park, in a building.

# %% [markdown]
# ## 2. Filter methods
#
# A **filter** gives each column a score on its own ("how much does this
# column tell us about the class?"), ranks the columns and keeps the best
# $k$. No model is trained, so it is very fast.
#
# ### 2.1 The F-score, by hand
#
# For a numeric column and two classes, the F-score asks: are the two
# classes far apart in this column, compared with how spread out each one
# is? A simplified version:
#
# $$F = \frac{(\text{mean}_{\text{cancel}} - \text{mean}_{\text{stay}})^2}{\text{var}_{\text{cancel}} + \text{var}_{\text{stay}}}$$
#
# Two columns, to see the idea: one that should matter and one that
# should not.

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3))
for ax, column in zip(axes, ["days_since_last_visit", "age"]):
    for label, colour in [("no", BLUE), ("yes", ORANGE)]:
        values = members.loc[y == label, column].dropna()
        ax.hist(
            values,
            bins=30,
            density=True,
            alpha=0.55,
            color=colour,
            label=f"churn = {label}, mean {values.mean():.1f}",
        )
        ax.axvline(values.mean(), color=colour, lw=2)
    stays = members.loc[y == "no", column].dropna()
    cancels = members.loc[y == "yes", column].dropna()
    simple_f = (cancels.mean() - stays.mean()) ** 2 / (cancels.var() + stays.var())
    ax.set_title(f"{column}: simplified F = {simple_f:.2f}")
    ax.set_yticks([])
    ax.legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# - `days_since_last_visit`: the members who cancel had not come for much
#   longer. The means are far apart: high score.
# - `age`: both classes look the same. Score close to 0.
#
# scikit-learn's `f_classif` computes the exact version (an analysis of
# variance, *ANOVA*, which also weighs the size of each class). The
# numbers differ, the ranking is the same idea.
#
# ### 2.2 Every column of Overfit Gym, scored
#
# The filter works on the columns **after** preprocessing, so each
# category of `contract` or `signup_weekday` is a column of its own. Two
# scores:
#
# - **F-score** (`f_classif`): very fast, but only sees differences in the
#   *mean*.
# - **Mutual information** (`mutual_info_classif`): how much knowing the
#   column lowers the uncertainty about the class (the entropy of topic
#   02.3). It sees any kind of relation, but is noisier with little data.

# %%
from sklearn.feature_selection import f_classif, mutual_info_classif

encoder = prep().fit(members)
encoded = pd.DataFrame(
    encoder.transform(members), columns=encoder.get_feature_names_out()
)
# drop the "num__" / "cat__" prefix
encoded.columns = [c.split("__")[1] for c in encoded.columns]

f_scores, _ = f_classif(encoded, y)  # the second result (p-values) is not needed
# it estimates: fix the seed
mi_scores = mutual_info_classif(encoded, y, random_state=42)
scores = pd.DataFrame(
    {"F-score": f_scores, "Mutual information": mi_scores}, index=encoded.columns
).sort_values("F-score")

fig, axes = plt.subplots(1, 2, figsize=(10, 5.2), sharey=True)
for ax, column, colour in zip(axes, scores.columns, [BLUE, GREEN]):
    ax.barh(scores.index, scores[column], color=colour)
    ax.set_title(column)
axes[0].set_yticks(range(len(scores)), scores.index, fontsize=8)
plt.tight_layout()
plt.show()
scores.sort_values("F-score", ascending=False).head(8).round(3)

# %% [markdown]
# - The top of the list makes sense: recent visits, complaints, visits per
#   week, the contract.
# - `age` and most weekdays score close to 0: nothing to do with churn.
# - The two scores mostly agree, but not entirely: mutual information
#   gives Thursday 0.035, more than `complaints_3m`. With 1000 members it
#   is a noisy estimate.
#
# ### 2.3 Some columns look good by pure luck
#
# Monday scores 6.7, much more than the other days. Does the day you sign
# up matter? Let us see what scores **random** columns get, columns that
# cannot have anything to do with churn:

# %%
random_columns = np.random.default_rng(42).standard_normal((len(members), 200))
random_f, _ = f_classif(random_columns, y)
monday = scores.loc["signup_weekday_Mon", "F-score"]

fig, ax = plt.subplots(figsize=(7, 2.8))
ax.hist(random_f, bins=40, color=GREY)
ax.axvline(monday, color=RED, lw=2)
ax.text(monday, ax.get_ylim()[1] * 0.85, f"  Monday: {monday:.1f}", color=RED)
ax.set_xlabel("F-score of 200 columns of random numbers")
ax.set_ylabel("Columns")
plt.show()
print(f"Random columns scoring more than Monday: {(random_f > monday).sum()} of 200")

# %% [markdown]
# A few random columns score as high as Monday. With many columns, some
# always look useful by chance: the score alone cannot tell luck from a
# real relation. One more reason to judge the selection with
# cross-validation, never by eye.

# %% [markdown]
# ## 3. How many columns to keep? A hyper-parameter
#
# `SelectKBest` is a transformer: `fit` scores the columns (with the
# training data only) and `transform` keeps the best $k$. As a step of the
# pipeline, between the preprocessing and the model, it runs inside every
# fold: no leakage.
#
# And $k$ is chosen like any other hyper-parameter: with a search and
# cross-validation. Exactly the map of topic 03.2, with one more step
# inside the box.

# %%
from sklearn.feature_selection import SelectKBest
from sklearn.model_selection import GridSearchCV

selecting = Pipeline(
    [
        ("prep", prep()),
        ("select", SelectKBest(score_func=f_classif)),  # k is chosen by the search
        ("knn", KNeighborsClassifier(15)),
    ]
)
search = GridSearchCV(
    selecting,
    {"select__k": [3, 5, 8, 10, 13, 17]},
    cv=KFold(n_splits=3, shuffle=True, random_state=42),
)
# outer evaluation: the honest estimate
nested = cross_val_score(search, members, y, cv=cv)
search.fit(members, y)  # the final model: the same search, on all the data
print(f"Nested estimate: {nested.mean():.1%}, chosen: {search.best_params_}")
print(search.best_estimator_[:2].get_feature_names_out())  # the columns that survive

# %% [markdown]
# The search keeps 8 of the 17 columns, and the estimate (82.2%) is about
# the same as with every column (82.7%). On this data there is little to
# gain: only a few columns are useless, and KNN copes with them.
#
# How does the accuracy change with $k$? The search keeps every try:

# %%
tries = pd.DataFrame(search.cv_results_)
fig, ax = plt.subplots(figsize=(7, 3))
ax.errorbar(
    tries["param_select__k"].astype(int),
    tries["mean_test_score"],
    yerr=tries["std_test_score"],
    color=BLUE,
    marker="o",
    capsize=4,
)
ax.set_xlabel("Columns kept (k)")
ax.set_ylabel("Accuracy (inner CV)")
ax.set_title("Few columns lose information; after 8, little changes")
percent(ax)
plt.show()

# %% [markdown]
# ### 3.1 Where selection pays off: many useless columns
#
# Now we add 50 columns of random numbers to Overfit Gym, as if someone had
# exported every field of the gym's software. Without selection, KNN gets
# lost among them, as in section 1.1. With a filter in the pipeline:

# %%
noise = pd.DataFrame(
    np.random.default_rng(42).standard_normal((len(members), 50)),
    columns=[f"noise_{i}" for i in range(50)],
)
noisy = pd.concat([members, noise], axis=1)
noisy_numeric = NUMERIC + list(noise.columns)

with_noise = cross_val_score(
    Pipeline([("prep", prep(noisy_numeric)), ("knn", KNeighborsClassifier(15))]),
    noisy,
    y,
    cv=cv,
).mean()
filtered = cross_val_score(
    Pipeline(
        [
            ("prep", prep(noisy_numeric)),
            ("select", SelectKBest(f_classif, k=10)),
            ("knn", KNeighborsClassifier(15)),
        ]
    ),
    noisy,
    y,
    cv=cv,
).mean()

results = {
    "All 17 columns": baseline,
    "Best k columns, tuned (nested)": nested.mean(),
    "Adding 50 random columns": with_noise,
    "Same, keeping the best 10": filtered,
}
fig, ax = plt.subplots(figsize=(7, 2.4))
names = list(results)
ax.scatter(
    list(results.values()), names, s=70, zorder=3, color=[BLUE, BLUE, RED, GREEN]
)
for v, n_ in zip(results.values(), names):
    ax.text(v, n_, f"   {v:.1%}", va="center", color=GREY)
ax.invert_yaxis()
ax.set_xlim(0.76, 0.86)
ax.set_xlabel("Accuracy, KNN k = 15 (cross-validation)")
percent(ax, "x")
plt.show()

# %% [markdown]
# The 50 useless columns cost KNN almost 4 points (78.9%); the filter
# brings most of them back (81.3%). Selection pays off when there are **many** columns and many
# are irrelevant: texts, genes, sensors, exports of every field of a
# database.
#
# ### 3.2 Choosing the score too
#
# One pipeline can only use one score, but which one is also a
# hyper-parameter. The search tries every combination of score and $k$:

# %%
both = GridSearchCV(
    Pipeline(
        [
            ("prep", prep(noisy_numeric)),
            ("select", SelectKBest()),
            ("knn", KNeighborsClassifier(15)),
        ]
    ),
    {
        "select__score_func": [f_classif, mutual_info_classif],
        "select__k": [5, 10, 15, 20],
    },
    cv=KFold(n_splits=3, shuffle=True, random_state=42),
)
both.fit(noisy, y)
grid = pd.DataFrame(both.cv_results_)
grid["score"] = grid["param_select__score_func"].map(lambda f: f.__name__)
print(
    grid.pivot(
        index="score", columns="param_select__k", values="mean_test_score"
    ).round(3)
)
print(
    "Best:",
    both.best_params_["select__score_func"].__name__,
    both.best_params_["select__k"],
)

# %% [markdown]
# Both scores find the useful columns among the noise; the F-score is
# faster. (To estimate the result honestly, nest the search, as in 3.)

# %% [markdown]
# ### 3.3 What filters miss
#
# **Redundancy.** Each column is scored alone, so two columns that say the
# same thing both score high. `contract` (68.0) and `monthly_fee` (64.8):
# monthly members pay more, so the fee says much the same as the contract.

# %%
fee = members.groupby("contract")["monthly_fee"].mean()
print(fee.round(1))
fig, ax = plt.subplots(figsize=(6, 2.4))
for row, (contract, colour) in enumerate([("annual", BLUE), ("monthly", ORANGE)]):
    values = members.loc[members["contract"] == contract, "monthly_fee"]
    ax.scatter(
        values,
        row + np.random.default_rng(row).uniform(-0.2, 0.2, len(values)),
        s=6,
        color=colour,
        alpha=0.4,
    )
ax.set_yticks([0, 1], ["annual", "monthly"])
ax.set_xlabel("Monthly fee (€)")
ax.set_title("The fee almost tells the contract")
plt.show()

# %% [markdown]
# **Interaction.** Some columns say little alone and a lot together.
# Made-up data (the figure of the slides): two long, parallel clouds. In
# each column alone, the two classes overlap almost completely; together,
# a diagonal line separates them.

# %%
rng = np.random.default_rng(3)
t = rng.normal(0, 1.6, (2, 300))
class_a = np.c_[
    t[0] - 0.45 + rng.normal(0, 0.25, 300), t[0] + 0.45 + rng.normal(0, 0.25, 300)
]
class_b = np.c_[
    t[1] + 0.45 + rng.normal(0, 0.25, 300), t[1] - 0.45 + rng.normal(0, 0.25, 300)
]
X_pair = np.vstack([class_a, class_b])
y_pair = np.repeat(["A", "B"], 300)

fig, axes = plt.subplots(
    1, 3, figsize=(10, 3), gridspec_kw={"width_ratios": [1, 1, 1.1]}
)
bins = np.linspace(-5, 5, 26)
for i, ax in enumerate(axes[:2]):
    ax.hist(class_a[:, i], bins, color=BLUE, alpha=0.6, label="class A")
    ax.hist(class_b[:, i], bins, color=ORANGE, alpha=0.6, label="class B")
    ax.set_title(f"x{i + 1} alone")
    ax.set_yticks([])
axes[0].legend(fontsize=8)
axes[2].scatter(*class_a.T, s=6, color=BLUE)
axes[2].scatter(*class_b.T, s=6, color=ORANGE, marker="^")
axes[2].plot([-5, 5], [-5, 5], color=GREY, ls="--")
axes[2].set_aspect("equal")
axes[2].set_title("Together")
plt.tight_layout()
plt.show()

alone = [
    cross_val_score(KNeighborsClassifier(15), X_pair[:, [i]], y_pair, cv=cv).mean()
    for i in range(2)
]
together = cross_val_score(KNeighborsClassifier(15), X_pair, y_pair, cv=cv).mean()
print(
    f"KNN with x1 alone {alone[0]:.0%}, x2 alone {alone[1]:.0%}, together {together:.0%}"
)

# %% [markdown]
# Alone, each column is little better than a coin toss (50%); together,
# almost perfect. A filter judges each column alone, so it sees two weak
# columns and may drop them in favour of others. To see interactions, the
# method must judge columns **together**: that is what wrappers do.

# %% [markdown]
# ## 4. Wrapper methods
#
# A **wrapper** scores *groups* of columns by training the model with each
# group and measuring it with cross-validation. With 9 attributes there are
# $2^9 = 512$ possible groups; with 30, about a billion. Trying them all is
# impossible, so we search **greedily**: one attribute at a time.
#
# ### 4.1 Forward selection, by hand
#
# 1. Start with no attributes.
# 2. Try adding each attribute not yet chosen; measure each try.
# 3. Keep the one that gave the best result.
# 4. Repeat.
#
# Like picking a five-a-side team: first the best player, then the best
# partner *for that player*, and so on. We work with the 9 original
# attributes (a categorical one enters with all its one-hot columns), so
# the pipeline is rebuilt for each group with `prep(...)`.
#
# A wrapper works with any model. Here we use a **logistic regression**
# instead of KNN, for a practical reason: with so few, whole-numbered
# attributes, many members are at exactly the same distance, and which of
# them enter the 15 neighbours depends on the computer. The steps would
# change from one machine to another (try `contract` alone with KNN: 15
# neighbours, all at distance 0).

# %%
chosen, steps = [], []
candidates = NUMERIC + CATEGORICAL
while len(chosen) < len(candidates):
    best_attribute, best_score = None, -1
    for attribute in candidates:
        if attribute in chosen:
            continue
        group = chosen + [attribute]  # the attributes chosen so far, plus this one
        model = Pipeline(
            [
                (
                    "prep",
                    prep(
                        [c for c in group if c in NUMERIC],
                        [c for c in group if c in CATEGORICAL],
                    ),
                ),
                ("logreg", LogisticRegression(max_iter=1000)),
            ]
        )
        score = cross_val_score(model, members, y, cv=cv).mean()
        if score > best_score:
            best_attribute, best_score = attribute, score
    chosen.append(best_attribute)
    steps.append(best_score)
    print(f"Step {len(chosen)}: adds {best_attribute:22} {best_score:.1%}")

# %%
fig, ax = plt.subplots(figsize=(7.5, 3.2))
ax.plot(range(1, 10), steps, color=BLUE, marker="o")
best_step = int(np.argmax(steps)) + 1
ax.scatter([best_step], [max(steps)], s=120, color=RED, zorder=3)
ax.axhline(steps[-1], color=GREY, ls="--", lw=1)
ax.text(9, steps[-1] - 0.004, "all 9 attributes", ha="right", va="top", color=GREY)
ax.set_xticks(
    range(1, 10), [f"+{a}" for a in chosen], rotation=35, ha="right", fontsize=8
)
ax.set_ylabel("Accuracy (cross-validation)")
ax.set_title("Forward selection, step by step")
percent(ax)
plt.show()

# %% [markdown]
# - The rule "stop when it does not improve" stops at step 7 (a tie): 6 of
#   the 9 attributes give 83.8%, more than all 9 (83.4%). And the attribute
#   that enters at the tie is `signup_weekday`, which should not matter.
# - `contract` adds only 0.3 points: once `monthly_fee` is in, it is almost
#   **redundant** (the fee depends on the contract). The wrapper sees the
#   redundancy that the filter missed.
# - Careful with the 83.8%: we chose the best of 9 steps with the same
#   cross-validation, so it is **optimistic** (topic 03.1). An honest
#   number needs nesting, next.
#
# ### 4.2 The same with scikit-learn
#
# `SequentialFeatureSelector` (SFS) does this search. It works on the
# columns that reach it, so inside the pipeline it chooses among the 17
# columns after encoding. Its own cross-validation (`cv=3`) judges each
# try. As a pipeline step, an outer cross-validation gives an honest
# estimate.

# %%
from sklearn.feature_selection import SequentialFeatureSelector

wrapper = Pipeline(
    [
        ("prep", prep()),
        (
            "select",
            SequentialFeatureSelector(
                LogisticRegression(max_iter=1000),
                n_features_to_select=5,
                direction="forward",
                cv=KFold(n_splits=3, shuffle=True, random_state=42),
            ),
        ),
        ("logreg", LogisticRegression(max_iter=1000)),
    ]
)
honest = cross_val_score(wrapper, members, y, cv=cv)  # one full search per fold
wrapper.fit(members, y)
print(f"Nested estimate with 5 columns: {honest.mean():.1%}")
print(wrapper[:2].get_feature_names_out())

# %% [markdown]
# The honest estimate (82.8%) is lower than the 83.8% of 4.1: part of that
# was the luck of choosing on the same data. And it is below the 83.4% with
# all 9 attributes, so on Overfit Gym the gain is a simpler model (5
# columns of 17), not a better one. Notice Monday among the 5 columns kept:
# with all the data, the search found that one useful, probably by luck,
# the same Monday that scored by luck in section 2.3.
#
# > **Careful.** Wrappers are slow: every try trains models. Here, about
# > 70 tries per search times 3 folds, times 5 outer folds. With hundreds
# > of columns, start with a filter to cut them down.

# %% [markdown]
# ## 5. In practice
#
# > **Good practice.** Selection is one more step of the pipeline, fitted
# > on the training part of each fold, and the number of columns is tuned
# > with the search. Selecting with all the data before splitting leaks
# > the test (the 5000 random columns of topic 03.2: 77% instead of 49%).
#
# | | Filter | Wrapper |
# |---|---|---|
# | Judges | each column alone | groups of columns, with the model |
# | Speed | very fast | slow |
# | Redundancy, interaction | misses them | sees them |
# | In scikit-learn | `SelectKBest` | `SequentialFeatureSelector` |
#
# Some models select on their own: a shallow tree uses only the columns
# it needs, and a linear model with a *Lasso* penalty pushes the weights
# of useless columns to zero.

# %% [markdown]
# ## 6. Exercises
#
# Each exercise comes with a skeleton: fill in the lines marked `TODO`.
#
# ### Exercise 1: an honest number for 3.2
#
# Nest the search of section 3.2 (score and $k$, on the noisy data) inside
# an outer cross-validation, as in section 3. Is the estimate close to the
# inner result?

# %%
# Exercise 1
outer_scores = None  # TODO: cross_val_score(both, noisy, y, cv=cv)
# TODO: print the mean


# %% [markdown]
# ### Exercise 2: backward elimination on the noisy data
#
# Use `SequentialFeatureSelector` with `direction="backward"` on the noisy
# data of section 3.1, keeping 10 columns, and compare with the filter
# (81.3%). Warning: with 67 columns it is slow (a few minutes). Which
# columns survive? Are there random ones among them?

# %%
# Exercise 2
backward = None  # TODO: the pipeline of 4.2 with prep(noisy_numeric),
#                         n_features_to_select=10, direction="backward",
#                         and KNeighborsClassifier(15) in both places, to
#                         compare with the filter (noise has no ties)
# TODO: fit it on noisy, y and print backward[:2].get_feature_names_out()


# %% [markdown]
# ### Exercise 3: does a tree care about random columns?
#
# Repeat the comparison of section 3.1 with a `DecisionTreeClassifier(max_depth=3)`
# instead of KNN: all columns, and with 50 random columns. Does the tree
# lose as much as KNN? Why? (Hint: topic 02.3, which columns does a
# shallow tree use?)

# %%
# Exercise 3
from sklearn.tree import DecisionTreeClassifier

tree = DecisionTreeClassifier(max_depth=3, random_state=42)
# TODO: cross_val_score of Pipeline([("prep", prep()), ("tree", tree)]) on members, y
# TODO: the same with prep(noisy_numeric) on noisy, y


# %% [markdown]
# ## Summary
#
# - Irrelevant and redundant columns slow learning and can cause
#   overfitting, especially for distance-based models like KNN.
# - **Filters** score each column alone: fast, but blind to redundancy and
#   interaction, and fooled by luck when there are many columns.
# - **Wrappers** judge groups of columns with the model: they see
#   redundancy and interaction, at a much higher cost.
# - Selection is a **step of the pipeline**, and the number of columns a
#   **hyper-parameter** of the search. Evaluate it nested.
