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
# # 02.1 · Basic concepts and KNN
#
# **Machine Learning for Business Decision Making** · Universidad Carlos III de Madrid
#
# [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lpgonzalez/mlfbdm-slides/blob/main/notebooks/02.1-knn.ipynb)
#
# Companion notebook to the slides of **topic 02.1**. Run it cell by cell
# and read the comments: they are the reference code for your exercises.
#
# **What you will practise**
#
# 1. Loading a dataset and naming its parts: instances, attributes, target.
# 2. Training a KNN classifier and predicting new cases.
# 3. Why the attributes must be **scaled** before KNN.
# 4. How the number of neighbours $k$ changes the model.
# 5. KNN for regression.
#
# > **Good practice.** Every cell that uses randomness gets a fixed seed
# > (`random_state=42`), so that you, your classmates and the teacher get
# > the same numbers.

# %% [markdown]
# ## 0. Setup
#
# The course datasets live in the public repository of the course. The
# helper below reads them from there, or from your own copy if you
# downloaded the repository.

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
# ## 1. A first look: the iris flowers
#
# Before our own data, the most famous dataset in machine learning: 150
# iris flowers of three species, measured by the botanist Edgar Anderson
# and made popular by the statistician Ronald Fisher in 1936.
#
# | *Iris setosa* | *Iris versicolor* | *Iris virginica* |
# |:---:|:---:|:---:|
# | <img src="image:iris-setosa.jpg" alt="Iris setosa" width="200"> | <img src="image:iris-versicolor.jpg" alt="Iris versicolor" width="200"> | <img src="image:iris-virginica.jpg" alt="Iris virginica" width="200"> |
#
# <small>Photos from Wikimedia Commons, the ones used in Wikipedia's article on
# this dataset. Authors and licences on each file page:
# [setosa](https://commons.wikimedia.org/wiki/File:Kosaciec_szczecinkowaty_Iris_setosa.jpg),
# [versicolor](https://commons.wikimedia.org/wiki/File:Iris_versicolor_3.jpg),
# [virginica](https://commons.wikimedia.org/wiki/File:Iris_virginica.jpg).</small>
#
# Four **attributes** per flower (length and width of the sepal and of the
# petal, in cm) and one **target**: the species.

# %%
from sklearn.datasets import load_iris

iris = load_iris(as_frame=True)  # comes with scikit-learn, no download needed
# The species comes as a number (0, 1, 2); we add its name, easier to read.
flowers = iris.frame.assign(species=iris.target_names[iris.target])
flowers.sample(5, random_state=42)  # five flowers at random

# %% [markdown]
# With only two attributes we can **see** the data: each flower is a point,
# and each species forms its own cloud. That picture is the *feature space*.

# %%
fig, ax = plt.subplots(figsize=(5, 3.5))
for species, group in flowers.groupby("species"):  # one colour per species
    ax.scatter(
        group["petal length (cm)"], group["petal width (cm)"], s=18, label=species
    )
# the one to classify
ax.scatter(4.9, 1.6, s=150, marker="*", color="black", label="new flower")
ax.set_xlabel("Petal length (cm)")
ax.set_ylabel("Petal width (cm)")
ax.legend()
plt.show()

# %% [markdown]
# A new flower (the star) has petals of 4.9 × 1.6 cm. Which species is it?
# KNN looks at the $k$ closest flowers and lets them vote.

# %%
from sklearn.neighbors import KNeighborsClassifier

# attributes (what we measure)
X_iris = flowers[["petal length (cm)", "petal width (cm)"]]
y_iris = flowers["species"]  # class (what we want to predict)

knn = KNeighborsClassifier(n_neighbors=5)  # 1. choose the model
knn.fit(X_iris, y_iris)  # 2. train: KNN just stores the data

# The new flower, in a table with the same columns as the training data.
new_flower = pd.DataFrame([[4.9, 1.6]], columns=X_iris.columns)
print(knn.predict(new_flower))  # 3. predict
# Share of each species among the 5 neighbours, in the order of knn.classes_.
print(knn.predict_proba(new_flower).round(2), knn.classes_)

# %% [markdown]
# `predict_proba` shows the vote: the share of the 5 neighbours of each
# species. Every model in scikit-learn follows the same three steps:
# create, `fit`, `predict`.

# %% [markdown]
# ## 2. Our data: the members of Overfit Gym
#
# From now on, the dataset of the course: 1000 members of a gym, and
# whether they cancelled their membership (`churn`).

# %%
gym = load("churn")
print(gym.shape)  # (instances, columns)
gym.head()  # the first five rows

# %% [markdown]
# ## 3. Exploratory data analysis (EDA)
#
# Before any model, *look* at the data. Five questions, always in this
# order:
#
# 1. **How big is it?** Rows and columns.
# 2. **What is each column?** Its type, and its role: identifier,
#    attribute or target.
# 3. **What do we want to predict?** A category means *classification*; a
#    number, *regression*.
# 4. **Is anything missing?**
# 5. **How are the values spread, and how do they relate to the target?**

# %% [markdown]
# ### 3.1 Size and types

# %%
print(f"{gym.shape[0]} instances (rows), {gym.shape[1]} columns")
gym.dtypes  # the type of each column: numbers (int64, float64) or text (object)

# %% [markdown]
# - Each **row** is a member: an *instance*.
# - `customer_id` is an **identifier**: it names the member, it says
#   nothing about them. It must never be used to predict.
# - `churn` is the **target**. The rest are **attributes**: numbers
#   (`float64`, `int64`) or text (`str`), which here means *categories*.

# %%
numeric = gym.select_dtypes("number").columns.tolist()
# Text columns, except the identifier (no information) and the class itself.
categorical = [
    c
    for c in gym.select_dtypes(exclude="number").columns
    if c not in ("customer_id", "churn")
]
print("Numeric:    ", numeric)
print("Categorical:", categorical)

# %% [markdown]
# ### 3.2 The target: classification or regression?

# %%
print(gym["churn"].unique())  # the values the class takes: two, so classification
counts = gym["churn"].value_counts()  # how many members of each class
counts.plot.bar(color=[BLUE, ORANGE], figsize=(3.5, 2.5), rot=0, title="churn")
plt.show()
print((counts / len(gym)).round(3))  # the same, as shares of the total

# %% [markdown]
# Two values, `yes` and `no`: a **category**, so this is
# **classification** (binary: two classes). 77% of the members stay: a
# model that always says "stays" is already right 77% of the time. Any
# real model must beat that number.

# %% [markdown]
# ### 3.3 Missing values

# %%
missing = gym.isna().sum()  # empty cells in each column
missing[missing > 0]  # only the columns that have some

# %% [markdown]
# Only `age` has gaps, 52 of 1000. Most models refuse missing values: we
# leave `age` out today, and learn to fill gaps in topic 03.2.
#
# ### 3.4 Numeric attributes: their spread, by class
#
# One histogram per attribute, members who stay in blue and members who
# cancel in orange. Each colour is drawn as a *proportion* of its own
# class (`density=True`), so the two can be compared although there are
# three times more members who stay. If the two colours sit in different
# places, the attribute helps to predict.

# %%
fig, axes = plt.subplots(2, 3, figsize=(11, 5.5))
for ax, col in zip(axes.flat, numeric):  # one small plot per numeric attribute
    for label, colour in [("no", BLUE), ("yes", ORANGE)]:  # stays, then cancels
        ax.hist(
            gym.loc[gym["churn"] == label, col].dropna(),
            bins=20,
            alpha=0.6,
            color=colour,
            label=f"churn = {label}",
            density=True,
        )
        # density=True: same total area for both classes, though "yes" has fewer members
    ax.set_title(col)
axes.flat[0].legend()
fig.tight_layout()
plt.show()

# %% [markdown]
# - `days_since_last_visit` and `visits_per_week` separate the classes
#   clearly: members who stopped coming cancel.
# - `age` looks the same in both colours: probably useless.
# - The scales are very different: tens of euros, hundreds of days,
#   a few visits. Remember this for KNN (section 5).
#
# `describe()` gives the same in numbers:

# %%
gym[numeric].describe().round(1)  # count, mean, spread and quartiles of each column

# %% [markdown]
# ### 3.5 Categorical attributes: the share of cancellations

# %%
fig, axes = plt.subplots(1, 3, figsize=(11, 3))
for ax, col in zip(axes, categorical):
    # For each value of the column, the share of members who cancel.
    rate = gym.groupby(col)["churn"].apply(lambda s: (s == "yes").mean())
    rate.sort_values().plot.barh(ax=ax, color=ORANGE)
    ax.axvline((gym["churn"] == "yes").mean(), color=GREY, ls="--")  # the overall rate
    ax.set_title(f"Cancel rate by {col}")
fig.tight_layout()
plt.show()

# %% [markdown]
# The dashed line is the overall rate (23%).
#
# - Monthly contracts cancel three times more than annual ones: a strong
#   clue.
# - The weekday of sign-up seems to vary (Monday 31%, Tuesday 15%), but
#   each weekday has only about 140 members: with so few, differences of
#   this size appear by chance. Topic 05.1 checks it properly.
#
# > **Careful.** A bar chart of rates hides how many members are behind
# > each bar. Always check the counts: `gym[col].value_counts()`.
#
# > **Good practice.** Write down what you see before modelling: which
# > attributes look useful, which need care (gaps, categories, very
# > different scales). The model should confirm or correct those
# > intuitions, not replace them.

# %% [markdown]
# For now we use only numeric attributes with no missing values (the rest
# need preprocessing, topic 03.2). By convention, `X` holds the attributes
# and `y` the target.

# %%
cols = [
    "tenure_months",
    "monthly_fee",
    "visits_per_week",
    "days_since_last_visit",
    "complaints_3m",
]
X = gym[cols]  # attributes
y = gym["churn"]  # class

# %% [markdown]
# ## 4. KNN by hand, then with scikit-learn
#
# A new member: 3 months enrolled, 49 € a month, half a visit a week, 40
# days without coming and 2 complaints. We compute the Euclidean distance
# to every member, by hand.

# %%
# A new member: 3 months, 49 euros a month, half a visit a week, 40 days
# without coming, 2 complaints.
new = pd.DataFrame([[3, 49.0, 0.5, 40, 2]], columns=cols)

# Euclidean distance from the new member to every member: subtract, square,
# add up the columns and take the square root.
distances = np.sqrt(((X - new.iloc[0]) ** 2).sum(axis=1))
nearest = distances.nsmallest(15).index  # the 15 closest members
print(y[nearest].value_counts())  # the vote: the majority class wins

# %% [markdown]
# The 15 nearest members vote. But look at the distance: `monthly_fee`
# and `days_since_last_visit` have big numbers, `visits_per_week` small
# ones. The attributes with large numbers decide almost alone.

# %% [markdown]
# ## 5. Scaling
#
# Standardising gives every attribute mean 0 and standard deviation 1. A
# **pipeline** chains the scaler and the model, so that the scaler learns
# its means only from the training data.

# %%
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Cross-validation in 5 parts (explained in topic 02.2); random_state fixes
# how the members are shuffled, so the result is the same every time.
cv = KFold(n_splits=5, shuffle=True, random_state=42)

raw = KNeighborsClassifier(n_neighbors=15)
# A pipeline: first standardise every attribute, then KNN.
scaled = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15))

print(f"Without scaling: {cross_val_score(raw, X, y, cv=cv).mean():.3f}")
print(f"Standardised:    {cross_val_score(scaled, X, y, cv=cv).mean():.3f}")

# %% [markdown]
# `cross_val_score` measures the accuracy on members the model has not
# seen. How it works is the subject of topic 02.2; for now, read it as
# "share of members predicted right".
#
# > **Good practice.** With KNN, always scale. Put the scaler *inside* the
# > pipeline, never before splitting the data.

# %% [markdown]
# ## 6. Choosing $k$
#
# ### 6.1 First, the number to beat
#
# Imagine the laziest possible "model": it ignores every attribute and
# answers **"stays"** for every member. It needs no training and no $k$.
# How often is it right? Exactly as often as members stay: 771 of 1000.
# scikit-learn has it ready, as `DummyClassifier`:

# %%
from sklearn.dummy import DummyClassifier

lazy = DummyClassifier(strategy="most_frequent")  # always the most common class
baseline = cross_val_score(lazy, X, y, cv=cv).mean()
print(f'Always "stays": {baseline:.3f}')

# %% [markdown]
# This number is **not** the best accuracy we can reach: it is the
# **minimum worth anything**. A model that does not beat it has learnt
# nothing useful from the attributes. It is not chosen and does not
# depend on $k$: it comes from the data (the share of the majority class).
#
# ### 6.2 Now, KNN for several values of $k$

# %%
ks = [1, 3, 5, 9, 15, 25, 51, 101, 201]  # odd, so the vote cannot tie
scores = [
    cross_val_score(
        make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k)),
        X,
        y,
        cv=cv,
    ).mean()
    for k in ks
]

fig, ax = plt.subplots(figsize=(6, 3.2))
ax.plot(ks, scores, "o-", color=BLUE, label="KNN, accuracy for each k")
ax.axhline(
    baseline, ls="--", color=GREY, label=f'reference: always "stays" ({baseline:.1%})'
)
ax.set_xscale("log")  # k goes from 1 to 201: a log scale spreads the small values
ax.set_xticks(ks, [str(k) for k in ks])
ax.minorticks_off()
ax.set_xlabel("k (number of neighbours, log scale)")
ax.set_ylabel("Accuracy")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncols=2, frameon=False)
plt.show()

# %% [markdown]
# How to read it:
#
# - The **dashed line** is the lazy model of 6.1: flat, because it does
#   not use $k$ at all. Above it, KNN is learning something; below it,
#   KNN is worse than not trying.
# - The **curve** is KNN. With $k = 1$ each member copies its single
#   nearest neighbour, noise included: it does *worse* than the reference.
#   Around $k = 15$ it is best.
# - With very large $k$ the neighbourhood becomes most of the gym, the
#   vote is always "stays", and the curve falls **towards the dashed
#   line**. With $k = 1000$ it would be exactly on it.
# - Choosing $k$ properly, without fooling ourselves, is topic 03.1.

# %% [markdown]
# ## 7. Other distances and weights
#
# `metric` changes what "close" means; `weights="distance"` gives closer
# neighbours more say.

# %%
# Default KNN, then Manhattan distance, then votes weighted by distance.
for params in [{}, {"metric": "manhattan"}, {"weights": "distance"}]:
    # **params passes the dictionary as arguments: metric="manhattan", and so on.
    model = make_pipeline(
        StandardScaler(), KNeighborsClassifier(n_neighbors=15, **params)
    )
    print(f"{str(params):25} {cross_val_score(model, X, y, cv=cv).mean():.3f}")

# %% [markdown]
# ## 8. The final model, and a prediction
#
# Once evaluated, the model we use is trained with **all** the data.

# %%
final = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15))
final.fit(X, y)  # with all the members
print(final.predict(new), final.predict_proba(new).round(2), final.classes_)

# %% [markdown]
# ## 9. KNN for regression: Gradient Falls
#
# Now the target is a number: the monthly rent of 800 flats. The
# prediction is the **average** of the neighbours' rents.

# %%
rents = load("rents")
rents.head()  # the target, rent_eur, is a number: regression

# %%
from sklearn.neighbors import KNeighborsRegressor

num = ["size_m2", "distance_centre_km", "rooms", "floor", "year_built"]
# KNeighborsRegressor predicts the mean rent of the 5 nearest flats.
reg = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5))
# scikit-learn gives errors with a minus sign (it always maximises): we flip it.
mae = -cross_val_score(
    reg, rents[num], rents["rent_eur"], cv=cv, scoring="neg_mean_absolute_error"
).mean()
print(f"Mean absolute error: {mae:.0f} €")

# %% [markdown]
# On average, the prediction is this far from the real rent. Measuring
# regression errors is part of topic 02.2.

# %% [markdown]
# ## 10. Exercises
#
# Each exercise comes with a skeleton: fill in the lines marked `TODO`.
# The code you need is in the sections above; copy it and adapt it.
#
# ### Exercise 1: regression without scaling
#
# Repeat section 9 **without** `StandardScaler`. Which attribute
# dominates the distance (look at the scales with `describe()`), and what
# happens to the error?

# %%
# Exercise 1
reg_raw = KNeighborsRegressor(n_neighbors=5)  # no scaler this time
mae_raw = -cross_val_score(
    reg_raw, rents[num], rents["rent_eur"], cv=cv, scoring="neg_mean_absolute_error"
).mean()
print(f"Without scaling: {mae_raw:.0f} €   (scaled: {mae:.0f} €)")

# TODO: print the description of the attributes, rents[num].describe(),
# and find the one with the largest numbers.


# %% [markdown]
# ### Exercise 2: choosing $k$ for the rents
#
# Compute the mean absolute error for several values of $k$ and plot it,
# as in section 6. Which $k$ gives the smallest error?

# %%
# Exercise 2
ks = [1, 2, 3, 5, 8, 13, 21, 34]
errors = []
for k in ks:
    # TODO: a pipeline with StandardScaler and KNeighborsRegressor(n_neighbors=k)
    model = None
    # TODO: compute the error with cross_val_score, as in section 9,
    # and add it to the list with errors.append(...)

# TODO: plot errors against ks (plt.plot), with labels on both axes


# %% [markdown]
# ### Exercise 3: one more attribute
#
# Add `age` to the attributes of Overfit Gym and run the scaled KNN of
# section 5 again. It fails: read the error message. Why? (Hint: section
# 3.3.) As a first fix, drop the members with no age and try again.

# %%
# Exercise 3
cols_age = cols + ["age"]
complete = gym.dropna(subset=["age"])  # members with a known age
print(f"{len(complete)} members with a known age")

# TODO: build X_age and y_age from `complete`, then measure the scaled KNN
# with cross_val_score, as in section 5. Is it better or worse than before?


# %% [markdown]
# ## Summary
#
# - Rows are **instances**, columns **attributes**, and the **target** is
#   the column to predict.
# - KNN stores the data and predicts from the $k$ most similar instances:
#   majority vote, or average.
# - **Scale** inside a pipeline; choose $k$ by measuring on unseen data.
