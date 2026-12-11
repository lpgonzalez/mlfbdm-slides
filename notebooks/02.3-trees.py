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
# # 02.3 · Decision trees
#
# **Machine Learning for Business Decision Making** · Universidad Carlos III de Madrid
#
# [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lpgonzalez/mlfbdm-slides/blob/main/notebooks/02.3-trees.ipynb)
#
# Companion notebook to the slides of **topic 02.3**. Run it cell by cell
# and read the comments: they are the reference code for your exercises.
#
# **What you will practise**
#
# 1. Building a tree **by hand** on play tennis: entropy and information
#    gain.
# 2. The same tree with scikit-learn, drawn and read as rules.
# 3. A tree on Overfit Gym: what it finds, and the boxes it draws.
# 4. Why a deeper tree is not a better tree.
# 5. Regression trees on Gradient Falls, and model trees.
# 6. KNN or tree: measuring both the same way.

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
# ## 1. Play tennis, by hand
#
# Fourteen days: the weather, and whether tennis was played. Small enough
# to build a tree with pencil and paper, and we will do it in code, step
# by step.

# %%
tennis = load("tennis")
tennis  # 14 rows: we can look at all of them

# %% [markdown]
# Two categorical attributes (`sky`, `windy`), two numeric ones
# (`temperature` in degrees Fahrenheit, `humidity` in %), and the class,
# `play`. Nine days yes, five days no.
#
# ### 1.1 Measuring how mixed a group is
#
# A tree looks for questions that leave **pure** groups (all yes, or all
# no). Three ways to measure how mixed a group is, where $p$ is the share
# of one class:
#
# - **Entropy**: $H = -p \log_2 p - (1-p) \log_2 (1-p)$
# - **Gini**: $1 - \sum_c p_c^2$
# - **Misclassification error**: $1 - \max_c p_c$
#
# All three are 0 when the group is pure and largest at 50/50:


# %%
def entropy(labels):
    """Entropy of a group of labels, in bits. 0 = pure, 1 = half and half."""
    shares = pd.Series(labels).value_counts(normalize=True)  # share of each class
    return float(-(shares * np.log2(shares)).sum())  # classes absent: not counted


def gini(labels):
    """Gini impurity: the chance that two labels drawn at random differ."""
    shares = pd.Series(labels).value_counts(normalize=True)
    return float(1 - (shares**2).sum())


p = np.linspace(0.001, 0.999, 200)  # share of one class, from almost 0 to almost 1
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.plot(p, -p * np.log2(p) - (1 - p) * np.log2(1 - p), label="Entropy")
ax.plot(p, 1 - p**2 - (1 - p) ** 2, label="Gini")
ax.plot(p, 1 - np.maximum(p, 1 - p), label="Misclassification error")
ax.set_xlabel("Share of one class in the group (p)")
ax.set_ylabel("Impurity")
ax.set_title("Pure at the ends, most mixed at 50/50")
ax.legend()
plt.show()

print(f"All 14 days (9 yes, 5 no): entropy {entropy(tennis['play']):.3f}")

# %% [markdown]
# ### 1.2 The entropy of a split
#
# A question splits the days into branches. The split is as good as the
# **weighted average** of the entropies of its branches, each weighing its
# share of the days.


# %%
def split_entropy(data, column, target="play"):
    """Weighted entropy of the branches made by each value of `column`."""
    total = len(data)
    return sum(
        len(branch) / total * entropy(branch[target])
        for _, branch in data.groupby(column)
    )


# What each branch of "Sky?" receives:
print(tennis.groupby("sky")["play"].value_counts().unstack(fill_value=0))
print(
    f"\nWeighted entropy after asking about the sky: {split_entropy(tennis, 'sky'):.3f}"
)

# %% [markdown]
# Sunny (2 yes, 3 no) and rainy (3 yes, 2 no) are mixed; overcast (4 yes)
# is pure. Weighted: $\frac{5}{14} 0.971 + \frac{4}{14} 0 + \frac{5}{14} 0.971 = 0.694$.
#
# ### 1.3 Numeric attributes: choosing a threshold
#
# A numeric attribute becomes a yes/no question, "$\le X$?". We try a
# threshold halfway between each pair of consecutive values and keep the
# one with the lowest weighted entropy.


# %%
def best_threshold(data, column, target="play"):
    """The threshold of `column` with the lowest weighted entropy."""
    values = np.sort(data[column].unique())
    candidates = (values[:-1] + values[1:]) / 2  # midpoints, as scikit-learn does
    scores = [
        split_entropy(data.assign(below=data[column] <= t), "below", target)
        for t in candidates
    ]
    best = int(np.argmin(scores))
    return candidates[best], scores[best], candidates, scores


threshold, score, candidates, scores = best_threshold(tennis, "temperature")
print(f"Temperature: best threshold {threshold}, entropy {score:.3f}")

fig, ax = plt.subplots(figsize=(7, 2.8))
ax.plot(candidates, scores, marker="o", color=BLUE)
ax.scatter([threshold], [score], s=90, color=RED, zorder=3)
ax.set_xlabel("Threshold tried for temperature (F)")
ax.set_ylabel("Weighted entropy")
ax.set_title("Each threshold, and how mixed it leaves the branches")
plt.show()

# %% [markdown]
# ### 1.4 Which question goes at the root?
#
# Now every attribute, each with its best question. The **information
# gain** is the entropy before (0.940) minus the entropy after: the
# higher, the better.

# %%
before = entropy(tennis["play"])
rows = []
for column in ["sky", "humidity", "temperature", "windy"]:
    if pd.api.types.is_numeric_dtype(tennis[column]):  # numeric: the best threshold
        t, after, _, _ = best_threshold(tennis, column)
        question = f"{column} <= {t}?"
    else:  # categorical: one branch per value
        after, question = split_entropy(tennis, column), f"{column}?"
    rows.append(
        {
            "question": question,
            "entropy after": round(after, 3),
            "information gain": round(before - after, 3),
        }
    )
gains = pd.DataFrame(rows).sort_values("information gain", ascending=False)
gains

# %%
fig, ax = plt.subplots(figsize=(7, 2.4))
colours = [RED] + [GREY] * (len(gains) - 1)  # the winner stands out
ax.barh(gains["question"], gains["information gain"], color=colours)
ax.invert_yaxis()  # the best on top
ax.set_xlabel("Information gain (bits)")
ax.set_title("Sky wins the root")
plt.show()

# %% [markdown]
# The sky separates the classes best, so it goes at the root. Then the
# algorithm repeats the same search inside each branch (**recursively**):
#
# - **Overcast**: 4 days, all yes. Pure: a leaf.
# - **Sunny**: 5 days. Humidity $\le 77.5$ gives two pure groups.
# - **Rainy**: 5 days. Windy gives two pure groups.
#
# Let us check the two mixed branches with the same functions:

# %%
for branch in ["sunny", "rainy"]:
    days = tennis[tennis["sky"] == branch]  # only the days of this branch
    t, h, _, _ = best_threshold(days, "humidity")
    print(
        f"{branch:6}  humidity <= {t}: {h:.3f}   windy: {split_entropy(days, 'windy'):.3f}"
    )

# %% [markdown]
# In each branch, one question gives entropy 0: two pure leaves. The tree
# is finished.

# %% [markdown]
# ## 2. The same tree with scikit-learn
#
# scikit-learn's trees (the CART algorithm) need numbers and always ask
# yes/no questions. So the categories become columns of 0 and 1 first,
# one per value (*one-hot encoding*, explained in topic 03.2).

# %%
from matplotlib.colors import to_rgb
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree


def draw_tree(model, names, ax, colours=(BLUE, ORANGE), **options):
    """plot_tree with the colours of the course.

    scikit-learn picks its own colours; here each box takes the colour of
    its majority class (the first class of model.classes_ in blue, the
    second in orange), stronger the purer the box. In a regression tree,
    green, stronger the higher the prediction.
    """
    boxes = plot_tree(
        model,
        feature_names=names,
        filled=True,
        rounded=True,
        fontsize=9,
        ax=ax,
        **options,
    )
    # plot_tree also writes the "True" / "False" labels: keep only the nodes,
    # which come in the same order as the nodes of the tree.
    boxes = [b for b in boxes if "samples" in b.get_text()]
    values = model.tree_.value[:, 0, :]  # per node: class shares, or the prediction
    low, high = values.min(), values.max()
    for box, value in zip(boxes, values):
        if len(value) > 1:  # classification
            n = len(value)
            purity = (value.max() - 1 / n) / (1 - 1 / n)  # 0 = evenly mixed, 1 = pure
            colour = to_rgb(colours[int(value.argmax())])
        else:  # regression
            purity = (value[0] - low) / (high - low)
            colour = to_rgb(GREEN)
        # never full colour, so the black text stays readable
        strength = 0.1 + 0.5 * purity
        fill = [1 - strength * (1 - c) for c in colour]  # mix of white and the colour
        box.get_bbox_patch().set_facecolor(fill)
    return boxes


# sky -> sky_sunny, ...
X_tennis = pd.get_dummies(tennis.drop(columns="play"), dtype=int)
y_tennis = tennis["play"]
print(list(X_tennis.columns))

tennis_tree = DecisionTreeClassifier(criterion="entropy", random_state=42)
tennis_tree.fit(X_tennis, y_tennis)

# %% [markdown]
# Read as text, every path from the root to a leaf is a rule:

# %%
print(export_text(tennis_tree, feature_names=list(X_tennis.columns)))

# %% [markdown]
# And drawn. Each box shows the question, the entropy, how many days reach
# it (`samples`), how many of each class (`value`: no, yes) and the
# majority class. The colour is the class (blue no, orange yes), paler
# when mixed. `draw_tree` is our helper above: `plot_tree` with the colours
# of the course.

# %%
fig, ax = plt.subplots(figsize=(9, 5))
draw_tree(tennis_tree, list(X_tennis.columns), ax, class_names=tennis_tree.classes_)
plt.show()

# %% [markdown]
# It is **not** the tree we built by hand. scikit-learn only asks yes/no
# questions, so at the root it can only isolate one value of the sky:
# "overcast or not?". In the other 10 days (sunny and rainy together) the
# best yes/no question is humidity, and from there it needs temperature
# too.
#
# Both trees get the 14 days right. Which one is better with new days,
# 14 days cannot tell.
#
# > **Note.** A tree is not unique: a different way of asking, or a few
# > days more or less, can give a quite different tree. That is the
# > *instability* of trees, one of their drawbacks (topic 04.2 fixes it
# > by combining many trees).

# %% [markdown]
# ## 3. A tree on Overfit Gym
#
# Back to the gym. We add the contract as a 0/1 column (`monthly`), since
# the tree needs numbers. No scaling: a tree compares each attribute with
# a threshold of its own, never two attributes with each other.

# %%
from sklearn.model_selection import KFold, cross_val_score

gym = load("churn")
gym["monthly"] = (gym["contract"] == "monthly").astype(int)  # 1 = monthly contract
cols = [
    "tenure_months",
    "monthly_fee",
    "visits_per_week",
    "days_since_last_visit",
    "complaints_3m",
    "monthly",
]
X, y = gym[cols], gym["churn"]
cv = KFold(n_splits=5, shuffle=True, random_state=42)  # the same folds as in 02.2

tree = DecisionTreeClassifier(max_depth=2, random_state=42)
print(f"Accuracy, depth 2: {cross_val_score(tree, X, y, cv=cv).mean():.3f}")

tree.fit(X, y)  # the final model, with all the members
print(export_text(tree, feature_names=cols))

# %% [markdown]
# Two leaves say "no" in the same branch. They still help: one is much
# purer than the other. The drawing shows it with the colour and the
# `value` counts:

# %%
fig, ax = plt.subplots(figsize=(10, 4.2))
draw_tree(
    tree, cols, ax, class_names=tree.classes_, proportion=True
)  # proportion: shares instead of counts
plt.show()

# %% [markdown]
# - The first question is about **days since the last visit**: the most
#   useful attribute for this gym.
# - With `proportion=True` each box shows the share of members of each
#   class. The share of "yes" is the cancel rate in that leaf: that is
#   *whom to call first*.
#
# ### 3.1 How much each attribute is used
#
# `feature_importances_` adds up how much each attribute reduced the
# impurity across the tree. A depth-3 tree, to have a few more questions:

# %%
tree3 = DecisionTreeClassifier(max_depth=3, random_state=42).fit(X, y)
importance = pd.Series(tree3.feature_importances_, index=cols).sort_values()

fig, ax = plt.subplots(figsize=(7, 2.8))
ax.barh(importance.index, importance.values, color=BLUE)
ax.set_xlabel("Share of the impurity reduction")
ax.set_title("What the depth-3 tree relies on")
percent(ax, "x")
plt.show()

# %% [markdown]
# An attribute with importance 0 is not used by this tree. That does not
# prove it is useless: another tree, or another model, may need it.
#
# ### 3.2 What a tree does in the feature space
#
# With only two attributes we can draw the regions. Each question cuts
# the plane with a line **parallel to an axis**, so the regions are always
# boxes. The deeper the tree, the more boxes:

# %%
from matplotlib.colors import ListedColormap

two = ["days_since_last_visit", "visits_per_week"]
xx, yy = np.meshgrid(np.linspace(-1, 110, 500), np.linspace(0, 6.2, 300))  # a fine grid
grid_points = pd.DataFrame(np.c_[xx.ravel(), yy.ravel()], columns=two)
pale = ListedColormap(["#D7E8F4", "#FBEBCB"])  # pale blue: stays; pale orange: cancels
stays, cancels = gym[y == "no"], gym[y == "yes"]

fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
for ax, depth in zip(axes, [1, 3, 12]):
    model = DecisionTreeClassifier(max_depth=depth, random_state=42).fit(gym[two], y)
    region = (model.predict(grid_points) == "yes").reshape(xx.shape)  # True = cancels
    ax.contourf(xx, yy, region, levels=[-0.5, 0.5, 1.5], cmap=pale)
    ax.scatter(stays[two[0]], stays[two[1]], s=5, color=BLUE, alpha=0.5)
    ax.scatter(
        cancels[two[0]], cancels[two[1]], s=8, color=ORANGE, marker="^", alpha=0.8
    )
    ax.set_title(f"max_depth = {depth} ({model.get_n_leaves()} leaves)")
    ax.set_xlabel("Days since last visit")
axes[0].set_ylabel("Visits per week")
plt.tight_layout()
plt.show()

# %% [markdown]
# Depth 1 draws one line; depth 12 draws dozens of tiny boxes fencing in
# single members. Is that a better model? Next section.

# %% [markdown]
# ## 4. Deeper is not better
#
# By default, scikit-learn grows the tree until every leaf is pure. We
# measure each depth twice: on the training data, and on new data with
# cross-validation (topic 02.2). `cross_validate` with
# `return_train_score=True` gives both.

# %%
from sklearn.model_selection import cross_validate

depths = range(1, 16)
on_train, on_new = [], []
for depth in depths:
    out = cross_validate(
        DecisionTreeClassifier(max_depth=depth, random_state=42),
        X,
        y,
        cv=cv,
        return_train_score=True,
    )
    on_train.append(out["train_score"].mean())
    on_new.append(out["test_score"].mean())

best = depths[int(np.argmax(on_new))]
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(depths, on_train, color=ORANGE, marker="o", ms=3, label="On the training data")
ax.plot(
    depths, on_new, color=BLUE, marker="s", ms=3, label="On new data (cross-validation)"
)
ax.axhline((y == "no").mean(), color=GREY, ls="--", lw=1)  # always "stays"
ax.annotate(
    f"best: depth {best}, {max(on_new):.1%}",
    xy=(best, max(on_new)),
    xytext=(4, 0.74),
    color=RED,
    arrowprops={"arrowstyle": "->", "color": RED},
)
ax.set_xlabel("max_depth")
ax.set_ylabel("Accuracy")
ax.set_title("The tree memorises as it grows")
percent(ax)
ax.legend(loc="upper left")
plt.show()

# %% [markdown]
# - On the training data, more depth is always better, up to 100%.
# - On new data, the best for this gym is a **single question** (79.9%).
#   Beyond that the tree learns details of these members that do not
#   repeat in new ones.
#
# > **Careful.** With the default values (`max_depth=None`), the tree
# > grows until every leaf is pure: almost always too much. Limit it.
#
# Other hyper-parameters stop it too. `min_samples_leaf` asks every leaf to
# keep a minimum of members, so no leaf is built on 2 or 3 of them:

# %%
for leaf in [1, 5, 20, 50, 100]:
    model = DecisionTreeClassifier(min_samples_leaf=leaf, random_state=42)
    n_leaves = model.fit(X, y).get_n_leaves()  # size of the tree with all the data
    print(
        f"min_samples_leaf = {leaf:3}: {n_leaves:3} leaves, "
        f"accuracy {cross_val_score(model, X, y, cv=cv).mean():.3f}"
    )

# %% [markdown]
# Choosing these values by looking at the cross-validation result is
# slightly optimistic: how to do it properly comes in topic 03.1.

# %% [markdown]
# ## 5. Regression trees: Gradient Falls
#
# A regression tree asks the same kind of questions, but each leaf
# predicts the **average** of the targets that reach it. The best question
# is the one that leaves the most similar values together (lowest
# variance).
#
# First with one attribute, so we can see it: rent from size in one
# district, Kernel Park.

# %%
from sklearn.tree import DecisionTreeRegressor

rents = load("rents")
kernel = rents[rents["district"] == "Kernel Park"]
sizes = pd.DataFrame(
    {"size_m2": np.linspace(kernel["size_m2"].min(), kernel["size_m2"].max(), 600)}
)

fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
for ax, depth in zip(axes, [1, 2, 6]):
    model = DecisionTreeRegressor(max_depth=depth, random_state=42)
    model.fit(kernel[["size_m2"]], kernel["rent_eur"])
    ax.scatter(kernel["size_m2"], kernel["rent_eur"], s=8, color=GREEN, alpha=0.6)
    ax.plot(sizes["size_m2"], model.predict(sizes), color=RED, lw=1.8)  # the prediction
    ax.set_title(f"max_depth = {depth} ({model.get_n_leaves()} leaves)")
    ax.set_xlabel("Size (m²)")
axes[0].set_ylabel("Monthly rent (€)")
plt.tight_layout()
plt.show()

# %% [markdown]
# The prediction is a staircase: each step is a leaf, and its height is
# the average rent of the flats in it.
#
# Now with all the numeric attributes, and `has_lift` as 0/1. A depth-2
# tree, to read it:

# %%
rents["lift"] = (rents["has_lift"] == "yes").astype(int)
num = ["size_m2", "distance_centre_km", "rooms", "floor", "year_built", "lift"]
Xr, yr = rents[num], rents["rent_eur"]

small = DecisionTreeRegressor(max_depth=2, random_state=42).fit(Xr, yr)
fig, ax = plt.subplots(figsize=(10, 3.8))
draw_tree(small, num, ax, precision=1)
plt.show()

# %% [markdown]
# Each leaf shows the average rent (`value`) and how many flats it has
# (`samples`); the darker the green, the higher the rent. The tree found on its own what matters most: **size**, then
# **distance to the centre**. `squared_error` is the variance in the node:
# how spread the rents still are.
#
# The best depth, as in section 4 but with the MAE (lower is better):

# %%
mae_train, mae_new = [], []
for depth in depths:
    out = cross_validate(
        DecisionTreeRegressor(max_depth=depth, random_state=42),
        Xr,
        yr,
        cv=cv,
        scoring="neg_mean_absolute_error",
        return_train_score=True,
    )
    mae_train.append(-out["train_score"].mean())  # minus sign back to positive
    mae_new.append(-out["test_score"].mean())

best_r = depths[int(np.argmin(mae_new))]
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(depths, mae_train, color=ORANGE, marker="o", ms=3, label="On the training data")
ax.plot(
    depths,
    mae_new,
    color=BLUE,
    marker="s",
    ms=3,
    label="On new data (cross-validation)",
)
ax.annotate(
    f"best: depth {best_r}, {min(mae_new):.0f} €",
    xy=(best_r, min(mae_new)),
    xytext=(8.5, 95),
    color=RED,
    arrowprops={"arrowstyle": "->", "color": RED},
)
ax.set_xlabel("max_depth")
ax.set_ylabel("MAE (€)")
ax.set_title("Gradient Falls: error by depth")
ax.legend(loc="upper right")
plt.show()

# %% [markdown]
# Here the best depth is 6, much deeper than for the gym: rents depend on
# several attributes at once, and there are clear patterns to learn. Each
# problem has its own best depth.
#
# ### 5.1 Model trees
#
# A regression tree needs many steps to follow a trend. A **model tree**
# puts a formula in each leaf instead of an average: a straight line
# fitted to its instances. A small made-up example from the slides: data
# miners earn 100 € more per year of age, everybody else 10 €.

# %%
from sklearn.linear_model import LinearRegression

ages = np.arange(20, 51, 5)
salaries = pd.DataFrame(
    {
        "age": np.tile(ages, 2),
        "miner": np.repeat([1, 0], len(ages)),  # 1 = data miner
    }
)
salaries["salary"] = 2000 + (salaries["age"] - 20) * np.where(
    salaries["miner"] == 1, 100, 10
)

# Regression tree, depth 2: an average in each leaf.
reg_tree = DecisionTreeRegressor(max_depth=2, random_state=42)
reg_tree.fit(salaries[["miner", "age"]], salaries["salary"])

# Model tree, by hand: one question (data miner?), then a straight line
# for each branch. scikit-learn has no model trees; M5 and Cubist build them.
lines = {
    m: LinearRegression().fit(g[["age"]], g["salary"])
    for m, g in salaries.groupby("miner")
}

fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
every_age = np.linspace(18, 52, 200)
for ax, title in zip(axes, ["Regression tree (depth 2)", "Model tree"]):
    for miner, colour, label in [(1, BLUE, "Data miners"), (0, ORANGE, "Others")]:
        points = salaries[salaries["miner"] == miner]
        ax.scatter(
            points["age"], points["salary"], s=36, color=colour, label=label, zorder=3
        )
        query = pd.DataFrame({"miner": miner, "age": every_age})
        if title.startswith("Regression"):
            prediction = reg_tree.predict(query)
        else:
            prediction = lines[miner].predict(query[["age"]])
        ax.plot(every_age, prediction, color=colour)
    ax.set_title(title)
    ax.set_xlabel("Age")
axes[0].set_ylabel("Monthly salary (€)")
axes[0].legend(loc="upper left")
plt.tight_layout()
plt.show()

for miner, line in lines.items():
    print(
        f"miner = {miner}: salary = {line.intercept_:.0f} + {line.coef_[0]:.0f} * age"
    )

# %% [markdown]
# The regression tree draws steps, each an average of few people. The model
# tree needs two leaves and makes **no error**, because inside each leaf
# the salary grows in a straight line. (The fitted lines,
# $1800 + 10 \cdot \text{age}$ and $0 + 100 \cdot \text{age}$, are the same
# as $2000 + 10 \cdot (\text{age} - 20)$ and $2000 + 100 \cdot (\text{age} - 20)$
# of the slides, written another way.)

# %% [markdown]
# ## 6. KNN or tree?
#
# Both models measured the same way, with the same folds, against the
# trivial model. On the gym, KNN uses the numeric attributes scaled (topic
# 02.1).

# %%
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

knn_cols = [
    "tenure_months",
    "monthly_fee",
    "visits_per_week",
    "days_since_last_visit",
    "complaints_3m",
]
gym_results = {
    'Always "stays"': cross_val_score(DummyClassifier(), X, y, cv=cv).mean(),
    "Tree, depth 1": cross_val_score(
        DecisionTreeClassifier(max_depth=1, random_state=42), X, y, cv=cv
    ).mean(),
    "KNN, k = 15": cross_val_score(
        make_pipeline(StandardScaler(), KNeighborsClassifier(15)),
        gym[knn_cols],
        y,
        cv=cv,
    ).mean(),
}

knn_num = ["size_m2", "distance_centre_km", "rooms", "floor", "year_built"]
mae = "neg_mean_absolute_error"
rent_results = {
    "Always the mean": -cross_val_score(
        DummyRegressor(), Xr, yr, cv=cv, scoring=mae
    ).mean(),
    "KNN, k = 5": -cross_val_score(
        make_pipeline(StandardScaler(), KNeighborsRegressor(5)),
        rents[knn_num],
        yr,
        cv=cv,
        scoring=mae,
    ).mean(),
    "Tree, depth 6": -cross_val_score(
        DecisionTreeRegressor(max_depth=6, random_state=42), Xr, yr, cv=cv, scoring=mae
    ).mean(),
}


def colour_of(name):
    """The same colour for the same kind of model in both plots."""
    return (
        GREY if name.startswith("Always") else BLUE if name.startswith("KNN") else GREEN
    )


fig, (left, right) = plt.subplots(1, 2, figsize=(10, 2.6))
for ax, results, fmt in [
    (left, gym_results, "{:.1%}"),
    (right, rent_results, "{:.0f} €"),
]:
    names, values = list(results), list(results.values())
    ax.scatter(values, names, s=90, color=[colour_of(n) for n in names], zorder=3)
    for v, n in zip(values, names):
        ax.text(v, n, "   " + fmt.format(v), va="center", color=GREY)
left.set_title("Overfit Gym: accuracy (higher is better)")
left.set_xlim(0.76, 0.84)
percent(left, "x")
right.set_title("Gradient Falls: MAE (lower is better)")
right.set_xlim(100, 480)
plt.tight_layout()
plt.show()

# %% [markdown]
# On the gym, KNN wins; on the rents, the tree. Neither model always wins:
# it depends on the problem, so both are measured the same way.
#
# > **Good practice.** Before choosing a model, compare a few with the same
# > folds and the same measure, and always with the trivial model.

# %% [markdown]
# ## 7. Exercises
#
# Each exercise comes with a skeleton: fill in the lines marked `TODO`.
#
# ### Exercise 1: Gini or entropy?
#
# Train the play tennis tree of section 2 with `criterion="gini"` (the
# default) and print it with `export_text`. Does it ask the same
# questions? Use the `gini` function of section 1.1 to compute the Gini of
# the 14 days.

# %%
# Exercise 1
gini_tree = None  # TODO: DecisionTreeClassifier with criterion="gini", random_state=42
# TODO: fit it on X_tennis, y_tennis and print export_text(...)
# TODO: print(gini(tennis["play"]))


# %% [markdown]
# ### Exercise 2: limit the leaves, not the depth
#
# `max_leaf_nodes` stops the tree when it has a given number of leaves,
# growing first the splits that help most. Repeat the curve of section 4
# for the gym, varying `max_leaf_nodes` (for example,
# `[2, 3, 4, 6, 8, 12, 16, 32, 64]`). Which value is best? Is it better
# than depth 1?

# %%
# Exercise 2
leaf_values = [2, 3, 4, 6, 8, 12, 16, 32, 64]
results = []
for leaves in leaf_values:
    model = None  # TODO: DecisionTreeClassifier(max_leaf_nodes=leaves, random_state=42)
    # TODO: results.append(cross_val_score(model, X, y, cv=cv).mean())

# TODO: plot results against leaf_values (use ax.set_xscale("log"))


# %% [markdown]
# ### Exercise 3: read the rents tree
#
# Train a regression tree of depth 3 on `Xr, yr` and draw it with
# `draw_tree`. Then follow the path by hand for a flat of 70 m², 1 km from
# the centre, 2 rooms, 3rd floor, built in 2005, with lift. What rent does
# it predict? Check it with `predict`.

# %%
# Exercise 3
# TODO: DecisionTreeRegressor(max_depth=3, random_state=42), fitted on Xr, yr
tree_d3 = None
flat = pd.DataFrame([[70, 1.0, 2, 3, 2005, 1]], columns=num)
# TODO: fig, ax = plt.subplots(figsize=(14, 5)); draw_tree(tree_d3, num, ax, precision=0)
# TODO: print(tree_d3.predict(flat))


# %% [markdown]
# ## Summary
#
# - A tree asks one question per node, chosen to leave the **purest
#   groups**: lowest entropy or Gini (highest information gain); lowest
#   variance in regression.
# - It reads as **rules**, needs no scaling and finds interactions; its
#   regions are boxes parallel to the axes.
# - Left alone it **memorises**: limit it with `max_depth`,
#   `min_samples_leaf` and their relatives, and measure it with
#   cross-validation.
# - A regression tree predicts an average per leaf; a **model tree**, a
#   formula per leaf.
# - Neither KNN nor a tree always wins: measure both the same way.
