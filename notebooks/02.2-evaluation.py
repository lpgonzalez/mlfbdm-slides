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
# # 02.2 · Model evaluation
#
# **Machine Learning for Business Decision Making** · Universidad Carlos III de Madrid
#
# [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lpgonzalez/mlfbdm-slides/blob/main/notebooks/02.2-evaluation.ipynb)
#
# Companion notebook to the slides of **topic 02.2**. Run it cell by cell
# and read the comments: they are the reference code for your exercises.
#
# **What you will practise**
#
# 1. Why a model must be measured on data it has **not** seen.
# 2. The train/test split (holdout), and how sure its result is.
# 3. Cross-validation, stratified when classes are unbalanced.
# 4. Comparing with a **trivial model**, the minimum worth anything.
# 5. Measuring errors in regression: MAE, RMSE and R².
# 6. Building the final model once it is evaluated.

# %% [markdown]
# ## 0. Setup
#
# The course datasets live in the public repository of the course. The
# helper below reads them from there, or from your own copy if you
# downloaded the repository. We also give the plots the colours of the
# slides, so that what you see here matches what you saw in class.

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
# We reuse the Overfit Gym data and the scaled KNN of topic 02.1.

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
X, y = gym[cols], gym["churn"]  # attributes, and the class we want to predict


def knn(k=15):
    """Scaled KNN, a fresh (untrained) copy each time.

    A function instead of a variable because every evaluation must start
    from an untrained model: reusing one already fitted would mix rounds.
    """
    return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))


# %% [markdown]
# ## 1. Why not measure on the training data?
#
# Train KNN with $k = 1$ on all the members and ask it about the same
# members. Each member's nearest neighbour is... itself.

# %%
model = knn(k=1).fit(X, y)
print(f"Accuracy on the training data: {model.score(X, y):.3f}")

# %% [markdown]
# 100%: the model has **memorised** the members. That says nothing about a
# new member who signs up tomorrow, which is what the gym cares about.
#
# The plot below repeats the experiment for many values of $k$. The orange
# line asks the model about members it has seen; the blue one, about
# members it has not seen (with cross-validation, section 3). Look at the
# gap between them on the left.

# %%
from sklearn.model_selection import KFold, cross_val_score

cv = KFold(n_splits=5, shuffle=True, random_state=42)  # explained in section 3
ks = range(1, 62, 2)  # odd values of k, so there are no ties between two classes
seen = [knn(k).fit(X, y).score(X, y) for k in ks]  # measured on the training data
unseen = [cross_val_score(knn(k), X, y, cv=cv).mean() for k in ks]  # on new data

fig, ax = plt.subplots(figsize=(7, 3.4))
ax.plot(ks, seen, color=ORANGE, marker="o", ms=3, label="On the training data (seen)")
ax.plot(ks, unseen, color=BLUE, marker="s", ms=3, label="On new data (unseen)")
ax.annotate(
    "memorises: 100%",
    xy=(1, 1),
    xytext=(8, 0.97),
    color=GREY,
    arrowprops={"arrowstyle": "->", "color": GREY},
)
ax.set_xlabel("k (number of neighbours)")
ax.set_ylabel("Accuracy")
ax.set_title("The training data flatter the model")
percent(ax)
ax.legend(loc="center right")
plt.show()

# %% [markdown]
# With small $k$ the orange line promises much more than the model really
# delivers. As $k$ grows, both lines meet: the model memorises less.
#
# > **Careful.** The accuracy on the training data is not an evaluation.
# > Always measure on data the model has not seen.

# %% [markdown]
# ## 2. Train/test split (holdout)
#
# Keep a third of the members apart (the **test** set), train with the
# rest, and measure on the test set.

# %%
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=1 / 3,  # a third for testing, the rest for training
    stratify=y,  # same share of cancellations in both parts (section 4)
    random_state=42,  # the same split every time we run the cell
)
print(f"Training: {len(X_train)} members   Test: {len(X_test)} members")

model = knn().fit(X_train, y_train)  # learns only from the training set
accuracy = model.score(X_test, y_test)  # measured on unseen members
hits = round(accuracy * len(y_test))  # how many members it got right
print(f"Test accuracy: {accuracy:.3f} ({hits} of {len(y_test)} members right)")

# %% [markdown]
# `score` is the **accuracy**: the share of members predicted right. The
# same, by hand: predict, then count how many predictions match.

# %%
from sklearn.metrics import accuracy_score

y_pred = model.predict(X_test)
# the same number twice
print(accuracy_score(y_test, y_pred), (y_pred == y_test).mean())

# %% [markdown]
# ### 2.1 How sure is that number?
#
# 334 members is a sample: with others, the accuracy would move a little.
# A 95% **confidence interval** is a range that holds the true accuracy
# 95 times in 100.

# %%
from statsmodels.stats.proportion import (
    proportion_confint,
    samplesize_confint_proportion,
)

# Wilson's method behaves well even with few instances or accuracies near 100%.
low, high = proportion_confint(hits, len(y_test), method="wilson")
print(f"95% interval: {low:.3f} to {high:.3f}")

# How many test members for an accuracy near 80%, give or take 3 points?
print(f"Test size needed: {samplesize_confint_proportion(0.80, 0.03):.0f}")

# %% [markdown]
# Between 78% and 86%: a wide range. How wide depends on how many members
# we test on. The plot shows the margin of error (half the interval) for
# an accuracy of 80%, as the test set grows:

# %%
sizes = np.arange(30, 3001, 10)  # possible sizes of the test set
margin = [
    (lambda lo, hi: (hi - lo) / 2)(*proportion_confint(0.8 * n, n, method="wilson"))
    for n in sizes
]

fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(sizes, margin, color=BLUE)
ax.scatter([len(y_test)], [(high - low) / 2], color=RED, zorder=3)  # our test set
ax.annotate(
    f"our test set: {len(y_test)} members, about ±{(high - low) / 2:.0%}",
    xy=(len(y_test), (high - low) / 2),
    xytext=(600, 0.09),
    color=RED,
    arrowprops={"arrowstyle": "->", "color": RED},
)
ax.set_xscale("log")  # each tick is about three times the previous one
ax.set_xticks([30, 100, 300, 1000, 3000], ["30", "100", "300", "1000", "3000"])
ax.set_xlabel("Members in the test set")
ax.set_ylabel("Margin of error (±)")
ax.set_title("More test data, narrower interval, but slowly")
percent(ax)
plt.show()

# %% [markdown]
# To halve the margin we need **four times** the test members, and they
# are taken away from training. That is the dilemma of the holdout.
#
# ### 2.2 One split can be lucky, or unlucky
#
# The same model and data, 30 different random splits (not stratified
# here, as in the figure of the slides). Each dot is one split:

# %%
results = []
for seed in range(30):  # a different seed gives a different split
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=1 / 3, random_state=seed)
    results.append(knn().fit(Xa, ya).score(Xb, yb))

# spread the dots vertically
jitter = np.random.default_rng(0).uniform(-0.3, 0.3, len(results))
fig, ax = plt.subplots(figsize=(7, 1.9))
ax.scatter(results, jitter, s=30, color=BLUE, alpha=0.8)
ax.axvline(np.mean(results), color=RED)
ax.text(np.mean(results), 0.42, f" mean {np.mean(results):.1%}", color=RED)
ax.set_ylim(-0.5, 0.8)
ax.set_yticks([])  # the vertical position means nothing
ax.spines["left"].set_visible(False)
ax.set_xlabel("Test accuracy of each split")
percent(ax, "x")
plt.show()
print(f"From {min(results):.1%} to {max(results):.1%}")

# %% [markdown]
# Depending on the luck of the split, the same model looks worse or better
# by several points. Cross-validation fixes that.

# %% [markdown]
# ## 3. Cross-validation
#
# Split the data in $k$ parts (*folds*). Each part is the test set once,
# while the model trains on the others. The result is the mean of the
# $k$ measurements, and every member is used for testing exactly once.
#
# The plot draws the five rounds of a 5-fold cross-validation. Each column
# is a member (the first 100, to keep it readable); orange marks the
# members used for testing in that round.

# %%
from matplotlib.colors import ListedColormap

shown = 100  # draw only the first 100 members
grid = np.zeros((5, shown))  # one row per round, one column per member
for fold, (_, test_idx) in enumerate(cv.split(X)):
    grid[fold, test_idx[test_idx < shown]] = 1  # 1 = in the test set this round

fig, ax = plt.subplots(figsize=(7, 1.9))
ax.imshow(
    grid, aspect="auto", cmap=ListedColormap([BLUE, ORANGE]), interpolation="none"
)
ax.set_yticks(range(5), [f"Round {i}" for i in range(1, 6)])
ax.set_xlabel("Members (first 100)")
ax.set_title("Blue: trains     Orange: tests")
plt.show()

# %% [markdown]
# Every column has exactly one orange cell: each member is tested once, by
# a model that never saw it.
#
# ### 3.1 By hand, to see what happens

# %%
scores = []
for fold, (train_idx, test_idx) in enumerate(cv.split(X), start=1):
    # cv.split gives the positions (row numbers) of each part; iloc picks them.
    model = knn().fit(X.iloc[train_idx], y.iloc[train_idx])  # a fresh model each time
    score = model.score(X.iloc[test_idx], y.iloc[test_idx])
    scores.append(score)
    print(
        f"Fold {fold}: trained on {len(train_idx)}, tested on {len(test_idx)}: {score:.3f}"
    )

print(f"Mean: {np.mean(scores):.3f} +/- {np.std(scores):.3f}")

# %% [markdown]
# ### 3.2 The same, in one line
#
# `cross_val_score` does the loop for us. This is the way to do it in
# practice.

# %%
scores = cross_val_score(knn(), X, y, cv=cv, scoring="accuracy")
print(scores.round(3))
print(f"Mean: {scores.mean():.3f} +/- {scores.std():.3f}")

# %% [markdown]
# The five measurements, with their mean and the band of one standard
# deviation (the `+/-`) around it:

# %%
fig, ax = plt.subplots(figsize=(7, 2.6))
ax.axhspan(
    scores.mean() - scores.std(), scores.mean() + scores.std(), color=BLUE, alpha=0.12
)
ax.axhline(scores.mean(), color=BLUE)
ax.scatter(range(1, 6), scores, s=60, color=BLUE, zorder=3)
for i, s in enumerate(scores, start=1):
    ax.text(i, s + 0.006, f"{s:.1%}", ha="center", color=GREY)
ax.set_xticks(range(1, 6), [f"Fold {i}" for i in range(1, 6)])
ax.set_ylim(0.76, 0.86)
ax.set_ylabel("Accuracy")
ax.set_title(f"Mean {scores.mean():.1%} +/- {scores.std():.1%}")
percent(ax)
plt.show()

# %% [markdown]
# > **Good practice.** Report the mean *and* the spread (`+/-`). A
# > difference between two models smaller than the spread may be luck.
#
# With other seeds the mean barely moves, unlike the holdout of 2.2:

# %%
for seed in range(5):
    cv_seed = KFold(n_splits=5, shuffle=True, random_state=seed)
    print(f"seed {seed}: {cross_val_score(knn(), X, y, cv=cv_seed).mean():.3f}")

# %% [markdown]
# ## 4. Keep the proportions: stratification
#
# 23% of members cancel. With plain `KFold`, the share of cancellations in
# each test fold varies by chance; `StratifiedKFold` keeps it the same in
# every fold.

# %%
from sklearn.model_selection import StratifiedKFold

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
shares = {}  # share of cancellations in each test fold, for each splitter
for name, splitter in [("KFold", cv), ("StratifiedKFold", skf)]:
    shares[name] = [(y.iloc[test] == "yes").mean() for _, test in splitter.split(X, y)]
    print(f"{name:16}", " ".join(f"{s:.1%}" for s in shares[name]))

# %% [markdown]
# The same numbers in a plot. The dashed line is the share in the whole
# dataset, the one every fold should have:

# %%
folds = np.arange(1, 6)
fig, ax = plt.subplots(figsize=(7, 2.8))
ax.axhline((y == "yes").mean(), color="black", ls="--", lw=1)
ax.plot(folds, shares["KFold"], "o", ms=9, color=GREY, label="KFold")
ax.plot(
    folds, shares["StratifiedKFold"], "D", ms=8, color=GREEN, label="StratifiedKFold"
)
ax.set_xticks(folds, [f"Fold {i}" for i in folds])
ax.set_yticks([0.15, 0.20, 0.25, 0.30])  # dots, not bars: the axis may start above 0
ax.set_ylabel("Cancellations in the fold")
percent(ax)
ax.legend(loc="upper center", ncols=2)
plt.show()

# %% [markdown]
# > **Good practice.** For classification, use `StratifiedKFold` (and
# > `stratify=y` in `train_test_split`). It matters most when one class is
# > rare (a later topic, 05.3).
#
# ### 4.1 When rows are not independent: groups
#
# Suppose Overfit Gym kept one row per member and **month**. Then the same
# member appears in several rows, and all their rows must fall on the same
# side; otherwise the model is tested on a member it has already seen. A
# small example with four members (A, B, C, D) and three months each:

# %%
from sklearn.model_selection import GroupKFold

history = pd.DataFrame({"member": list("AAABBBCCCDDD"), "month": [1, 2, 3] * 4})
# Positions of the test rows in the first round of each splitter.
kfold_test = next(KFold(n_splits=2, shuffle=True, random_state=0).split(history))[1]
group_test = next(GroupKFold(n_splits=2).split(history, groups=history["member"]))[1]
print("KFold      test members:", sorted(set(history["member"].iloc[kfold_test])))
print("GroupKFold test members:", sorted(set(history["member"].iloc[group_test])))

# %% [markdown]
# Drawn row by row: each cell is one month of a member, orange if it goes
# to the test set.

# %%
fig, axes = plt.subplots(1, 2, figsize=(7, 2.2))
for ax, (name, test) in zip(axes, [("KFold", kfold_test), ("GroupKFold", group_test)]):
    cells = np.zeros(len(history))
    cells[test] = 1
    ax.imshow(cells.reshape(4, 3), cmap=ListedColormap([BLUE, ORANGE]), vmin=0, vmax=1)
    ax.set_yticks(range(4), [f"Member {m}" for m in "ABCD"])
    ax.set_xticks(range(3), ["month 1", "month 2", "month 3"])
    ax.set_title(name)
plt.show()

# %% [markdown]
# With `KFold`, every member is in both parts: the model has seen other
# months of the member it is tested on. With `GroupKFold`, the test members
# are new ones, as in real use:
# `cross_val_score(model, X, y, cv=GroupKFold(5), groups=member_id)`.
#
# The same happens whenever something groups the rows and new groups
# arrive in real use: several purchases of one customer in a shop, several
# photos of one product, several visits of one patient to a hospital. The
# group is then the customer, the product or the patient.

# %% [markdown]
# ## 5. Compare with a trivial model
#
# Is about 81% good? Compare it with a "model" that ignores the attributes and
# always answers the most common class (topic 02.1, section 6.1).

# %%
from sklearn.dummy import DummyClassifier

skf_scores = cross_val_score(knn(), X, y, cv=skf)
trivial = cross_val_score(DummyClassifier(strategy="most_frequent"), X, y, cv=skf)
print(f"KNN:               {skf_scores.mean():.3f}")
print(f'Always "stays":    {trivial.mean():.3f}')

fig, ax = plt.subplots(figsize=(7, 1.9))
names = ['Always "stays"', "KNN"]
means = [trivial.mean(), skf_scores.mean()]
spreads = [trivial.std(), skf_scores.std()]  # the spread between folds
for i, (m, s, colour) in enumerate(zip(means, spreads, [GREY, BLUE])):
    ax.errorbar(m, i, xerr=s, fmt="o", ms=10, color=colour, capsize=5, lw=2)
    ax.text(m, i + 0.25, f"{m:.1%}", ha="center", color=colour)
ax.set_yticks([0, 1], names)
ax.set_ylim(-0.5, 1.6)
ax.set_xlabel("Accuracy (stratified cross-validation)")
percent(ax, "x")
plt.show()

# %% [markdown]
# KNN beats the trivial model by about 4 points. Small, but real: it is
# larger than the spread between folds (the whiskers around each dot).
#
# > **Careful.** When one class is rare, accuracy can look excellent and
# > mean nothing. A model that always says "stays" would get 99% if only 1%
# > cancelled. Other measures for that case come in a later topic, 05.3.

# %% [markdown]
# ## 6. Errors in regression: Gradient Falls
#
# In regression the prediction is a number, and it is almost never exactly
# right. We measure **how far** it is:
#
# - **MAE** (mean absolute error): the average size of the error, in euros.
# - **RMSE** (root mean squared error): punishes big errors more.
# - **R²**: 1 is perfect; 0 is as good as always predicting the mean.

# %%
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import cross_validate
from sklearn.neighbors import KNeighborsRegressor

rents = load("rents")
num = ["size_m2", "distance_centre_km", "rooms", "floor", "year_built"]
Xr, yr = rents[num], rents["rent_eur"]

# cross_validate is cross_val_score with several measures at once.
metrics = ["neg_mean_absolute_error", "neg_root_mean_squared_error", "r2"]
models = {
    "KNN, k = 5": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5)),
    # the trivial model of regression
    "always the mean": DummyRegressor(strategy="mean"),
}
for name, model in models.items():
    out = cross_validate(model, Xr, yr, cv=cv, scoring=metrics)
    mae = -out["test_neg_mean_absolute_error"].mean()  # minus sign back to positive
    rmse = -out["test_neg_root_mean_squared_error"].mean()
    r2 = out["test_r2"].mean()
    print(f"{name:16} MAE {mae:4.0f} €   RMSE {rmse:4.0f} €   R2 {r2:5.2f}")

# %% [markdown]
# - scikit-learn always *maximises* its scores, so errors come with a minus
#   sign (`neg_`): we flip it back.
# - The mean rent misses by about 400 € on average; KNN, by about 160 €.
# - RMSE is larger than MAE because a few flats have big errors.
#
# What the errors look like, flat by flat (each one predicted by a model
# that did not see it). On the left, prediction against reality; on the
# right, how many flats have each size of error.

# %%
from sklearn.model_selection import cross_val_predict

pred = cross_val_predict(models["KNN, k = 5"], Xr, yr, cv=cv)  # one prediction per flat
error = pred - yr  # positive: the model asks too much; negative: too little
big = error.abs() > error.abs().quantile(0.985)  # the 1.5% largest errors

fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.8))
left.scatter(yr[~big], pred[~big], s=9, color=GREEN, alpha=0.5)
left.scatter(yr[big], pred[big], s=26, color=RED, label="largest errors")
top = max(yr.max(), pred.max()) * 1.03
left.plot([0, top], [0, top], color=GREY, ls="--", lw=1)  # the perfect predictions
left.set_xlim(0, top)
left.set_ylim(0, top)
left.set_aspect("equal")
left.set_xlabel("Real rent (€)")
left.set_ylabel("Predicted rent (€)")
left.set_title("Prediction against reality")
left.legend(loc="upper left")

right.hist(error, bins=40, color=GREEN)
right.axvline(0, color=GREY, ls="--", lw=1)
mae = error.abs().mean()
right.axvspan(-mae, mae, color=GREEN, alpha=0.12)  # the band of the MAE
right.text(mae, right.get_ylim()[1] * 0.9, f"  MAE: ±{mae:.0f} €", color=GREY)
right.set_xlabel("Error (predicted - real, €)")
right.set_ylabel("Flats")
right.set_title("Size of the errors")
plt.tight_layout()
plt.show()

# %% [markdown]
# - On the left, points on the dashed line are perfect predictions. The
#   farther from it, the bigger the error; the red ones are the worst.
# - On the right, most errors are small and gather around 0. The few long
#   tails are the flats that make RMSE larger than MAE.

# %% [markdown]
# ## 7. The final model
#
# Evaluation answers "how good will it be?". Once answered, the model we
# deliver is trained with **all** the data. Why all of them? Because more
# data gives a better model, as the **learning curve** shows: accuracy on
# new members as the training set grows.

# %%
from sklearn.model_selection import ShuffleSplit, learning_curve

train_sizes = [20, 40, 60, 100, 150, 200, 300, 400, 500, 600, 750]
# Each point: 30 random splits with 250 members for testing, then the mean.
_, _, test_scores = learning_curve(
    knn(),
    X,
    y,
    train_sizes=train_sizes,
    cv=ShuffleSplit(30, test_size=0.25, random_state=42),
)
mean, std = test_scores.mean(axis=1), test_scores.std(axis=1)

fig, ax = plt.subplots(figsize=(7, 3.2))
ax.fill_between(train_sizes, mean - std, mean + std, color=BLUE, alpha=0.15, lw=0)
ax.plot(train_sizes, mean, color=BLUE, marker="o", ms=4)
ax.axhline(trivial.mean(), color=GREY, ls="--", lw=1)
ax.text(750, trivial.mean() - 0.004, 'always "stays"', ha="right", va="top", color=GREY)
ax.set_xlabel("Members used for training")
ax.set_ylabel("Accuracy on new members")
ax.set_title("More training data, better model (up to a point)")
percent(ax)
plt.show()

# %% [markdown]
# The curve rises fast at first and then flattens: past about 500 members,
# more data barely helps this model. So training the final model with all
# the members does not hurt, and may help a little.

# %%
final = knn().fit(X, y)  # all the members: this is the model we deliver
print(f"Expected accuracy: {skf_scores.mean():.3f} (from the cross-validation)")

# %% [markdown]
# > **Careful.** Do not evaluate the final model on the data it was trained
# > with: that is the 100% of section 1 again.

# %% [markdown]
# ## 8. Exercises
#
# Each exercise comes with a skeleton: fill in the lines marked `TODO`.
#
# ### Exercise 1: does $k = 1$ really memorise?
#
# Measure KNN with $k = 1$ with stratified cross-validation (section 4).
# Compare with its 100% on the training data (section 1) and with
# $k = 15$.

# %%
# Exercise 1
scores_k1 = None  # TODO: cross_val_score of knn(k=1), with cv=skf
# TODO: print its mean, and compare with skf_scores.mean()


# %% [markdown]
# ### Exercise 2: how many folds?
#
# Repeat the stratified cross-validation with 3, 5 and 10 folds. Does the
# mean change? And the spread? Why might the spread grow with more folds?
# (Hint: how many members are in each test fold?)

# %%
# Exercise 2
for n in [3, 5, 10]:
    # TODO: StratifiedKFold with n_splits=n, shuffle=True, random_state=42
    splitter = None
    # TODO: compute the scores with cross_val_score and print mean and std


# %% [markdown]
# ### Exercise 3: a fairer trivial model for regression
#
# The median rent is less affected by very expensive flats than the mean.
# Add `DummyRegressor(strategy="median")` to the comparison of section 6.
# Which trivial model has the lower MAE?

# %%
# Exercise 3
models["always the median"] = None  # TODO: the median trivial model
# TODO: run the loop of section 6 again (copy it here)


# %% [markdown]
# ## Summary
#
# - Measure on data the model has **not** seen: the training accuracy is
#   not an evaluation.
# - **Holdout** is quick but depends on the luck of the split;
#   **cross-validation** uses every instance for testing once and is
#   steadier. Stratify in classification; group rows that belong together.
# - Always compare with a **trivial model**.
# - In regression, MAE and RMSE in the units of the target, and R²
#   against the mean.
# - The **final model** is trained with all the data, after evaluating.
