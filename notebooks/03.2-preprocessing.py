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
# # 03.2 · Preprocessing and pipelines
#
# **Machine Learning for Business Decision Making** · Universidad Carlos III de Madrid
#
# [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lpgonzalez/mlfbdm-slides/blob/main/notebooks/03.2-preprocessing.ipynb)
#
# Companion notebook to the slides of **topic 03.2**. Run it cell by cell
# and read the comments: they are the reference code for your exercises.
#
# **What you will practise**
#
# 1. Scaling, and what outliers do to it.
# 2. Missing values: deleting, and filling them in (imputation).
# 3. Turning categories into numbers: integer, one-hot, ordinal, cyclical
#    and target encoding.
# 4. Information leakage: preprocessing that peeks at the test.
# 5. Pipelines: preprocessing and model as one object, tuned and saved.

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


def dots(results, title, fmt="{:.1%}", colour=BLUE, highlight=None, xlim=None):
    """Compare a few results as dots, one row each, with their value.

    `results` is a dictionary {name: value}; `highlight` names the row to
    draw in the accent colour. `xlim` fixes the range of the axis, so that
    small differences look small: a zoom too close exaggerates them.
    """
    names, values = list(results), list(results.values())
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(names) + 0.9))
    colours = [RED if n == highlight else colour for n in names]
    ax.scatter(values, names, s=70, color=colours, zorder=3)
    for v, n in zip(values, names):
        ax.text(v, n, "   " + fmt.format(v), va="center", color=GREY)
    ax.invert_yaxis()  # the first result on top
    ax.margins(x=0.25)  # room for the labels
    if xlim:
        ax.set_xlim(*xlim)
    if "%" in fmt:  # accuracies: the axis in percentages too
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title(title)
    return ax


# %% [markdown]
# ## 1. Overfit Gym, as it comes
#
# Until now we used only the five numeric attributes with no gaps. Today,
# all of them.

# %%
from sklearn.model_selection import KFold, cross_val_score

gym = load("churn")
y = gym["churn"]
cv = KFold(n_splits=5, shuffle=True, random_state=42)  # the folds of every topic
gym.head()

# %%
gym.dtypes  # str: text (categories); int64, float64: numbers

# %%
print("Empty cells per column:")
print(gym.isna().sum()[gym.isna().sum() > 0])  # only the columns that have some

# %% [markdown]
# Four problems to solve before learning:
#
# - **Very different scales**: euros, months, days, visits.
# - **Missing values**: `age` is empty for 52 of the 1000 members.
# - **Categorical** attributes: `contract`, `payment`, `signup_weekday`.
# - An **identifier**, `customer_id`, that must stay out of the model: it
#   is different for every member, so it can only be memorised.

# %% [markdown]
# ## 2. Scaling
#
# A reminder of topic 02.1, with a third option for attributes with
# outliers. Take `days_since_last_visit`: most members came a few days
# ago, a few have not come for months.

# %%
days = gym["days_since_last_visit"]
q1, median, q3 = days.quantile([0.25, 0.5, 0.75])  # quartiles
print(
    f"From {days.min()} to {days.max()} days; median {median:.0f}, Q1 {q1:.0f}, Q3 {q3:.0f}"
)

fig, ax = plt.subplots(figsize=(7, 2.6))
ax.hist(days, bins=50, color=BLUE)
ax.axvspan(q1, q3, color=ORANGE, alpha=0.3, lw=0)  # the middle half of the members
ax.set_xlabel("Days since the last visit")
ax.set_ylabel("Members")
ax.set_title("Half the members, inside the orange band")
plt.show()

# %% [markdown]
# The three scalers, written as formulas:
#
# - **Min-max**: $(x - \min) / (\max - \min)$, from 0 to 1.
# - **Standardisation**: $(x - \text{mean}) / \text{standard deviation}$.
# - **Robust**: $(x - \text{median}) / (Q_3 - Q_1)$. $Q_3 - Q_1$ is the
#   *interquartile range* (IQR), the width of the middle half.
#
# By hand, and then compared with scikit-learn:

# %%
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

scaled = {
    "Min-max": (days - days.min()) / (days.max() - days.min()),
    # ddof=0: as scikit-learn
    "Standardisation": (days - days.mean()) / days.std(ddof=0),
    "Robust": (days - median) / (q3 - q1),
}
sklearn_scalers = [MinMaxScaler(), StandardScaler(), RobustScaler()]
for (name, values), scaler in zip(scaled.items(), sklearn_scalers):
    by_sklearn = scaler.fit_transform(gym[["days_since_last_visit"]])[:, 0]
    same = np.allclose(values, by_sklearn)  # True if both give the same numbers
    print(
        f"{name:16} {values.min():6.2f} to {values.max():5.2f}, "
        f"negatives {(values < 0).mean():4.0%}, same as scikit-learn: {same}"
    )

# %% [markdown]
# The same members after each scaler. The orange box is the middle half:

# %%
rng = np.random.default_rng(42)
jitter = rng.uniform(-0.18, 0.18, len(days))  # spread the dots vertically
fig, ax = plt.subplots(figsize=(7, 2.8))
for row, (name, values) in enumerate(scaled.items()):
    level = 2 - row  # min-max on top
    low, high = values.quantile([0.25, 0.75])
    ax.add_patch(
        plt.Rectangle(
            (low, level - 0.3), high - low, 0.6, color=ORANGE, alpha=0.35, lw=0
        )
    )
    ax.scatter(values, level + jitter, s=5, color=BLUE, alpha=0.35, lw=0)
    ax.text(
        high + 0.25,
        level + 0.32,
        f"middle half: {low:.2f} to {high:.2f}",
        color=GREY,
        va="center",
        fontsize=8,
    )
ax.set_yticks([2, 1, 0], list(scaled))
ax.axvline(0, color=GREY, lw=0.6, ls=":")
ax.set_xlabel("Days since the last visit, after scaling")
plt.show()

# %% [markdown]
# With min-max, the extreme members fix the range, and half the members end
# up squeezed between 0.03 and 0.12. Does it matter for KNN?

# %%
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline

five = [
    "tenure_months",
    "monthly_fee",
    "visits_per_week",
    "days_since_last_visit",
    "complaints_3m",
]
scaler_results = {
    name: cross_val_score(
        make_pipeline(scaler, KNeighborsClassifier(15)), gym[five], y, cv=cv
    ).mean()
    for name, scaler in zip(scaled, sklearn_scalers)
}
ax = dots(
    scaler_results,
    "KNN, k = 15, with each scaler",
    highlight="Min-max",
    xlim=(0.78, 0.84),
)
ax.set_xlabel("Accuracy (cross-validation)")
plt.show()

# %% [markdown]
# Two points lost with min-max. Standardisation and robust scaling are
# close; robust is slightly better here, with so many outliers.
#
# > **Note.** Trees do not need scaling: each question looks at one
# > attribute at a time. When unsure, scale: it never hurts a tree, and it
# > can save a KNN.

# %% [markdown]
# ## 3. Missing values
#
# Add `age` to the five numeric attributes and train KNN:

# %%
six = ["age"] + five
try:
    make_pipeline(StandardScaler(), KNeighborsClassifier(15)).fit(gym[six], y)
except ValueError as error:  # we expect this error: we catch it to read it
    print("ValueError:", str(error).splitlines()[0])

# %% [markdown]
# Most scikit-learn models refuse gaps (`NaN`, "not a number", is how they
# are stored). First question: **why** is the value missing? Here, do the
# members with no age cancel more or less than the others?

# %%
no_age = gym["age"].isna()
print(f"Cancel rate without age: {(y[no_age] == 'yes').mean():.0%}")
print(f"Cancel rate with age:    {(y[~no_age] == 'yes').mean():.0%}")

# %% [markdown]
# Similar (19% and 23%): the gaps look random. If they were very
# different, the gap itself would be information worth keeping.
#
# ### 3.1 The simple options: deleting

# %%
complete = gym.dropna(subset=["age"])  # only the members with an age
knn = make_pipeline(StandardScaler(), KNeighborsClassifier(15))
deleting = {
    "Delete the rows (948 members)": cross_val_score(
        knn, complete[six], complete["churn"], cv=cv
    ).mean(),
    "Delete the column (no age)": cross_val_score(knn, gym[five], y, cv=cv).mean(),
}
for name, score in deleting.items():
    print(f"{name}: {score:.1%}")

# %% [markdown]
# Both throw information away. Deleting rows also means that a **new**
# member with no age cannot be predicted at all.
#
# ### 3.2 Imputation: filling the gaps in
#
# `SimpleImputer` fills each column with one value (mean, median, most
# frequent); `add_indicator=True` adds a 0/1 column "was missing".
# `IterativeImputer` predicts each gap from the other attributes. Each one
# goes **inside** the pipeline, before scaling:

# %%
# enable_iterative_imputer: IterativeImputer is still experimental
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer

imputers = {
    "The mean": SimpleImputer(strategy="mean"),
    "The median": SimpleImputer(strategy="median"),
    'The median + "was missing"': SimpleImputer(strategy="median", add_indicator=True),
    "A model (multivariate)": IterativeImputer(random_state=42),
}
imputation = {
    name: cross_val_score(
        make_pipeline(imputer, StandardScaler(), KNeighborsClassifier(15)),
        gym[six],
        y,
        cv=cv,
    ).mean()
    for name, imputer in imputers.items()
}
imputation["(Deleting the column)"] = deleting["Delete the column (no age)"]
ax = dots(imputation, "Filling age in: KNN, k = 15", xlim=(0.78, 0.84))
ax.set_xlabel("Accuracy (cross-validation)")
plt.show()

# %% [markdown]
# Here **it hardly matters**: `age` has almost nothing to do with
# cancelling, and the gaps are random. With an attribute that matters and
# many gaps, the choice does matter. Next, an example where it shows.
#
# ### 3.3 Multivariate imputation, where it shows: Gradient Falls
#
# We hide the size of 20% of the flats on purpose (we know the true value,
# so we can check how well each method fills it in).

# %%
rents = load("rents")
rents["lift"] = (rents["has_lift"] == "yes").astype(int)  # 0/1, a number
yr = rents["rent_eur"]
num = ["size_m2", "distance_centre_km", "rooms", "floor", "year_built", "lift"]

rng = np.random.default_rng(42)
hidden = rng.random(len(rents)) < 0.2  # True for about 20% of the flats
with_gaps = rents[num].copy()
with_gaps.loc[hidden, "size_m2"] = np.nan
print(f"Sizes hidden: {hidden.sum()} of {len(rents)} flats")

true_size = rents["size_m2"]
# column 0: size
by_median = SimpleImputer(strategy="median").fit_transform(with_gaps)[:, 0]
by_model = IterativeImputer(random_state=42).fit_transform(with_gaps)[:, 0]
for name, filled in [("Median", by_median), ("Helper model", by_model)]:
    error = np.abs(filled[hidden] - true_size[hidden]).mean()  # only the hidden ones
    print(f"{name:13} average error {error:.1f} m²")

# %% [markdown]
# The median gives every flat 76 m². The helper model looks at the other
# attributes of the same flat, above all the number of rooms (size and
# rooms are strongly related). Each dot is a hidden flat:

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, (name, filled, colour) in zip(
    axes, [("Median", by_median, GREY), ("Helper model", by_model, GREEN)]
):
    ax.scatter(
        rents.loc[hidden, "rooms"],
        true_size[hidden],
        s=14,
        color=BLUE,
        alpha=0.6,
        label="true size",
    )
    ax.scatter(
        rents.loc[hidden, "rooms"] + 0.15,
        filled[hidden],
        s=14,
        color=colour,
        label="filled in",
    )  # shifted right, not to hide the true ones
    ax.set_xlabel("Rooms")
    ax.set_title(name)
    ax.legend(loc="upper left")
axes[0].set_ylabel("Size (m²)")
plt.tight_layout()
plt.show()

# %% [markdown]
# The helper model follows the rooms, but it learns a straight line: the
# large flats are larger than the line says. Not perfect, but much better
# than the median. And for the rent, does a better repair help?

# %%
from sklearn.neighbors import KNeighborsRegressor

mae = "neg_mean_absolute_error"
rent_mae = {
    "Median": -cross_val_score(
        make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), KNeighborsRegressor(10)
        ),
        with_gaps,
        yr,
        cv=cv,
        scoring=mae,
    ).mean(),
    "Helper model": -cross_val_score(
        make_pipeline(
            IterativeImputer(random_state=42), StandardScaler(), KNeighborsRegressor(10)
        ),
        with_gaps,
        yr,
        cv=cv,
        scoring=mae,
    ).mean(),
    "No gaps (true sizes)": -cross_val_score(
        make_pipeline(StandardScaler(), KNeighborsRegressor(10)),
        rents[num],
        yr,
        cv=cv,
        scoring=mae,
    ).mean(),
}
ax = dots(
    rent_mae, "Rent MAE, KNN k = 10 (lower is better)", fmt="{:.0f} €", colour=GREEN
)
plt.show()

# %% [markdown]
# A better repair helps a little, but nothing replaces the real value.
#
# ### 3.4 When the other attributes have gaps too
#
# The helper for `size_m2` needs `rooms`, but `rooms` may be missing too.
# `IterativeImputer` goes in **rounds**: it starts with the mean in every
# gap, then re-predicts the gaps of each column from the others, again and
# again, until the values stop changing.

# %%
two_gaps = with_gaps.copy()
hidden_rooms = rng.random(len(rents)) < 0.2  # another 20%, chosen independently
two_gaps.loc[hidden_rooms, "rooms"] = np.nan
print(
    f"Rooms hidden: {hidden_rooms.sum()}; flats missing both: {(hidden & hidden_rooms).sum()}"
)

rounds = IterativeImputer(random_state=42).fit(two_gaps)
by_rounds = rounds.transform(two_gaps)[:, 0]
by_median2 = SimpleImputer(strategy="median").fit_transform(two_gaps)[:, 0]
print(f"Converged in {rounds.n_iter_} rounds (at most 10 by default)\n")

for name, group in [
    ("only size missing", hidden & ~hidden_rooms),
    ("size and rooms missing", hidden & hidden_rooms),
]:
    median_error = np.abs(by_median2[group] - true_size[group]).mean()
    rounds_error = np.abs(by_rounds[group] - true_size[group]).mean()
    print(f"{name:23} median {median_error:4.1f} m²   rounds {rounds_error:4.1f} m²")

# %% [markdown]
# With its best clue (the rooms) missing too, the helper can do little
# better than the median. No method invents the information that is not
# there.

# %% [markdown]
# ## 4. Categorical attributes
#
# Most models only accept numbers. Four ways to turn categories into
# numbers, each with its use.
#
# ### 4.1 Integer encoding

# %%
# a number per category, in order of appearance
codes, order = pd.factorize(gym["signup_weekday"])
print(dict(zip(order, range(len(order)))))

# %% [markdown]
# One column, but the numbers **invent an order and distances**: for KNN,
# Wednesday (0) is now closer to Friday (1) than to Thursday (5).
#
# ### 4.2 One-hot encoding
#
# One 0/1 column per category: no invented order.

# %%
from sklearn.preprocessing import OneHotEncoder

encoder = OneHotEncoder(sparse_output=False)  # sparse_output=False: a normal table
onehot = encoder.fit_transform(gym[["contract"]])
pd.DataFrame(
    onehot, columns=encoder.get_feature_names_out(), index=gym["customer_id"]
).head(3)

# %% [markdown]
# Right for categories with no order. The problem: an attribute with 200
# categories (towns, products) becomes 200 columns.
#
# ### 4.3 Ordinal encoding
#
# When the categories **do** have an order, the integers should follow
# it. The order must be given explicitly: by default it is alphabetical.

# %%
from sklearn.preprocessing import OrdinalEncoder

sizes = pd.DataFrame({"size": ["M", "S", "L", "M"]})
print(OrdinalEncoder().fit_transform(sizes).ravel())  # alphabetical: L 0, M 1, S 2
# S 0, M 1, L 2
print(OrdinalEncoder(categories=[["S", "M", "L"]]).fit_transform(sizes).ravel())

# %% [markdown]
# ### 4.4 Cyclical attributes: sine and cosine
#
# Days, months, hours: the order is real, but it **wraps around**. With
# Monday 0 and Sunday 6, two consecutive days end up as far apart as
# possible. On a circle, with two columns, every pair of neighbours is
# equally close:

# %%
week = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
# Monday 0 ... Sunday 6
day_number = gym["signup_weekday"].map({d: i for i, d in enumerate(week)})
gym["weekday_sin"] = np.sin(2 * np.pi * day_number / 7)  # 7: the period, a week
gym["weekday_cos"] = np.cos(2 * np.pi * day_number / 7)

angle = 2 * np.pi * np.arange(7) / 7
fig, ax = plt.subplots(figsize=(3.6, 3.6))
circle = np.linspace(0, 2 * np.pi, 200)
ax.plot(np.sin(circle), np.cos(circle), color="#DCDFEA")
ax.scatter(np.sin(angle), np.cos(angle), s=60, color=BLUE, zorder=3)
for a, d in zip(angle, week):
    ax.text(1.22 * np.sin(a), 1.22 * np.cos(a), d, ha="center", va="center")
# Sunday to Monday
ax.plot(np.sin(angle[[6, 0]]), np.cos(angle[[6, 0]]), color=RED, lw=2)
ax.set_aspect("equal")
ax.set_xlim(-1.5, 1.5)
ax.set_ylim(-1.5, 1.5)
ax.set_xlabel("weekday_sin")
ax.set_ylabel("weekday_cos")
ax.set_title("Sunday and Monday, neighbours")
plt.show()

gym[["signup_weekday", "weekday_sin", "weekday_cos"]].drop_duplicates().round(2)

# %% [markdown]
# Two columns because one is not enough: some different days have the same
# sine, and the cosine tells them apart.
#
# ### 4.5 Target encoding
#
# Each category becomes the **average of the target** in that category:
# in Gradient Falls, each district becomes its average rent. With few
# instances that average is unreliable, so it is pulled towards the
# overall average with a smoothing $m$:
#
# $$\text{enc}(c) = \frac{n_c \cdot \bar{y}_c + m \cdot \bar{y}}{n_c + m}$$

# %%
overall = yr.mean()  # average rent of all the flats
by_district = rents.groupby("district")["rent_eur"].agg(["count", "mean"])
m = 10  # smoothing: the overall average is worth 10 flats
by_district["encoded"] = (by_district["count"] * by_district["mean"] + m * overall) / (
    by_district["count"] + m
)
print(f"Overall average: {overall:.0f} €")
by_district.round(0)

# %% [markdown]
# Old Town (137 flats) keeps almost its own average. A district with only
# 2 flats at 2000 € would be pulled towards the overall average:

# %%
print(f"{(2 * 2000 + m * overall) / (2 + m):.0f} €")

# %% [markdown]
# > **Careful.** Target encoding uses the target: done before splitting,
# > it leaks the answer into the attributes (section 5). `TargetEncoder`
# > protects itself with *cross fitting*: when training, each instance is
# > encoded with averages from the other folds. With a target in euros,
# > give `target_type="continuous"`.
#
# ### 4.6 Comparing encodings on Gradient Falls
#
# Suppose the listing **hides the distance to the centre**: then the
# district is our only clue about location. KNN regression with
# $k = 10$; each encoding inside a `ColumnTransformer` (section 6.2), then
# everything scaled.

# %%
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import TargetEncoder

no_distance = ["size_m2", "rooms", "floor", "year_built", "lift"]
# order of appearance
appearance = {d: i for i, d in enumerate(pd.unique(rents["district"]))}
rents["district_code"] = rents["district"].map(appearance)


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Each category becomes its share of the training data.

    A transformer of our own: `fit` learns the shares, `transform` applies
    them (0 for a category never seen). Inheriting from BaseEstimator and
    TransformerMixin is all it takes to work inside a pipeline.
    """

    def fit(self, X, y=None):
        self.shares_ = X.iloc[:, 0].value_counts(normalize=True)
        return self

    def transform(self, X):
        return X.iloc[:, 0].map(self.shares_).fillna(0).to_frame()


encodings = {
    "Left out": None,
    "Integer, alphabetical": OrdinalEncoder(),
    "Integer, order of appearance": "code",
    "One-hot (5 columns)": OneHotEncoder(),
    "Target encoding": TargetEncoder(
        target_type="continuous", cv=KFold(5, shuffle=True, random_state=42)
    ),
    "Frequency": FrequencyEncoder(),
}
encoding_mae = {}
for name, encoder in encodings.items():
    # passthrough: the columns as they are
    steps = [("num", "passthrough", no_distance)]
    if encoder == "code":
        steps.append(("district", "passthrough", ["district_code"]))
    elif encoder is not None:
        steps.append(("district", encoder, ["district"]))
    model = make_pipeline(
        ColumnTransformer(steps), StandardScaler(), KNeighborsRegressor(10)
    )
    encoding_mae[name] = -cross_val_score(model, rents, yr, cv=cv, scoring=mae).mean()

ax = dots(
    encoding_mae,
    "District encodings, rent MAE (lower is better)",
    fmt="{:.0f} €",
    colour=GREEN,
    highlight="Left out",
)
plt.show()

# %% [markdown]
# - Any encoding helps a lot: the district says much about the rent.
# - The two integer encodings differ only in an **arbitrary** order, and
#   give different results: luck.
# - Frequency is the weakest: how common a district is says little about
#   its rents.
# - With the distance present, the district adds nothing: they carry the
#   same information (exercise 2).

# %% [markdown]
# ## 5. Information leakage
#
# The natural order seems to be: preprocess all the data, then split. It is
# one of the most common mistakes in machine learning: the preprocessing
# **already sees the test data**, and the test is no longer new.
#
# ### 5.1 A dramatic example
#
# 100 members (50 cancelled, 50 stayed) and **5000 columns of random
# numbers**: there is nothing to predict. We keep the 10 columns most
# related to churn (`SelectKBest`, topic 05.1) and train KNN.

# %%
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import StratifiedKFold

sample = pd.concat([gym[y == "yes"].head(50), gym[y == "no"].head(50)])  # 50 and 50
y_small = sample["churn"].to_numpy()  # a plain NumPy array of labels
noise = np.random.default_rng(42).standard_normal((100, 5000))  # pure noise
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Wrong: select with ALL the data, then cross-validate.
selected = SelectKBest(f_classif, k=10).fit_transform(noise, y_small)
leaky = cross_val_score(KNeighborsClassifier(5), selected, y_small, cv=skf)

# Right: the selection is a step of the pipeline, redone inside each fold.
honest = cross_val_score(
    make_pipeline(SelectKBest(f_classif, k=10), KNeighborsClassifier(5)),
    noise,
    y_small,
    cv=skf,
)

fig, ax = plt.subplots(figsize=(7, 2.8))
folds = np.arange(1, 6)
ax.bar(
    folds - 0.2,
    leaky,
    width=0.38,
    color=RED,
    label=f"Selecting with all the data: {leaky.mean():.0%}",
)
ax.bar(
    folds + 0.2,
    honest,
    width=0.38,
    color=BLUE,
    label=f"Selecting inside each fold: {honest.mean():.0%}",
)
ax.hlines(0.5, 0.4, 5.6, color=GREY, ls="--", lw=1)  # stops before the label
ax.text(5.75, 0.5, "a coin\ntoss", va="center", color=GREY)  # to the right of the bars
ax.set_xticks(folds, [f"Fold {i}" for i in folds])
ax.set_xlim(0.4, 6.9)
ax.set_ylim(0, 1)
ax.set_ylabel("Accuracy")
percent(ax)
ax.legend(loc="upper left", ncols=2)
plt.show()

# %% [markdown]
# Among 5000 random columns, some look related to churn **by chance**,
# test members included. Selecting before splitting picks exactly those.
# Inside the folds we get the truth: a coin toss.
#
# ### 5.2 A milder leak: scaling before splitting

# %%
scaled_all = StandardScaler().fit_transform(gym[five])  # wrong: sees all the members
print(
    f"Scaling before splitting:  {cross_val_score(KNeighborsClassifier(15), scaled_all, y, cv=cv).mean():.1%}"
)
print(
    f"Scaling inside the folds: {cross_val_score(knn, gym[five], y, cv=cv).mean():.1%}"
)

# %% [markdown]
# No visible gain from leaking here: the scaler sees the test attributes,
# not their target. But nothing guarantees it.
#
# > **Good practice.** Everything that learns from the data (scaling,
# > imputation, encoding, selection) goes **inside** the pipeline. Then
# > there is nothing to think about.

# %% [markdown]
# ## 6. Pipelines in scikit-learn
#
# A **transformer** learns with `fit` and applies with `transform`; a
# **model** learns with `fit` and predicts with `predict`. A pipeline
# (transformers followed by a model) *is* a model. What a transformer
# learns stays inside it:

# %%
imputer = SimpleImputer(strategy="median").fit(gym[["age"]])
print(f"Learned median: {imputer.statistics_[0]:.0f}")  # statistics_: what fit learned
new_members = pd.DataFrame({"age": [np.nan, 50]})
print(imputer.transform(new_members).ravel())  # the gap gets the TRAINING median

# %% [markdown]
# ### 6.1 A first pipeline

# %%
first = make_pipeline(
    SimpleImputer(strategy="median"), StandardScaler(), KNeighborsClassifier(15)
)
print(f"{cross_val_score(first, gym[six], y, cv=cv).mean():.3f}")

# %% [markdown]
# In each fold, `fit` computes the median and the scaling with the training
# part only, and `predict` reuses them on the test part. No leakage, and
# no extra code.
#
# ### 6.2 Different columns, different steps: ColumnTransformer
#
# Numeric columns: impute and scale. Categorical columns: one-hot. The
# identifier: not listed, so it is dropped (`remainder="drop"`, the
# default).

# %%
from sklearn.pipeline import Pipeline

numeric_cols = [
    "age",
    "tenure_months",
    "monthly_fee",
    "visits_per_week",
    "days_since_last_visit",
    "complaints_3m",
]
categorical_cols = ["contract", "payment", "signup_weekday"]

numeric = Pipeline(
    [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
)
prep = ColumnTransformer(
    [
        ("num", numeric, numeric_cols),
        # handle_unknown="ignore": a category never seen in training becomes all zeros.
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ]
)
model = Pipeline([("prep", prep), ("knn", KNeighborsClassifier(15))])
# The table as it comes, without the class (and without the columns of 4.4).
members = gym.drop(columns=["churn", "weekday_sin", "weekday_cos"])
scores = cross_val_score(model, members, y, cv=cv)  # identifier included: prep drops it
print(scores.round(3), f"{scores.mean():.3f}")

# %% [markdown]
# 82.7%, from 81.5% with the five numeric attributes: the contract helps.
# In Jupyter, a pipeline draws itself as a diagram (click on the boxes to
# see their settings):

# %%
model

# %% [markdown]
# And the columns that reach KNN after preprocessing: 6 numeric, plus 2 +
# 2 + 7 one-hot, 17 in total.

# %%
prep.fit(members)
print(len(prep.get_feature_names_out()), list(prep.get_feature_names_out()))

# %% [markdown]
# ### 6.3 Tuning the whole pipeline
#
# Any hyper-parameter of any step can be tuned, even **a whole step**. The
# name: step, two underscores, step inside it... down to the
# hyper-parameter. Nested cross-validation, as in topic 03.1:

# %%
from sklearn.model_selection import GridSearchCV

grid = {
    # a whole step as a hyper-parameter
    "prep__num__scale": [StandardScaler(), RobustScaler()],
    "knn__n_neighbors": [5, 15, 31, 61],
}
search = GridSearchCV(model, grid, cv=KFold(n_splits=3, shuffle=True, random_state=42))
outer = cross_val_score(search, members, y, cv=cv)  # nested: the outer estimate
search.fit(members, y)  # the final model: tune and train with all the data
print(f"{outer.mean():.3f}", search.best_params_)

# %% [markdown]
# ### 6.4 Saving the model
#
# A model is trained once and used many times, often by another program
# that never retrains it. If the saved file holds the **whole pipeline**,
# the median, the scaling and the categories travel inside, and the app
# cannot preprocess differently by mistake.

# %%
from importlib.metadata import version

import joblib

artifact = {
    "model": search.best_estimator_,  # the whole pipeline, trained with all the members
    "accuracy": float(outer.mean()),  # the nested estimate, to show to users
    # to load it with the same version
    "versions": {"scikit-learn": version("scikit-learn")},
}
joblib.dump(artifact, "churn_model.joblib")  # a file next to this notebook

# Another day, another program:
loaded = joblib.load("churn_model.joblib")
new = pd.DataFrame(
    [
        {
            "customer_id": "C1001",
            "age": None,
            "tenure_months": 3,
            "contract": "monthly",
            "monthly_fee": 52.0,
            "payment": "card",
            "visits_per_week": 0.5,
            "days_since_last_visit": 25,
            "complaints_3m": 2,
            "signup_weekday": "Mon",
        }
    ]
)
print(loaded["versions"], f"{loaded['accuracy']:.3f}")
print(loaded["model"].predict(new), loaded["model"].predict_proba(new).round(2))

# %% [markdown]
# The new member, with no age, is filled in, encoded and predicted: 87%
# likely to cancel.
#
# > **Careful.** Load the file with the same scikit-learn version, and only
# > load files you trust: loading one can run any code.

# %% [markdown]
# ## 7. The whole workflow
#
# Everything we have seen so far, in one map, with the topic where each
# step is taught:
#
# <img src="image:diagram-workflow.svg" alt="The machine learning workflow: question, data and exploration, then a hyper-parameter search that tunes the whole pipeline (preprocessing and model) inside an outer evaluation that estimates the whole method; below, the final model trained with the same search on all the data, the model file and the app." width="100%">
#
# - The inner box, the **hyper-parameter search**, wraps the **whole
#   pipeline**: it tunes
#   the preprocessing too (the scaler, the imputer), not only the model.
#   Tuning is always done on the pipeline, never on data already
#   preprocessed.
# - The outer box, the **outer evaluation**, repeats that whole search in
#   each fold. That is where the expected performance comes from.
# - Below, what is delivered: the same search once more on all the data,
#   the model file and the app that uses it (extra notebook 03.2).
#
# The same map as code: a recipe to start any project of the course from.

# %%
# 1. Question and data: will a member cancel? The attributes, and the class.
X_all, y_all = gym.drop(columns="churn"), gym["churn"]

# 2. Explore: types, gaps, categories, the class (sections 1 and 3, topic 02.1).

# 3. Pipeline: preprocessing + model, in one object.
pipeline = Pipeline(
    [
        (
            "prep",
            ColumnTransformer(
                [
                    (
                        "num",
                        Pipeline(
                            [
                                ("impute", SimpleImputer(strategy="median")),
                                ("scale", StandardScaler()),
                            ]
                        ),
                        numeric_cols,
                    ),
                    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
                ]
            ),
        ),
        ("knn", KNeighborsClassifier()),
    ]
)

# 4. Hyper-parameter search: tunes every step of the pipeline (inner evaluation).
search = GridSearchCV(
    pipeline,
    {
        "prep__num__scale": [StandardScaler(), RobustScaler()],
        "knn__n_neighbors": [5, 15, 31, 61],
    },
    cv=KFold(n_splits=3, shuffle=True, random_state=42),
)

# 5. Outer evaluation: estimates how the whole method will do.
expected = cross_val_score(
    search, X_all, y_all, cv=KFold(n_splits=5, shuffle=True, random_state=42)
)

# 6. Final model: the same search, once more, on all the data.
search.fit(X_all, y_all)

# 7. Model file: the whole pipeline, plus what the app needs to show.
joblib.dump(
    {
        "model": search.best_estimator_,
        "accuracy": float(expected.mean()),
        "versions": {"scikit-learn": version("scikit-learn")},
    },
    "churn_model.joblib",
)
print(f"Expected accuracy {expected.mean():.3f}, chosen {search.best_params_}")

# %% [markdown]
# ## 8. Exercises
#
# Each exercise comes with a skeleton: fill in the lines marked `TODO`.
#
# ### Exercise 1: how much leakage with fewer columns?
#
# Repeat the dramatic example of section 5.1 with 50 random columns
# instead of 5000. Is the leaky result still so optimistic? Why?

# %%
# Exercise 1
noise_50 = np.random.default_rng(42).standard_normal((100, 50))
# TODO: SelectKBest(f_classif, k=10).fit_transform(...), then cross_val_score
leaky_50 = None
honest_50 = None  # TODO: the pipeline version, as in section 5.1
# TODO: print both means


# %% [markdown]
# ### Exercise 2: does the district add anything when the distance is known?
#
# Repeat the one-hot row of section 4.6, but with `distance_centre_km`
# added to the numeric columns. Compare with the same columns and no
# district.

# %%
# Exercise 2
with_distance = no_distance + ["distance_centre_km"]
for name, steps in [
    ("no district", [("num", "passthrough", with_distance)]),
    # TODO: the same, plus ("district", OneHotEncoder(), ["district"])
    ("one-hot district", None),
]:
    pass  # TODO: build the pipeline as in 4.6 and print its MAE


# %% [markdown]
# ### Exercise 3: another imputer
#
# `KNNImputer` fills each gap with the average of the $k$ most similar
# flats, measured on the columns that are not missing. Use it with only
# the size and the rooms (`with_gaps[["size_m2", "rooms"]]`): the
# neighbours of a flat with no size are then flats with the same rooms.
# Compare its average error on the hidden sizes with the median (19.4 m²)
# and the helper model (12.5 m²). Which is best, and why?

# %%
# Exercise 3
from sklearn.impute import KNNImputer

# TODO: KNNImputer(n_neighbors=5).fit_transform(with_gaps[["size_m2", "rooms"]])[:, 0]
by_neighbours = None
# TODO: print(np.abs(by_neighbours[hidden] - true_size[hidden]).mean())


# %% [markdown]
# ## Summary
#
# - **Scale** for KNN and similar models; robust scaling resists outliers.
# - **Missing values**: ask why they are missing; impute inside the
#   pipeline. A better repair helps, but nothing replaces the real value.
# - **Categories**: one-hot when there is no order, ordinal when there is,
#   sine and cosine when it wraps around, target encoding for many
#   categories.
# - **Leakage**: everything that learns from the data goes inside the
#   pipeline, after splitting.
# - A **pipeline** is a model: cross-validate it, tune it and save it whole.
