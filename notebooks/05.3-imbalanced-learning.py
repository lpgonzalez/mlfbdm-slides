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
# # 05.3 · Imbalanced classes
#
# **Machine Learning for Business Decision Making** · Universidad Carlos III de Madrid
#
# [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lpgonzalez/mlfbdm-slides/blob/main/notebooks/05.3-imbalanced-learning.ipynb)
#
# Companion notebook to the slides of **topic 05.3**. Run it cell by cell
# and read the comments: they are the reference code for your exercises.
#
# **The question of this notebook.** Often the class we care about is the
# rare one: a fraudulent payment, a machine about to break, a member about
# to cancel. A model can then look excellent and be useless. How do we
# *measure* a model fairly in that case, and how do we *train* it so that
# it pays attention to the rare class?
#
# **What you will practise**
#
# 1. Why accuracy fools you when one class is rare.
# 2. The confusion matrix, and one rate per class: recall, specificity,
#    precision; balanced accuracy and F1.
# 3. The decision threshold, the ROC curve and its AUC, and how to choose
#    the threshold.
# 4. Training remedies: class weights, undersampling, oversampling, SMOTE.
# 5. Doing it without leaking the test: the `imbalanced-learn` pipeline.

# %% [markdown]
# ## 0. Setup
#
# ### Initialisation
#
# This notebook uses **imbalanced-learn** (imported as `imblearn`), a
# library that adds resampling to scikit-learn. Colab usually includes it;
# if not, the next cell installs it. Run it once, at the start.

# %%
# %pip install -q imbalanced-learn

# %% [markdown]
# ### Helpers
#
# The same helper and colours as in the previous notebooks.

# %%
import warnings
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
# The preprocessing of topic 03.2, as a function: each model gets a fresh
# copy of it.

# %%
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = [
    "age",
    "tenure_months",
    "monthly_fee",
    "visits_per_week",
    "days_since_last_visit",
    "complaints_3m",
]
CATEGORICAL = ["contract", "payment", "signup_weekday"]


def prep():
    """The preprocessing of topic 03.2: impute and scale, one-hot encode."""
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
                NUMERIC,
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )


# %% [markdown]
# ## 1. The problem
#
# ### 1.1 Two versions of Overfit Gym
#
# In the real Overfit Gym, 229 of 1000 members cancel (23%): somewhat
# imbalanced. To see the problem clearly we also build a **rare version**:
# all 771 members who stay, and only 40 of those who cancel, chosen at
# random. 1 cancellation in 20, as in fraud or machine failures. It is
# artificial, and we say so: it is a laboratory to see the effects large.

# %%
gym = load("churn")
y = gym["churn"]  # "yes" = cancels: the class we look for, the "positive" one

chosen = gym[y == "yes"].sample(40, random_state=42).index  # 40 of the 229 who cancel
rare = gym[(y == "no") | gym.index.isin(chosen)]  # filtered: the rows keep their order
y_rare = rare["churn"]

fig, axes = plt.subplots(1, 2, figsize=(8, 2.6), sharey=True)
for ax, (name, labels) in zip(axes, [("Overfit Gym", y), ("Rare version", y_rare)]):
    counts = labels.value_counts().reindex(["no", "yes"])
    ax.bar(["stays", "cancels"], counts.values, color=[BLUE, ORANGE], width=0.6)
    for i, c in enumerate(counts.values):
        ax.text(i, c + 15, f"{c} ({c / len(labels):.1%})", ha="center", color=GREY)
    ax.set_title(name)
axes[0].set_ylabel("Members")
plt.show()

# %% [markdown]
# ### 1.2 Accuracy can fool you
#
# On the rare version: a 70/30 split (stratified, topic 02.2), KNN with
# $k = 15$, and the trivial model that always says "stays".

# %%
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

X_tr, X_te, y_tr, y_te = train_test_split(
    rare.drop(columns="churn"), y_rare, test_size=0.3, stratify=y_rare, random_state=42
)
trivial = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
knn = Pipeline([("prep", prep()), ("knn", KNeighborsClassifier(15))]).fit(X_tr, y_tr)

print(f"Test: {(y_te == 'no').sum()} stay, {(y_te == 'yes').sum()} cancel")
print(f'Always "stays": accuracy {trivial.score(X_te, y_te):.1%}')
print(f"KNN, k = 15:    accuracy {knn.score(X_te, y_te):.1%}")
found = ((knn.predict(X_te) == "yes") & (y_te == "yes")).sum()
print(f"Cancellations KNN finds: {found} of {(y_te == 'yes').sum()}")

# %% [markdown]
# Both 95.1%, and KNN finds **none** of the 12 cancellations: with 1
# cancellation in 20, there is almost never a majority of cancellations
# among 15 neighbours, so KNN says "stays" to everybody. Accuracy mixes the
# two classes in one number, and the big one wins.
#
# A fire alarm that never rings is right almost every day of the year.
# Would you install it?

# %% [markdown]
# ## 2. Evaluating: look at each class separately
#
# ### 2.1 Stratify, and repeat
#
# With 40 cancellations, a 5-fold cross-validation leaves about 8 in each
# test fold. Without stratification, the luck of the shuffle decides how
# many:

# %%
from sklearn.model_selection import KFold, StratifiedKFold

X_rare = rare.drop(columns="churn")
fold_counts = {}
for name, splitter in [
    ("KFold", KFold(5, shuffle=True, random_state=42)),
    ("StratifiedKFold", StratifiedKFold(5, shuffle=True, random_state=42)),
]:
    fold_counts[name] = [
        (y_rare.iloc[test] == "yes").sum() for _, test in splitter.split(X_rare, y_rare)
    ]
pd.DataFrame(fold_counts, index=[f"Fold {i}" for i in range(1, 6)]).T

# %% [markdown]
# With so few positives, every number is noisy: finding **one** more
# cancellation out of 8 moves the recall (section 2.3) by 12 points. So we
# also **repeat** the cross-validation with different shuffles and average:
# `RepeatedStratifiedKFold`. How noisy? The balanced accuracy (section
# 2.4) of logistic regression with class weights (section 4), fold by fold,
# 5 folds repeated 5 times:

# %%
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score

repeated = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
weighted_lr = Pipeline(
    [
        ("prep", prep()),
        ("lr", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ]
)
fold_scores = cross_val_score(
    weighted_lr, X_rare, y_rare, cv=repeated, scoring="balanced_accuracy"
)

fig, ax = plt.subplots(figsize=(7, 1.9))
ax.scatter(
    fold_scores, np.random.default_rng(0).uniform(-0.3, 0.3, 25), s=30, color=BLUE
)
ax.axvline(fold_scores.mean(), color=RED)
ax.text(fold_scores.mean(), 0.42, f" mean {fold_scores.mean():.3f}", color=RED)
ax.set_ylim(-0.5, 0.8)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xlabel("Balanced accuracy of each of the 25 test folds")
plt.show()
print(
    f"From {fold_scores.min():.2f} to {fold_scores.max():.2f}; standard deviation {fold_scores.std():.2f}"
)

# %% [markdown]
# One fold alone could say 0.60 or 0.86 for the same model. The mean of
# the 25 is much steadier.
#
# ### 2.2 The confusion matrix
#
# Back to the **real** gym (23% cancel), KNN on a 70/30 split. The
# confusion matrix counts the four possible outcomes:
#
# - **TP**, true positives: cancellations detected.
# - **FN**, false negatives: cancellations **missed**.
# - **FP**, false positives: false alarms (a member called who was staying).
# - **TN**, true negatives: stayers left alone.
#
# "Positive" is just the class we look for, not something good.

# %%
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

members = gym.drop(columns="churn")
G_tr, G_te, g_tr, g_te = train_test_split(
    members, y, test_size=0.3, stratify=y, random_state=42
)
knn_gym = Pipeline([("prep", prep()), ("knn", KNeighborsClassifier(15))]).fit(
    G_tr, g_tr
)
pred = knn_gym.predict(G_te)

# labels=["yes", "no"]: the positive class first. Without it, scikit-learn
# sorts the labels alphabetically and "no" comes first.
matrix = confusion_matrix(g_te, pred, labels=["yes", "no"])
(tp, fn), (fp, tn) = matrix  # unpack the four cells
print(matrix)

fig, ax = plt.subplots(figsize=(4, 3.4))
ConfusionMatrixDisplay(matrix, display_labels=["cancels", "stays"]).plot(
    ax=ax, cmap="Blues", colorbar=False
)
ax.set_xlabel("Predicted")
ax.set_ylabel("Real")
ax.set_title(f"KNN on 300 test members ({(pred == g_te).mean():.0%} accuracy)")
plt.show()

# %% [markdown]
# ### 2.3 One rate per class
#
# Each rate looks at one row or one column of the matrix:
#
# - **Recall**, or TPR (true positive rate): of those who cancel, how many
#   we **found**. $\text{TP} / (\text{TP} + \text{FN})$.
# - **Specificity**, or TNR (true negative rate): of those who stay, how
#   many we left alone. $\text{TN} / (\text{TN} + \text{FP})$.
# - **Precision**: of those we flagged, how many **really** cancel.
#   $\text{TP} / (\text{TP} + \text{FP})$.

# %%
recall = tp / (tp + fn)
specificity = tn / (tn + fp)
precision = tp / (tp + fp)
print(f"Recall (TPR):      {tp}/{tp + fn} = {recall:.2f}")
print(f"Specificity (TNR): {tn}/{tn + fp} = {specificity:.2f}")
print(f"Precision:         {tp}/{tp + fp} = {precision:.2f}")

# %% [markdown]
# 81% accuracy, but the model finds fewer than **one in three**
# cancellations. When it does flag someone, it is right 7 times in 10.
#
# ### 2.4 One number that is fair to both classes
#
# - **Balanced accuracy** (BAC): the mean of the two rates,
#   $(\text{TPR} + \text{TNR}) / 2$. The trivial model always gets 0.5.
# - **F1**: combines precision and recall of the positive class,
#   $2 \cdot \text{Prec} \cdot \text{TPR} / (\text{Prec} + \text{TPR})$.

# %%
from sklearn.metrics import balanced_accuracy_score, classification_report

print(
    f"Balanced accuracy by hand: {(recall + specificity) / 2:.3f}, "
    f"with scikit-learn: {balanced_accuracy_score(g_te, pred):.3f}"
)
print(f"F1 by hand: {2 * precision * recall / (precision + recall):.2f}\n")
print(classification_report(g_te, pred))

# %% [markdown]
# `classification_report` shows everything at once. The `recall` column
# holds the TNR (row `no`) and the TPR (row `yes`); their mean, `macro avg`
# in that column, is the balanced accuracy.
#
# Which measure? It depends on the business question:
#
# | Measure | Use it when | Example |
# |---|---|---|
# | Recall | Missing a positive is expensive | Fraud, a disease |
# | Precision | Acting on each positive is expensive | Each call costs an agent's time |
# | Balanced accuracy | Both classes matter: a sensible default | Comparing models on the gym |
# | F1 | Only the positive class matters | Searching documents, spam |
# | AUC (section 3) | The ranking matters | Whom do we call first? |
#
# > **Careful.** With text labels, `scoring="recall"` (or `"precision"`,
# > `"f1"`) does not know which label is positive. Use
# > `make_scorer(recall_score, pos_label="yes")`, or turn the class into 0
# > and 1. `"balanced_accuracy"` and `"roc_auc"` need nothing.

# %%
from sklearn.metrics import make_scorer, recall_score

recall_yes = make_scorer(recall_score, pos_label="yes")  # "yes" is the positive class
knn_cv = cross_val_score(
    Pipeline([("prep", prep()), ("knn", KNeighborsClassifier(15))]),
    members,
    y,
    cv=StratifiedKFold(5, shuffle=True, random_state=42),
    scoring=recall_yes,
)
print(f"KNN recall, 5-fold cross-validation: {knn_cv.mean():.2f}")

# %% [markdown]
# ## 3. The decision threshold
#
# ### 3.1 Where the threshold comes from
#
# The model does not answer "cancels" or "stays" directly: it gives a
# **probability** of cancelling. For KNN, the share of the 15 neighbours
# who cancelled. Then `predict()` says "cancels" when that probability is
# **0.5 or more**: that is the threshold. Three real members of the test:

# %%
# column of "yes"
proba = knn_gym.predict_proba(G_te)[:, list(knn_gym.classes_).index("yes")]
three = G_te["customer_id"].isin(["C0176", "C0419", "C0607"]).to_numpy()
pd.DataFrame(
    {
        "member": G_te["customer_id"][three],
        "neighbours who cancelled": (proba[three] * 15).round().astype(int).astype(str)
        + " of 15",
        "probability": proba[three].round(2),
        "at 0.5 says": np.where(proba[three] >= 0.5, "cancels", "stays"),
        "really": g_te[three].map({"yes": "cancelled", "no": "stayed"}),
    }
)

# %% [markdown]
# C0419 had 6 of 15 neighbours who cancelled (0.40): below 0.5, so
# "stays", and she cancelled. The threshold is a **decision rule** applied
# after the model, and we can choose another one. With 0.3:

# %%
fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
for ax, threshold in zip(axes, [0.5, 0.3]):
    decided = np.where(proba >= threshold, "yes", "no")  # our own threshold
    m = confusion_matrix(g_te, decided, labels=["yes", "no"])
    ConfusionMatrixDisplay(m, display_labels=["cancels", "stays"]).plot(
        ax=ax, cmap="Blues", colorbar=False
    )
    tpr, tnr = m[0, 0] / m[0].sum(), m[1, 1] / m[1].sum()
    ax.set_title(f"Threshold {threshold}: TPR {tpr:.2f}, TNR {tnr:.2f}", fontsize=10)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Real")
plt.tight_layout()
plt.show()

# %% [markdown]
# The same model, without retraining: with 0.3 it finds 70% of the
# cancellations instead of 30%, at the price of more false alarms
# (specificity from 0.96 to 0.86). Balanced accuracy, from 0.633 to 0.779.
#
# ### 3.2 The threshold decides the trade-off
#
# Now **logistic regression**, a linear model that gives probabilities,
# with every member: each one predicted by a model that did not see it
# (`cross_val_predict`). How are the probabilities spread for each class?

# %%
from sklearn.model_selection import cross_val_predict

y01 = (y == "yes").astype(int)  # 1 = cancels: simpler for curves and scores
skf = StratifiedKFold(5, shuffle=True, random_state=42)
lr = Pipeline([("prep", prep()), ("lr", LogisticRegression(max_iter=1000))])
p_lr = cross_val_predict(lr, members, y01, cv=skf, method="predict_proba")[:, 1]
p_knn = cross_val_predict(
    Pipeline([("prep", prep()), ("knn", KNeighborsClassifier(15))]),
    members,
    y01,
    cv=skf,
    method="predict_proba",
)[:, 1]

bins = np.linspace(0, 1, 26)
fig, ax = plt.subplots(figsize=(7, 3))
ax.hist(p_lr[y01 == 0], bins, color=BLUE, alpha=0.45, label="Stays (771)")
ax.hist(p_lr[y01 == 1], bins, color=ORANGE, alpha=0.8, label="Cancels (229)")
for t, ls in [(0.5, "-"), (0.2, "--")]:
    ax.axvline(t, color=GREY, ls=ls)
    ax.text(t + 0.01, ax.get_ylim()[1] * 0.9, f"{t}", color=GREY)
ax.set_xlabel("Probability of cancelling given by the model")
ax.set_ylabel("Members")
ax.legend(loc="center right")
plt.show()

# %% [markdown]
# Many members who cancel get low probabilities: the line at 0.5 misses
# half of them. Moving it left finds more, and flags more stayers too. Let
# us move it through every value:

# %%
thresholds = np.linspace(0.01, 0.99, 99)
tpr_curve = [(p_lr[y01 == 1] >= t).mean() for t in thresholds]  # cancellations found
tnr_curve = [(p_lr[y01 == 0] < t).mean() for t in thresholds]  # stayers left alone
bac_curve = (np.array(tpr_curve) + np.array(tnr_curve)) / 2
best_t = thresholds[int(np.argmax(bac_curve))]

fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(thresholds, tpr_curve, color=ORANGE, label="TPR (recall)")
ax.plot(thresholds, tnr_curve, color=BLUE, label="TNR (specificity)")
ax.plot(thresholds, bac_curve, color=RED, lw=2.5, label="Balanced accuracy")
ax.axvline(0.5, color=GREY, lw=1)
ax.axvline(best_t, color=RED, lw=1, ls="--")
ax.text(best_t + 0.01, 0.05, f"best: {best_t:.2f}", color=RED)
ax.set_xlabel("Threshold")
ax.set_ylim(0, 1.02)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3)
ax.set_title("Lower the threshold: find more, alarm more")
plt.show()

for t in [0.5, 0.2]:
    tpr, tnr = (p_lr[y01 == 1] >= t).mean(), (p_lr[y01 == 0] < t).mean()
    print(
        f"Threshold {t}: TPR {tpr:.2f}, TNR {tnr:.2f}, balanced accuracy {(tpr + tnr) / 2:.3f}"
    )

# %% [markdown]
# ### 3.3 The ROC curve: every threshold at once
#
# Each threshold is one point: false alarms ($1 - \text{TNR}$) against
# cancellations found (TPR). All of them together are the **ROC curve**.
# The trivial model is the diagonal; a perfect one, the top left corner.
# The **AUC** is the area under the curve: from 0.5 (chance) to 1.

# %%
from sklearn.metrics import roc_auc_score, roc_curve

fig, ax = plt.subplots(figsize=(4.8, 4.2))
for p, name, colour in [
    (p_lr, "Logistic regression", BLUE),
    (p_knn, "KNN, k = 15", GREEN),
]:
    fpr, tpr, _ = roc_curve(y01, p)
    ax.plot(
        fpr, tpr, color=colour, lw=2, label=f"{name} (AUC {roc_auc_score(y01, p):.2f})"
    )
ax.plot([0, 1], [0, 1], color=GREY, ls=":", label="Trivial model (AUC 0.50)")
for t, marker in [(0.5, "o"), (0.2, "s")]:
    point = ((p_lr[y01 == 0] >= t).mean(), (p_lr[y01 == 1] >= t).mean())
    ax.scatter(*point, color="black", marker=marker, zorder=3)
    ax.annotate(
        f"threshold {t}", point, xytext=(8, -12), textcoords="offset points", fontsize=8
    )
ax.set_xlabel("False positive rate (1 - TNR)")
ax.set_ylabel("True positive rate (TPR)")
ax.set_aspect("equal")
ax.legend(loc="lower right", fontsize=8)
plt.show()

# %% [markdown]
# What the AUC means, in plain words: take one member who cancels and one
# who stays, at random. The AUC is the probability that the model gives
# the one who cancels the **higher** score. We can check it by brute
# force, comparing every pair:

# %%
cancel_scores, stay_scores = p_lr[y01 == 1], p_lr[y01 == 0]
pairs = cancel_scores[:, None] > stay_scores[None, :]  # 229 x 771 comparisons
print(
    f"Share of pairs ranked right: {pairs.mean():.3f}   AUC: {roc_auc_score(y01, p_lr):.3f}"
)

# %% [markdown]
# The same number. The AUC judges the **ranking**, whatever the threshold.
#
# ### 3.4 A good AUC is not a good list
#
# On the rare version (1 cancellation in 20), logistic regression with
# class weights, repeated cross-validation. Several measures at once with
# `cross_validate`:

# %%
from sklearn.model_selection import cross_validate

y_rare01 = (y_rare == "yes").astype(int)
out = cross_validate(
    weighted_lr,
    X_rare,
    y_rare01,
    cv=repeated,
    scoring=["roc_auc", "recall", "precision", "average_precision"],
)
print(
    f"AUC {out['test_roc_auc'].mean():.2f}   recall {out['test_recall'].mean():.2f}   "
    f"precision {out['test_precision'].mean():.2f}"
)

# %% [markdown]
# A good AUC and a good recall, but a precision of about 0.17: of every 6
# members called, only 1 was going to cancel. With very rare positives,
# even a good ranking flags many stayers, simply because there are so many
# of them. The **precision-recall curve** shows that side; its area is
# `average_precision` (the trivial model gets the share of positives,
# 0.05):

# %%
from sklearn.metrics import precision_recall_curve

p_rare = cross_val_predict(
    weighted_lr,
    X_rare,
    y_rare01,
    cv=StratifiedKFold(5, shuffle=True, random_state=42),
    method="predict_proba",
)[:, 1]
prec, rec, _ = precision_recall_curve(y_rare01, p_rare)
fig, ax = plt.subplots(figsize=(5, 3.2))
ax.plot(rec, prec, color=BLUE, lw=2)
ax.axhline(y_rare01.mean(), color=GREY, ls=":")
ax.text(0.02, y_rare01.mean() + 0.03, "trivial model", color=GREY)
ax.set_xlabel("Recall (cancellations found)")
ax.set_ylabel("Precision (flagged who cancel)")
ax.set_title(
    f"Rare version: average precision {out['test_average_precision'].mean():.2f}"
)
plt.show()

# %% [markdown]
# To find most cancellations (recall near 0.8), precision falls to about
# 0.15: the price of searching for a needle in a haystack.
#
# ### 3.5 Choosing the threshold
#
# The threshold is one more **hyper-parameter**: choose it with
# cross-validation on the training data (never on the test), to maximise
# your measure. `TunedThresholdClassifierCV` does it.

# %%
from sklearn.model_selection import TunedThresholdClassifierCV

lr.fit(G_tr, g_tr)  # logistic regression, threshold 0.5
tuned = TunedThresholdClassifierCV(lr, scoring="balanced_accuracy", cv=5).fit(
    G_tr, g_tr
)
print(f"Chosen threshold: {tuned.best_threshold_:.2f}")
print(
    f"Test balanced accuracy: {balanced_accuracy_score(g_te, lr.predict(G_te)):.3f} at 0.5, "
    f"{balanced_accuracy_score(g_te, tuned.predict(G_te)):.3f} tuned"
)

# %% [markdown]
# From 0.5 to 0.21, and balanced accuracy from 0.739 to 0.824, without
# touching the model.
#
# > **Note.** With known costs, the measure can be the money itself. If a
# > retention call costs $c_{FP}$ and losing a member $c_{FN}$, and the
# > probabilities are well calibrated, the cheapest threshold is
# > $c_{FP} / (c_{FP} + c_{FN})$: a call at 10 € against a member lost at
# > 90 € gives 0.1 (exercise 2).

# %% [markdown]
# ## 4. Training: help the model see the rare class
#
# Most algorithms minimise the **overall** error, so the big class weighs
# more, and "always the majority" is already a small error. Remedies:
#
# | Strategy | Idea | Watch out for |
# |---|---|---|
# | Class weights | Mistakes on the rare class cost more | Not every model accepts them |
# | Undersampling | Drop instances of the big class | Information is thrown away |
# | Oversampling | Repeat instances of the rare class | The model may memorise the copies |
# | SMOTE | Create synthetic rare instances | Needs distances: scale first |
# | Threshold | Train as usual, then move it | Needs probabilities that rank well |
#
# ### 4.1 Class weights
#
# Each mistake counts with the weight of its class, so that both classes
# add up to the same: $w_c = n / (2 \cdot n_c)$.

# %%
from sklearn.utils.class_weight import compute_class_weight

for name, labels in [("Overfit Gym", y), ("Rare version", y_rare)]:
    n, n_cancel, n_stay = len(labels), (labels == "yes").sum(), (labels == "no").sum()
    by_hand = n / (2 * n_stay), n / (2 * n_cancel)
    by_sklearn = compute_class_weight(
        "balanced", classes=np.array(["no", "yes"]), y=labels
    )
    print(
        f"{name:13} stays {by_hand[0]:.2f}, cancels {by_hand[1]:.2f}   "
        f"(scikit-learn: {by_sklearn.round(2)})"
    )

# %% [markdown]
# In the rare version a cancellation counts like 19 stays. In code, one
# argument: `LogisticRegression(class_weight="balanced")`. Logistic
# regression, SVMs, trees, forests and `HistGradientBoostingClassifier`
# accept it; KNN and `GradientBoostingClassifier` do not.
#
# ### 4.2 Resampling: change the training data
#
# The `imblearn` samplers change **how many** instances of each class the
# model sees. On the rare version (811 members):

# %%
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler

encoded = prep().fit_transform(X_rare)  # SMOTE needs numbers: preprocess first
samplers = {
    "Original": None,
    "Undersampling": RandomUnderSampler(random_state=42),  # drop stayers at random
    "Oversampling": RandomOverSampler(random_state=42),  # repeat cancellations
    "SMOTE": SMOTE(random_state=42),  # create new cancellations
}
fig, ax = plt.subplots(figsize=(7, 2.6))
for row, (name, sampler) in enumerate(samplers.items()):
    labels = y_rare if sampler is None else sampler.fit_resample(encoded, y_rare)[1]
    stays, cancels = (labels == "no").sum(), (labels == "yes").sum()
    ax.barh(row, stays, color=BLUE, height=0.6)
    ax.barh(
        row,
        cancels,
        left=stays,
        color=ORANGE,
        height=0.6,
        # hatched: synthetic
        hatch="//" if name == "SMOTE" else None,
        edgecolor="white",
    )
    ax.text(
        stays + cancels + 15,
        row,
        f"{stays} stay, {cancels} cancel",
        va="center",
        color=GREY,
    )
ax.set_yticks(range(4), list(samplers))
ax.invert_yaxis()
ax.set_xlim(0, 2200)
ax.set_xlabel("Members the model is trained with")
plt.show()

# %% [markdown]
# ### 4.3 SMOTE: synthetic rare instances
#
# SMOTE takes a cancellation, picks one of its nearest cancellations, and
# creates a new point somewhere on the line between them. Repeat until the
# classes are balanced. Drawn with two attributes (scaled), so we can see
# it:

# %%
two = ["days_since_last_visit", "visits_per_week"]
pair = StandardScaler().fit_transform(rare[two].to_numpy())
new_X, new_y = SMOTE(random_state=42).fit_resample(pair, y_rare.to_numpy())
synthetic = new_X[len(pair) :]  # SMOTE appends the new points at the end

fig, ax = plt.subplots(figsize=(6, 4))
ax.scatter(
    *pair[y_rare.to_numpy() == "no"].T, s=8, color=BLUE, alpha=0.25, label="stays"
)
ax.scatter(
    *synthetic.T,
    s=10,
    color=ORANGE,
    alpha=0.35,
    marker="x",
    label="synthetic cancellation",
)
ax.scatter(
    *pair[y_rare.to_numpy() == "yes"].T,
    s=40,
    color=RED,
    edgecolor="white",
    label="real cancellation (40)",
)
ax.set_xlabel("Days since last visit (scaled)")
ax.set_ylabel("Visits per week (scaled)")
ax.legend(loc="upper right", fontsize=8)
plt.show()

# %% [markdown]
# The synthetic cancellations (crosses) fill the space between the real
# ones (red dots), along lines. They are new members, not copies.
#
# ### 4.4 SMOTE and categorical attributes
#
# After one-hot encoding, SMOTE interpolates the 0s and 1s too, and
# creates members that cannot exist: `contract_monthly = 0.92`, or a member
# who joined "0.7 on a Thursday and 0.3 on a Sunday". How many?

# %%
names = prep().fit(X_rare).get_feature_names_out()
onehot = np.array([n.startswith("cat__") for n in names])  # the one-hot columns
smote_X, smote_y = SMOTE(random_state=42).fit_resample(encoded, y_rare)
created = smote_X[len(encoded) :][:, onehot]  # the synthetic rows, one-hot columns only
impossible = ~np.isin(created, [0, 1]).all(axis=1)  # some value that is not 0 or 1
print(f"Synthetic cancellations with an impossible value: {impossible.mean():.0%}")

# %% [markdown]
# `SMOTENC` is the variant for numeric **and** categorical attributes: it
# interpolates the numeric ones and takes the most frequent category among
# the neighbours. It works on the raw columns (it must know which ones are
# categorical), so it goes before the one-hot encoding. Compared with KNN,
# repeated cross-validation:

# %%
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline

# SMOTENC works on the raw columns: first fill the gaps of age, and keep
# the categories as text. Columns 0 to 5 are then numeric, 6 to 8
# categorical (the identifier is left out).
raw = ColumnTransformer(
    [
        ("num", SimpleImputer(strategy="median"), NUMERIC),
        ("cat", "passthrough", CATEGORICAL),
    ]
)
smotenc_knn = ImbPipeline(
    [
        ("raw", raw),
        ("smote", SMOTENC(categorical_features=[6, 7, 8], random_state=42)),
        (
            "prep",
            ColumnTransformer(
                [
                    ("num", StandardScaler(), list(range(6))),
                    ("cat", OneHotEncoder(handle_unknown="ignore"), [6, 7, 8]),
                ]
            ),
        ),
        ("knn", KNeighborsClassifier(15)),
    ]
)
smote_knn = ImbPipeline(
    [
        ("prep", prep()),
        ("smote", SMOTE(random_state=42)),
        ("knn", KNeighborsClassifier(15)),
    ]
)
for name, model in [("SMOTE", smote_knn), ("SMOTENC", smotenc_knn)]:
    score = cross_val_score(
        model, X_rare, y_rare, cv=repeated, scoring="balanced_accuracy"
    ).mean()
    print(f"KNN with {name:8} balanced accuracy {score:.3f}")

# %% [markdown]
# Here the impossible members do not hurt KNN; `SMOTENC` even does a bit
# worse (with 40 cancellations, differences of 0.03 are within the noise of
# section 2.1). But a model trained on members that cannot exist may behave
# oddly, so check rather than assume. Plain oversampling is the other safe
# option: it only copies real members.
#
# ### 4.5 Resampling only touches the training data
#
# The `imblearn` **`Pipeline`** (not the scikit-learn one) resamples in
# `fit` and does **nothing** in `predict`: the test stays original and
# imbalanced, as in real life. What happens if we resample **before**
# splitting? Copies (or neighbours) of test members end up in training:

# %%
X_enc = prep().fit_transform(X_rare)  # (preprocessing outside, only for this demo)
# wrong: before splitting
X_over, y_over = RandomOverSampler(random_state=42).fit_resample(X_enc, y_rare)
leaky = cross_val_score(
    KNeighborsClassifier(15), X_over, y_over, cv=repeated, scoring="balanced_accuracy"
).mean()
right = cross_val_score(
    ImbPipeline(
        [
            ("prep", prep()),
            ("over", RandomOverSampler(random_state=42)),
            ("knn", KNeighborsClassifier(15)),
        ]
    ),
    X_rare,
    y_rare,
    cv=repeated,
    scoring="balanced_accuracy",
).mean()
print(f"Oversampling before splitting: {leaky:.3f}")
print(f"Oversampling inside the pipeline: {right:.3f}")

# %% [markdown]
# A spectacular and false result: the test folds are full of exact copies
# of training members. Inside the pipeline, the honest number.
#
# > **Careful.** Resample only the training data, inside an `imblearn`
# > pipeline. The final test is always on original, imbalanced data.

# %% [markdown]
# ### 4.6 Every strategy, three models
#
# Logistic regression, KNN and a random forest (topic 04.2, 200 trees) on
# the rare version, balanced accuracy with 5-fold stratified
# cross-validation repeated 5 times. It takes a couple of minutes.

# %%
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")  # some folds give convergence notices; harmless here


def build(model, strategy):
    """The pipeline of one model with one strategy (None if it does not apply)."""
    if strategy == "Class weights":
        if not hasattr(model, "class_weight"):
            return None  # KNN has no class weights
        return ImbPipeline(
            [("prep", prep()), ("m", model.set_params(class_weight="balanced"))]
        )
    if strategy == "Threshold (tuned)":
        return TunedThresholdClassifierCV(
            ImbPipeline([("prep", prep()), ("m", model)]),
            scoring="balanced_accuracy",
            cv=5,
        )
    sampler = {
        "Undersampling": RandomUnderSampler(random_state=42),
        "Oversampling": RandomOverSampler(random_state=42),
        "SMOTE": SMOTE(random_state=42),
    }.get(strategy)
    steps = (
        [("prep", prep())]
        + ([("resample", sampler)] if sampler else [])
        + [("m", model)]
    )
    return ImbPipeline(steps)


from sklearn.base import clone  # noqa: E402

models = {
    "Logistic regression": LogisticRegression(max_iter=1000),
    "KNN, k = 15": KNeighborsClassifier(15),
    "Random forest": RandomForestClassifier(200, random_state=42),
}
strategies = [
    "Nothing",
    "Class weights",
    "Undersampling",
    "Oversampling",
    "SMOTE",
    "Threshold (tuned)",
]
table = pd.DataFrame(index=strategies, columns=list(models), dtype=float)
for model_name, model in models.items():
    for strategy in strategies:
        pipeline = build(clone(model), strategy)  # clone: a fresh, untrained copy
        if pipeline is not None:
            table.loc[strategy, model_name] = cross_val_score(
                pipeline, X_rare, y_rare01, cv=repeated, scoring="balanced_accuracy"
            ).mean()

fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.imshow(
    table.to_numpy(dtype=float), cmap="Blues", vmin=0.45, vmax=0.85, aspect="auto"
)
for i in range(len(strategies)):
    for j in range(len(models)):
        value = table.iloc[i, j]
        text = "no option" if np.isnan(value) else f"{value:.3f}"
        ax.text(
            j,
            i,
            text,
            ha="center",
            va="center",
            color="white" if value > 0.7 else "black",
        )
ax.set_xticks(range(3), list(models))
ax.set_yticks(range(len(strategies)), strategies)
ax.set_title("Balanced accuracy on the rare version")
plt.show()
table.round(3)

# %% [markdown]
# How to read it:
#
# - **Every strategy beats doing nothing**, except some with the random
#   forest. The spread between folds is about 0.07: differences of 0.02
#   mean nothing.
# - **Why the forest does not react**: its trees grow until every leaf is
#   pure, so each cancellation gets its own leaf. A weight on a pure leaf
#   does not change its vote; a copy falls in the same leaf; a SMOTE point
#   lands right next to a real cancellation. Only dropping stayers, or
#   moving the threshold, changes what the forest says.
# - **What the strategies really change**: the ranking hardly moves. Look
#   at the AUC of logistic regression with each strategy:

# %%
auc_by_strategy = {
    strategy: cross_val_score(
        build(LogisticRegression(max_iter=1000), strategy),
        X_rare,
        y_rare01,
        cv=repeated,
        scoring="roc_auc",
    ).mean()
    for strategy in [
        "Nothing",
        "Class weights",
        "Undersampling",
        "Oversampling",
        "SMOTE",
    ]
}
for strategy, auc in auc_by_strategy.items():
    print(f"{strategy:15} AUC {auc:.3f}")

# %% [markdown]
# Almost the same AUC every time: the order of the members barely changes,
# only how many end up above 0.5. Weights and resampling move the
# **threshold in disguise**. So try the cheapest first: class weights, or
# the threshold.

# %% [markdown]
# ## 5. No silver bullet: a recipe
#
# 1. Choose the **measure** first, from the business question.
# 2. Evaluate with **stratified, repeated** cross-validation, and compare
#    with the trivial model.
# 3. Try the cheap remedies first: **class weights** or a tuned
#    **threshold**.
# 4. Treat resampling as one more **hyper-parameter**, inside an `imblearn`
#    pipeline.
# 5. The final test, on **original** imbalanced data.
#
# The recipe in code, with the resampling chosen by the search (an
# `imblearn` pipeline accepts a whole step as a hyper-parameter, as in
# topic 03.2; `"passthrough"` means "no resampling"):

# %%
from sklearn.model_selection import GridSearchCV

recipe = ImbPipeline(
    [
        ("prep", prep()),
        ("resample", "passthrough"),
        ("lr", LogisticRegression(max_iter=1000)),
    ]
)
search = GridSearchCV(
    recipe,
    {
        "resample": [
            "passthrough",
            RandomUnderSampler(random_state=42),
            SMOTE(random_state=42),
        ],
        "lr__class_weight": [None, "balanced"],
    },
    scoring="balanced_accuracy",  # 1. the measure, chosen first
    cv=StratifiedKFold(5, shuffle=True, random_state=42),
)
outer = cross_val_score(
    search,
    X_rare,
    y_rare01,
    cv=StratifiedKFold(5, shuffle=True, random_state=1),
    scoring="balanced_accuracy",
)  # 2. nested, stratified
search.fit(X_rare, y_rare01)  # the final model
print(f"Expected balanced accuracy {outer.mean():.3f}; chosen {search.best_params_}")

# %% [markdown]
# ## 6. Exercises
#
# Each exercise comes with a skeleton: fill in the lines marked `TODO`.
#
# ### Exercise 1: make the forest react
#
# The forest ignored class weights because its leaves are pure. Limit the
# trees (`min_samples_leaf=10`) and try class weights again on the rare
# version. Does it react now?

# %%
# Exercise 1
# TODO: RandomForestClassifier(200, min_samples_leaf=10, class_weight="balanced", random_state=42)
forest = None
# TODO: cross_val_score of ImbPipeline([("prep", prep()), ("m", forest)]) on X_rare, y_rare01,
#       cv=repeated, scoring="balanced_accuracy"; compare with min_samples_leaf=1


# %% [markdown]
# ### Exercise 2: the cheapest threshold
#
# A retention call costs 10 €; losing a member, 90 €. With the probabilities
# `p_lr` of section 3.2, compute the total cost of each threshold
# (`10 * false positives + 90 * false negatives`) and find the cheapest.
# Is it close to $10 / (10 + 90) = 0.1$?

# %%
# Exercise 2
costs = []
for t in thresholds:
    false_pos = None  # TODO: ((p_lr >= t) & (y01 == 0)).sum()
    false_neg = None  # TODO: ((p_lr < t) & (y01 == 1)).sum()
    # TODO: costs.append(10 * false_pos + 90 * false_neg)
# TODO: print(thresholds[np.argmin(costs)]) and plot costs against thresholds


# %% [markdown]
# ### Exercise 3: the real gym
#
# Repeat the logistic regression column of section 4.6 on the real Overfit
# Gym (`members`, `y01`). With 23% of cancellations, do the strategies
# still help? By how much?

# %%
# Exercise 3
for strategy in strategies:
    pipeline = None  # TODO: build(LogisticRegression(max_iter=1000), strategy)
    # TODO: print the mean balanced accuracy with cv=repeated


# %% [markdown]
# ## Summary
#
# - With imbalanced classes, accuracy hides the problem: look at the
#   confusion matrix, recall, precision and balanced accuracy, and compare
#   with the trivial model.
# - The **threshold** sets the trade-off between finding positives and
#   raising false alarms; the **ROC curve** and its AUC judge the ranking
#   across all thresholds. Choose the threshold with cross-validation.
# - **Class weights, resampling** (under, over, SMOTE) and a tuned
#   threshold help the model see the rare class. Resample only the training
#   data, inside an `imblearn` pipeline.
