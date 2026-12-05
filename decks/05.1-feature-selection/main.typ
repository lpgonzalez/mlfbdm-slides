// SPDX-FileCopyrightText: 2026 Lisardo Prieto González
// SPDX-License-Identifier: CC-BY-NC-SA-4.0
//
// 05.1 Feature selection: filter and wrapper methods.
// Rebuilt from the 2025 slides of the course with the new template.

#import "/template/theme/uc3m-slides.typ": *

#show: uc3m-theme.with(
  short-title: [Feature selection],
  keywords: ("feature selection", "filter methods", "wrapper methods", "SelectKBest", "mutual information"),
  config-info(
    title: [Feature selection],
    subtitle: [Filter and wrapper methods],
    author: [Lisardo Prieto González],
    institution: [Universidad Carlos III de Madrid],
    date: datetime(year: 2026, month: 11, day: 26),
  ),
  config-common(datetime-format: "[month repr:long] [year]"),
)

#title-slide()

== Where we are

#roadmap(
  (
    [Introduction to machine learning],
    [Basic models for classification and regression],
    [Methodology: evaluation, tuning, pipelines],
    [Advanced models: SVMs, ensembles],
    ([Preprocessing], ([Feature selection], [Feature generation: PCA])),
    [Imbalanced learning],
  ),
  current: 4,
)

= Why select features
Not every column in the table helps the model.

== What is feature selection?

#definition(title: [Feature selection])[
  Choosing a *subset of the input attributes* and training the model only
  with them. The attributes themselves are not changed: some are kept and
  the rest are dropped.
]

#v(0.6em)

#grid(columns: (1fr, 1fr), gutter: 1.2em,
  example(title: [Irrelevant attribute])[
    Eye colour, to predict whether a customer will repay a loan.
  ],
  example(title: [Redundant attribute])[
    Salary and social class: once we know one, the other adds little.
  ],
)

== Why it matters

- *Better generalisation*: irrelevant attributes give the model extra
  freedom to fit noise, which leads to overfitting
- *Faster training*: cost grows with the number of attributes $m$
  (a decision tree is roughly $O(n dot m^2)$)
- *Some models get confused*: KNN measures distances with every
  attribute, useful or not
- *Understanding*: knowing which attributes matter is valuable in itself,
  for instance which customer behaviours anticipate a cancellation

#keyidea[Fewer, better attributes: simpler models that generalise better.]

== Irrelevant attributes hurt some models more than others

#fig(
  image("/figures/out/fs_irrelevant.svg", height: 7.4cm),
  caption: [Two relevant features plus random ones. 1000 instances per class, 5-fold CV.],
)

#tnote[KNN falls from 0.90 to 0.72 with 100 random columns, while logistic
regression barely moves: it can give those columns a weight close to zero.]

== The curse of dimensionality

#grid(columns: (1.15fr, 1fr), gutter: 1.4em,
  [
    - Even if *all* attributes are relevant, the number of instances needed
      to learn well grows very quickly with the number of attributes
    - With a fixed amount of data, accuracy drops as dimensions grow
    - Rule of thumb for linear models: at least *5 instances per attribute*
  ],
  think(title: [An analogy])[
    Finding a friend on a 100 m street is easy. In a 100 m square park it
    takes longer, and in a 100 m cube building, much longer. Each new
    dimension makes the space emptier for the same number of people.
  ],
)

== Two families of methods

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  definition(title: [Filter])[
    Scores *each attribute on its own* with a quick statistic (correlation
    with the class, mutual information...), ranks them and keeps the best.
    No model is trained.
  ],
  definition(title: [Wrapper])[
    Scores *subsets of attributes* by training a model with each subset and
    measuring its performance on validation data.
  ],
)

#v(0.6em)

#keyidea[Filters are fast but look at attributes one by one. Wrappers see how
attributes work together, at a much higher cost.]

= Filter methods
Rank attributes individually, keep the top ones.

== How a filter works

#align(center, pipeline-diagram((
  ([Score each attribute against the class], "transformer"),
  ([Rank], "transformer"),
  ([Keep the top $k$], "transformer"),
  ([Model], "estimator"),
)))

#v(0.8em)

- An attribute is useful if *knowing its value helps predict the class*
  - Car speed is related to having an accident; the driver's ID number is not
  - Salary is (inversely) related to credit default
- The number of attributes to keep, $k$, is a *hyper-parameter*: tune it
  with cross-validation, like any other

== Common scoring functions

All of them answer the same question: *how much does this attribute tell us
about the class?* They differ in the kind of relation they can see.

#data-table(
  ([Score], [Sees], [Works with], [scikit-learn]),
  (
    ([F-score (ANOVA)], [Differences between class means], [Numeric, incl. one-hot 0/1], [`f_classif`]),
    ([Mutual information], [Any relation, also non-linear], [Numeric and categorical], [`mutual_info_classif`]),
    ([Chi-square], [Counts that differ from chance], [Non-negative: counts, one-hot], [`chi2`]),
    ([Pearson correlation], [Linear relation], [Numeric target (regression)], [`r_regression`]),
  ),
)

#tnote[Information gain, as in decision trees, is mutual information
computed on discrete values.]

== Which one with mixed attributes?

Real data mix numeric and categorical attributes. In practice:

+ *Encode first*: after one-hot encoding every column is numeric, so any of
  the scores can be computed on all of them
+ *Mutual information* is the safest general choice: it detects any kind of
  relation, at a higher computational cost
+ *F-score* is very fast, but only sees differences in the mean
+ *Not sure? Let the data decide*: one score per pipeline cannot be mixed,
  but the score can be tuned as one more hyper-parameter

```python
param_grid = {"select__score_func": [f_classif, mutual_info_classif],
              "select__k": [5, 10, 15, 20]}
```

== The F-score, intuitively

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  [
    $ F_i = (mu_i^((1)) - mu_i^((0)))^2 / ((sigma_i^((1)))^2 + (sigma_i^((0)))^2) $

    #small[$i$: the attribute being scored. $mu_i^((1))$, $mu_i^((0))$: its mean
    among class 1 (cancel) and class 0 (stay). $sigma_i^((1))$,
    $sigma_i^((0))$: its standard deviation in each class.]

    - *Numerator*: how far apart the two class means are
    - *Denominator*: how spread out each class is
  ],
  example(title: [Two attributes for churn])[
    If customers who cancel log in 2 times a month and those who stay
    log in 15, with little spread, login frequency gets a *high* score.
    If both groups are around 38 years old, age gets a *low* one.
  ],
)

== Filter methods: pros and cons

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  [
    *Advantages*
    - Very fast, even with thousands of attributes
    - Independent of the model you use later
  ],
  [
    *Disadvantages*
    - Redundant attributes are *not* removed: two copies of the same
      information both get a high score
    - Attributes are judged *alone*, so interactions are missed
  ],
)

== Attribute interaction

#fig(
  image("/figures/out/fs_interaction.svg", height: 7.2cm),
  caption: [Each attribute alone cannot tell the classes apart. Together, a line separates them.],
)

#tnote[Classic text example: the words "artificial" and "intelligence" both
appear in computer science and anthropology books, but books with *both* are
almost always about computer science.]

= Wrapper methods
Let a model judge whole subsets of attributes.

== Searching the space of subsets

- With $n$ attributes there are $2^n$ possible subsets
  - $n = 10$: 1,024 subsets; $n = 20$: about a million; $n = 30$: about a billion
- Trying them all (*exhaustive search*) is only possible for very small $n$
- Instead, we search *greedily*: add or remove one attribute at a time

#pitfall[Every subset tried means training and validating a model. With
cross-validation, that is $k$ models per subset.]

== Forward selection: the procedure

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  [
    + Start with an *empty* set of attributes
    + For *each attribute not yet in the set*, train a model with the set
      plus that attribute and measure its validation accuracy
    + Add the attribute that gave the best accuracy
    + Go back to step 2 while the accuracy keeps improving
  ],
  think(title: [An analogy])[
    Picking a five-a-side team: first choose the best single player. Then,
    try each remaining player *alongside* the first and keep the best pair.
    Keep adding players while the team gets better.
  ],
)

== Forward selection: an example

Predicting whether to play tennis from four attributes. Each cell is the
validation accuracy of a model trained with the set on the left plus that
attribute.

#data-table(
  ([Current set], [+ Outlook], [+ Temperature], [+ Humidity], [+ Windy], [Add]),
  (
    ([(empty)], [51%], [*82%*], [52%], [50%], [Temperature]),
    ([Temperature], [*85%*], [], [80%], [81%], [Outlook]),
    ([Temperature, Outlook], [], [], [*87%*], [80%], [Humidity]),
    ([Temp., Outlook, Humidity], [], [], [], [85%], [Stop: 85% < 87%]),
  ),
)

#v(0.4em)

Result: *{Temperature, Outlook, Humidity}*, with 87% accuracy.

#tnote[*Backward elimination* is the mirror image: start with all attributes
and remove one at a time while the score does not get worse.]

== Wrapper methods: pros and cons

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  [
    *Advantages*
    - Evaluate *subsets*, so interactions and redundancy are taken into account
    - The subset is tailored to the model you will actually use
  ],
  [
    *Disadvantages*
    - Slow: many models must be trained
    - The subset may not suit a different model
    - Can overfit the validation data if many subsets are tried
  ],
)

= In practice
Feature selection is one more step of the pipeline.

== Feature selection in scikit-learn

```python
from sklearn.feature_selection import SelectKBest, f_classif, SequentialFeatureSelector
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

pipe = Pipeline([
    ("prep", preprocessor),                    # imputation, encoding, scaling
    ("select", SelectKBest(score_func=f_classif)),
    ("model", model),
])
search = GridSearchCV(pipe, {"select__k": [5, 10, 15, 20, "all"]}, cv=5)
search.fit(X_train, y_train)

# Wrapper alternative: SequentialFeatureSelector(model, direction="forward")
```

#tnote[`SelectKBest` works on the columns *after* encoding, so one categorical
attribute may become several columns. Use `get_feature_names_out()` on the
fitted pipeline to see which ones were kept.]

== Common mistakes

#grid(columns: (1.3fr, 1fr), gutter: 1.2em,
  pitfall(title: [Selecting before splitting])[
    Scoring attributes on the whole dataset lets the test set influence the
    choice, so the evaluation is optimistic. Keep selection *inside the
    pipeline*, fitted on training data only.
  ],
  pitfall(title: [Not tuning $k$])[
    The number of attributes is a hyper-parameter. Pick it with
    cross-validation, not by eye.
  ],
)

#v(0.6em)

#think[Some models already select attributes on their own: shallow decision
trees, or Lasso regularisation in linear models. Feature selection may add
little for them.]

== Summary

#takeaways(
  [Irrelevant and redundant attributes slow learning and can cause overfitting, especially for distance-based models such as KNN.],
  [Filter methods score attributes one by one: fast, but blind to interactions and redundancy.],
  [Wrapper methods score subsets with a model: they capture interactions, at a much higher cost.],
  [Put feature selection inside the pipeline and tune the number of attributes with cross-validation.],
)

#closing-slide(
  name: [Lisardo Prieto González],
  email: "lpgonzal@inf.uc3m.es",
  photo: "/assets/people/lpgonzal.jpg",
)[Machine Learning for Business Decision Making]
