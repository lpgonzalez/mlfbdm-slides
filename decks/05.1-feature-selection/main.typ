// SPDX-FileCopyrightText: 2026 Lisardo Prieto González
// SPDX-FileCopyrightText: Ricardo Aler Mur (original course slides this work derives from)
// SPDX-License-Identifier: CC-BY-NC-SA-4.0
//
// 05.1 Feature selection: filter and wrapper methods.
// Rebuilt from the 2025 slides of the course with the new template. The
// examples use the course datasets; every number comes from running the code
// shown.

#import "/template/theme/uc3m-slides.typ": *
#import "/decks/course.typ": course-roadmap, cover-author, cover-institution

#show: uc3m-theme.with(
  short-title: [Feature selection],
  keywords: ("feature selection", "filter methods", "wrapper methods", "SelectKBest", "mutual information"),
  config-info(
    title: [Feature selection],
    subtitle: [Filter and wrapper methods],
    author: cover-author,
    institution: cover-institution,
  ),
)

#title-slide()

== Where we are

#course-roadmap(4)

= Why select features
Not every column in the table helps the model.

== What is feature selection?

#definition(title: [Feature selection])[
  Choosing a *subset of the input attributes* and training the model only
  with them @guyon2003introduction. The attributes themselves are not changed: some are kept and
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
- *Faster training*: the work grows with the number of attributes
- *Some models get confused*: KNN measures distances with every
  attribute, useful or not
- *Understanding*: knowing which attributes matter is valuable in itself,
  for instance which behaviours of the members of #ds[Overfit Gym]
  anticipate a cancellation

#keyidea[Fewer, better attributes: simpler models that generalise better.]

== Irrelevant attributes hurt some models more than others

#fig(
  image("/figures/out/fs_irrelevant.svg", height: 7.4cm),
  caption: [Two relevant features plus random ones. 1000 instances per class, 5-fold CV.],
)

#tnote[Made-up data. KNN falls from 0.90 to 0.72 with 100 random columns,
while logistic regression (a linear model, like the linear SVM of topic
04.1, that gives probabilities) barely moves: it can give those
columns a weight close to zero.]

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
  prose: true,
)

#tnote[Mutual information: how much knowing the attribute lowers the
uncertainty (the entropy of topic 02.3) about the class. The information
gain of decision trees is the same idea.]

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

#grid(columns: (1fr, 1fr), gutter: 1.4em, align: horizon,
  [
    $ F_i = (mu_i^((1)) - mu_i^((0)))^2 / ((sigma_i^((1)))^2 + (sigma_i^((0)))^2) $

    - *Numerator*: how far apart the two class means are
    - *Denominator*: how spread out each class is
  ],
  notation(
    ($i$, [the attribute being scored]),
    ($mu_i^((1)), mu_i^((0))$, [*mu*: its mean among the members who cancel (1) and who stay (0)]),
    ($sigma_i^((1)), sigma_i^((0))$, [*sigma*: its standard deviation in each class]),
  ),
)

#small[A simplified version of what `f_classif` computes (an analysis of
variance, ANOVA): the idea is the same, the exact formula weighs the class
sizes.]

== Filter scores on #ds[Overfit Gym]

#grid(columns: (1fr, 1fr), gutter: 1.6em, align: horizon,
  data-table(
    ([Column (after one-hot)], [F-score], [Mutual inf.]),
    (
      ([`days_since_last_visit`], [134.4], [0.048]),
      ([`complaints_3m`], [81.3], [0.025]),
      ([`visits_per_week`], [76.1], [0.052]),
      ([`contract_monthly`], [68.0], [0.026]),
      ([`monthly_fee`], [64.8], [0.033]),
      ([`tenure_months`], [25.4], [0.010]),
      ([`signup_weekday_Mon`], [6.7], [0.002]),
      ([`age`], [0.5], [0.000]),
    ),
  ),
  [
    - The top of the list makes sense: recent visits, complaints, contract
    - `age` and most weekdays score near 0: they have nothing to do with
      churn in this dataset
    - But *Monday* scores 6.7: chance. With many columns, some always look
      good by luck
    - Mutual information is noisier with little data: it gives Thursday
      0.035, more than `complaints_3m`
  ],
)

== Does selecting help on #ds[Overfit Gym]?

#grid(columns: (1fr, 1fr), gutter: 1.6em, align: horizon,
  data-table(
    ([KNN, $k = 15$, 5-fold CV], [Accuracy]),
    (
      ([All 17 columns], [82.7%]),
      ([Best $k$ columns, tuned (nested)], [82.2%]),
      ([Adding 50 columns of random noise], [78.9%]),
      ([Same, keeping the best 10], [81.3%]),
    ),
  ),
  [
    - On the real data, *little to gain*: only a few columns are useless,
      and KNN copes
    - Add 50 useless columns and KNN *drops* almost 4 points; a filter in
      the pipeline brings most of it *back*
    - Selection pays off when there are *many* attributes and many of them
      are irrelevant (texts, genes, sensors)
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
      information both get a high score. On #ds[Overfit Gym], `contract`
      (68.0) and `monthly_fee` (64.8): monthly members pay more (49 € against
      37 € on average), so the fee says much the same as the contract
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

- With $n$ attributes there are $2^n$ possible subsets (each one in or out)
  - $n = 10$: 1,024 subsets; $n = 20$: about a million; $n = 30$: about a billion
- Trying them all (*exhaustive search*) is only possible for very small $n$
- Instead, we search *greedily*: add or remove one attribute at a time
  @kohavi1997wrappers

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

#small[*Backward elimination* is the mirror image: start with all attributes
and remove one at a time while the score does not get worse.]

== Forward selection on #ds[Overfit Gym]

A wrapper works with any model: here, a logistic regression with 5-fold
CV, on the 9 original attributes. Each step adds the attribute that gives
the best accuracy with those already chosen:

#grid(columns: (1fr, 1fr), gutter: 1.6em, align: horizon,
  data-table(
    ([Step], [Adds], [Accuracy]),
    (
      ([1], [`days_since_last_visit`], [80.0%]),
      ([2], [`complaints_3m`], [81.4%]),
      ([3], [`monthly_fee`], [82.0%]),
      ([...], [...], [...]),
      ([6], [`contract`], [*83.8%*]),
      ([7], [`signup_weekday`], [83.8%]),
      ([...], [...], [...]),
      ([9], [`age`], [83.4%]),
    ),
    highlight-rows: (4,),
  ),
  [
    - "Stop when it does not improve" stops at step 7 (a tie): 6 of the 9
      attributes give 83.8%, more than all 9 (83.4%)
    - `contract` adds only 0.3 points: once `monthly_fee` is in, it is
      almost *redundant*
    - But that best step was chosen with the same cross-validation, so it
      is *optimistic* (topic 03.1): nest it
  ],
)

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

#{
set text(size: 0.86em)
```python
from sklearn.feature_selection import SelectKBest, f_classif
model = Pipeline([("prep", prep),                       # as in topic 03.2
                  ("select", SelectKBest(score_func=f_classif)),
                  ("knn", KNeighborsClassifier(15))])
search = GridSearchCV(model, {"select__k": [3, 5, 8, 10, 13, 17]},
                      cv=KFold(n_splits=3, shuffle=True, random_state=42))
outer = cross_val_score(search, members, y, cv=cv)      # nested
search.fit(members, y)
print(f"{outer.mean():.3f}", search.best_params_)
print(search.best_estimator_[:2].get_feature_names_out())
```
}

#grid(columns: (1.3fr, 1fr), gutter: 1.2em,
  code-file("output", ```text
  0.822 {'select__k': 8}
  ['num__tenure_months' 'num__monthly_fee' 'num__visits_per_week'
   'num__days_since_last_visit' 'num__complaints_3m'
   'cat__contract_annual' 'cat__contract_monthly'
   'cat__signup_weekday_Mon']
  ```),
  small[`SelectKBest` works on the columns *after* encoding: a categorical
  attribute may keep some of its columns (Monday) and drop others. Wrapper:
  `SequentialFeatureSelector(model, direction="forward")`.],
)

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

#think[Some models select on their own: shallow trees, or linear models with
a *Lasso* penalty (it pushes useless weights to zero).]

#focus-slide[
  Selecting keeps some columns and drops the rest. \
  What if we *combined* them into new ones? \
  #text(size: 0.7em)[Next: *PCA* (topic 05.2)]
]

== Summary

#takeaways(
  [Irrelevant and redundant attributes slow learning and can cause overfitting, especially for distance-based models such as KNN.],
  [Filter methods score attributes one by one: fast, but blind to interactions and redundancy.],
  [Wrapper methods score subsets with a model: they capture interactions, at a much higher cost.],
  [Put feature selection inside the pipeline and tune the number of attributes with cross-validation.],
)

== References

#references(bibliography("/references/mlfbdm.bib", title: none, style: "ieee"))

#closing-slide(
  name: [Lisardo Prieto González],
  email: "lpgonzal@inf.uc3m.es",
  photo: "/assets/people/lpgonzal.jpg",
)[Machine Learning for Business Decision Making]
