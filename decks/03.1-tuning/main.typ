// SPDX-FileCopyrightText: 2026 Lisardo Prieto González
// SPDX-FileCopyrightText: Ricardo Aler Mur (original course slides this work derives from)
// SPDX-License-Identifier: CC-BY-NC-SA-4.0
//
// 03.1 Overfitting and hyper-parameter tuning. Rebuilt from the 2025
// slides "Methodology: Hyper-parameter tuning and optimization", with the
// course datasets. Every number comes from running the code shown.

#import "/template/theme/uc3m-slides.typ": *
#import "/decks/course.typ": course-roadmap, cover-author, cover-institution

#show: uc3m-theme.with(
  short-title: [Hyper-parameter tuning],
  keywords: ("hyper-parameters", "overfitting", "underfitting", "validation", "nested cross-validation", "grid search", "random search", "Bayesian optimisation", "Optuna"),
  config-info(
    title: [Overfitting and hyper-parameter tuning],
    subtitle: [Choosing $k$, the depth of a tree and the rest, without cheating],
    author: cover-author,
    institution: cover-institution,
  ),
)

// A row of data split into parts: (share, label, fill, ink) for each one.
#let partition-bar(..parts) = {
  set text(size: size.sm, weight: "semibold")
  grid(
    columns: parts.pos().map(p => p.at(0) * 100%),
    rows: 2em,
    column-gutter: 2pt,
    ..parts.pos().map(((_, label, fill, ink)) => block(width: 100%, height: 100%,
      fill: fill, radius: 3pt, align(center + horizon, text(fill: ink, label)))),
  )
}
#let p-train = (uc3m-blue-tint, uc3m-blue)
#let p-valid = (sem.think.tint, sem.think.main)
#let p-test = (accent, white)

// A box of the diagrams below.
#let step(body, fill: uc3m-blue-tint, ink: uc3m-blue) = block(fill: fill, radius: 4pt,
  inset: (x: 0.7em, y: 0.5em), text(size: size.sm, weight: "semibold", fill: ink, body))

#title-slide()

== Where we are

#course-roadmap(2)

= Overfitting
Learning the noise instead of the pattern.

== Parameters and hyper-parameters

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  definition(title: [Parameters])[
    What the algorithm *learns* from the data: the questions and
    thresholds of a tree, or the stored instances of KNN.
  ],
  definition(title: [Hyper-parameters])[
    What *we choose before* training, and that controls how the algorithm
    learns: `n_neighbors` in KNN, `max_depth` in a tree.
  ],
)

#v(0.4em)

#data-table(
  ([Model], [Some hyper-parameters], [What they control]),
  (
    ([KNN], [`n_neighbors`, `weights`, `metric`], [How many neighbours vote, how much each one weighs, what "close" means]),
    ([Tree], [`max_depth`, `min_samples_leaf`, `criterion`], [How big the tree grows and how it chooses its questions]),
  ),
  prose: true,
)

#tnote[Most hyper-parameters control, directly or not, how *complex* the
model can become.]

== Underfitting and overfitting

#fig(image("/figures/out/hp_poly_fit.svg", width: 80%),
  caption: [Made-up data: a parabola (dashed) measured with noise, like a bad thermometer. Orange: what each model learns.])

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  [- *Underfitting*: too simple, it misses the pattern even in the
    training data],
  [- *Overfitting*: too complex, it learns the *noise* of the training
    data by heart and fails with new data],
)

== When does overfitting happen?

#grid(columns: (1fr, 1fr, 1fr), gutter: 1em,
  [*Noisy data*\
  #small[Classes that overlap, measurement errors: there is noise to
  memorise. #ds[Overfit Gym] is a good example.]],
  [*A very complex model*\
  #small[$k = 1$, a tree with no depth limit: flexible enough to memorise
  every instance.]],
  [*Little data*\
  #small[With few instances, chance patterns look real: a region with no
  orange point just by luck.]],
)

#v(0.4em)

#keyidea[
  Hyper-parameters let us adjust the complexity of the model: enough to
  learn the pattern, not so much as to learn the noise.
]

== Finding the right complexity

#grid(columns: (1.3fr, 1fr), gutter: 1.2em, align: horizon,
  fig(image("/figures/out/hp_complexity.svg", width: 100%),
    caption: [Regression trees on #ds[Gradient Falls], as in topic 02.3
    (trees). Dotted line: the lowest validation error.]),
  [
    - *Training error* always goes down with more complexity
    - *Validation error* goes down, then stays up: after depth 6 every
      value is above the dotted line
    - The small ups and downs after 6 are noise; the trend is what counts
    - To find the best value we need data the model has *not* trained on
  ],
)

= Tuning with a validation partition
Three parts: to train, to choose, to evaluate.

== The trap: choosing with the test data

In topic 02.3 (trees) we chose `max_depth` by looking at the
cross-validation result, and
then reported that same result. That is *cheating a little*:

- We tried many values and kept the best one: part of its advantage is
  luck with that particular data
- The number we report is then *optimistic*: the test data have helped to
  choose the model

#v(0.3em)

#keyidea[
  Data used to choose anything (hyper-parameters, attributes, the model
  itself) cannot then be used to evaluate the result.
]

== Three partitions

#partition-bar(
  (0.6, [Training: 60%], ..p-train),
  (0.2, [Validation: 20%], ..p-valid),
  (0.2, [Test: 20%], ..p-test),
)

#v(0.6em)

+ Train one model per candidate value with the *training* partition
#pause
+ Score each one on the *validation* partition and keep the best value
#pause
+ Retrain with that value on *training + validation*
#pause
+ Evaluate *once* on the *test* partition: that is the estimate
#pause

#tnote[The validation partition is also called the *development set*
(*dev set*).]

== Three partitions: #ds[Overfit Gym]

#grid(columns: (1fr, 1fr), gutter: 1.6em, align: horizon,
  data-table(
    ([KNN, $k$ =], [1], [5], [15], [31], [61]),
    (
      ([Validation], [76.0%], [*81.5%*], [81.0%], [79.5%], [79.5%]),
    ),
  ),
  [
    - Best on validation: $k = 5$
    - Retrained with training + validation (800 members) and evaluated on
      the 200 of the test: *79.0%*
  ],
)

#v(0.6em)

#pitfall[With only 200 members for validation, the differences between
$k = 5$ and $k = 15$ are noise: half a point is one member. One partition
is not enough to choose well. Cross-validation is better.]

== Tuning and training: one method

#align(center, diagram(
  spacing: (1.6em, 1em),
  edge-stroke: 1pt + uc3m-blue-mid,
  node((0, 0), step[Data], name: <d>),
  node((1, 0), step[1\. Tune \ choose the best `max_depth`], name: <t>),
  node((2, 0), step[2\. Train \ with that value], name: <tr>),
  node((3, 0), step(fill: accent, ink: white)[Model], name: <m>),
  edge(<d>, <t>, "-|>"), edge(<t>, <tr>, "-|>"), edge(<tr>, <m>, "-|>"),
  node(enclose: (<t>, <tr>), stroke: (paint: accent, dash: "dashed", thickness: 1pt),
    corner-radius: 6pt, inset: 0.6em),
))

#v(0.6em)

- Seen from outside, tuning and training are *a single learning method*:
  data in, model out
- It is *evaluated* like any other model: train/test or cross-validation
- The *final model* comes from applying the whole method, tuning included,
  to *all* the data. The estimate obtained before is kept

= Tuning with cross-validation
Each candidate value, scored on every fold.

== Inner cross-validation

The 800 members of training + validation, in 3 folds. Each value of $k$ is
scored on each fold, and the averages decide:

#data-table(
  ([], [$k = 1$], [5], [15], [*31*], [61]),
  (
    ([Fold 1], [71.2%], [78.7%], [77.2%], [78.3%], [75.7%]),
    ([Fold 2], [76.0%], [79.0%], [82.0%], [82.0%], [79.8%]),
    ([Fold 3], [74.1%], [78.6%], [83.1%], [85.0%], [82.0%]),
    ([*Average*], [73.8%], [78.7%], [80.8%], [*81.8%*], [79.1%]),
  ),
  highlight-rows: (3,),
)

#v(0.4em)

#small[Best: $k = 31$. Retrained with the 800 members and evaluated on the
test: *80.5%*. Each value is now judged on 800 members, not on 200.]

== Inner and outer evaluation

#grid(columns: (1fr, 1fr), gutter: 1.4em, align: horizon,
  align(center, block(stroke: (paint: accent, thickness: 1.5pt), radius: 6pt, inset: 0.8em, {
    text(size: size.sm, weight: "bold", fill: accent)[Outer: estimate the future]
    v(0.4em)
    block(stroke: (paint: uc3m-blue, dash: "dashed"), radius: 6pt, inset: 0.7em,
      text(size: size.sm, weight: "bold", fill: uc3m-blue)[Inner: choose the hyper-parameters])
  })),
  [
    - *Inner evaluation*: inside the method, compares candidate values
    - *Outer evaluation*: outside, estimates how the whole method will do
      with new data
    - Each can be train/test or cross-validation. With cross-validation in
      both: *nested cross-validation*
  ],
)

== Tuning in scikit-learn: GridSearchCV

#{
set text(size: 0.86em)
```python
from sklearn.model_selection import GridSearchCV
...
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=1/3, random_state=42, stratify=y)
# The two-step method: tune k with 3-fold CV, then train
knn = make_pipeline(StandardScaler(), KNeighborsClassifier())
search = GridSearchCV(
    knn, {"kneighborsclassifier__n_neighbors": [1, 5, 15, 31, 61]},
    cv=KFold(n_splits=3, shuffle=True, random_state=42))
search.fit(X_train, y_train)

print(search.best_params_, f"{search.best_score_:.3f}")
print(f"Test: {search.score(X_test, y_test):.3f}")
```
}

#grid(columns: (1fr, 1fr), gutter: 1.2em,
  [
    #code-file("output", ```text
    {'kneighborsclassifier__n_neighbors': 31} 0.800
    Test: 0.814
    ```)
  ],
  [
    #small[`GridSearchCV` *is* the two-step method: `fit` tunes and then
    retrains with the best value. `best_score_` is the inner result; `Test` is the outer estimate.
    The name of the hyper-parameter is the pipeline step, two underscores,
    and the parameter.]
  ],
)

== Nested cross-validation in scikit-learn

#{
set text(size: 0.86em)
```python
search = GridSearchCV(
    knn, {"kneighborsclassifier__n_neighbors": range(1, 100, 2)},
    cv=KFold(n_splits=3, shuffle=True, random_state=42))  # inner

outer = KFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(search, X, y, cv=outer)        # outer
print(scores.round(3), f"{scores.mean():.3f}")

search.fit(X, y)  # final model: tune and train with all the data
print(search.best_params_)
```
}

#grid(columns: (1fr, 1fr), gutter: 1.2em,
  [
    #code-file("output", ```text
    [0.79  0.825 0.805 0.835 0.815] 0.814
    {'kneighborsclassifier__n_neighbors': 21}
    ```)
  ],
  [
    #small[Each outer fold runs the whole search again, and may choose a
    different $k$. The estimate is *81.4%*. The final model, tuned with all
    the data, uses $k = 21$.]
  ],
)

== How optimistic is the shortcut?

#grid(columns: (1fr, 1fr), gutter: 1em, align: center,
  big-number([81.9%], [best of 50 values of $k$, \ scored with the same 5 folds]),
  big-number([81.4%], [nested cross-validation \ (the honest estimate)], color: accent),
)

#v(0.6em)

- Choosing among 50 values with the same folds that report the result
  adds half a point of *pure luck*
- The more values or hyper-parameters are tried, the larger the gap

#tnote[In topic 02.3 (trees), `max_depth` was chosen this way: its numbers there are
slightly optimistic, as we warned.]

= Searching the space
Grid, random, and smarter.

== Grid search

Try *every combination*. #ds[Gradient Falls], regression tree, MAE in € with
5-fold cross-validation. Rows: `min_samples_leaf`; columns: `max_depth`.

#data-table(
  ([], [2], [4], [6], [8]),
  (
    ([1], [259], [174], [149], [154]),
    ([5], [259], [174], [148], [*146*]),
    ([10], [259], [176], [147], [149]),
    ([20], [259], [175], [155], [155]),
  ),
)

#v(0.4em)

- 4 x 4 = 16 combinations, 5 folds each: *80 trees*
- With 5 hyper-parameters and 10 values each: 100 000 combinations. The
  cost explodes

== Random search

Try a *fixed number* of random combinations (the *budget*). When only some
hyper-parameters matter, it tries many more of their values for the same
cost @bergstra2012random: it is usually the better default.

#fig(image("/figures/out/hp_grid_vs_random.svg", width: 54%),
  caption: [9 tries each. A changes the score, B does not. Top: the score
  for each value of A. Star: best try.])

== The search space

Each hyper-parameter, with its type and range:

#grid(columns: (1fr, 1fr), gutter: 1.2em,
  [
    - *Integer*: `max_depth` from 2 to 15
    - *Real*: a number between 0.001 and 1, such as the learning rate of
      boosting (a later topic, 04.3)
    - *Categorical*: `criterion`, `"squared_error"` or `"absolute_error"`
  ],
  [
    - Ranges that span several powers of ten (0.001 to 1000) are sampled on a
      *logarithmic scale*: as many tries between 0.001 and 0.01 as between
      100 and 1000
    - In scikit-learn: lists for grid search, distributions from
      `scipy.stats` (`randint`, `loguniform`) for random search
  ],
)

== Random search in scikit-learn

#{
set text(size: 0.86em)
```python
from scipy.stats import randint
from sklearn.model_selection import RandomizedSearchCV
...
space = {"max_depth": randint(2, 16),          # integers 2 to 15
         "min_samples_leaf": randint(1, 31),   # integers 1 to 30
         "criterion": ["squared_error", "absolute_error"]}
search = RandomizedSearchCV(
    DecisionTreeRegressor(random_state=42), space, n_iter=20,
    scoring="neg_mean_absolute_error", random_state=42,
    cv=KFold(n_splits=5, shuffle=True, random_state=42))
search.fit(X, y)
print(search.best_params_, f"MAE {-search.best_score_:.0f}")
```
}

#grid(columns: (1fr, 1fr), gutter: 1.2em,
  [
    #code-file("output", ```text
    {'criterion': 'absolute_error',
     'max_depth': 10,
     'min_samples_leaf': 3} MAE 136
    ```)
  ],
  [
    #small[20 combinations out of 840. Better than the whole grid of the
    previous slides (146 €), because it also tried another `criterion`.
    This MAE is the inner result: for an honest estimate, nest it.]
  ],
)

== Bayesian optimisation: learning where to look

#grid(columns: (1.2fr, 1fr), gutter: 1.2em, align: horizon,
  fig(alternatives(
      ..range(1, 5).map(i => image("/figures/out/hp_bayes_" + str(i) + ".svg", width: 92%)),
    ),
    caption: [Band: uncertainty. Below: promise; its peak is the next try.]),
  [
    Grid and random search are *blind*: they ignore what they have seen.
    Model-based (*Bayesian*) optimisation:

    + Tries a few values
    + Fits a *surrogate model* that predicts the score from the
      hyper-parameters
    + Tries next where the surrogate promises most: high predicted score
      or high uncertainty
    + Repeats until the budget runs out
  ],
)

== Bayesian optimisation in practice: Optuna

#{
set text(size: 0.86em)
```python
import optuna
...
def objective(trial):
    tree = DecisionTreeRegressor(
        max_depth=trial.suggest_int("max_depth", 2, 15),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 30),
        criterion=trial.suggest_categorical(
            "criterion", ["squared_error", "absolute_error"]),
        random_state=42)
    return -cross_val_score(tree, X, y, cv=cv,
                            scoring="neg_mean_absolute_error").mean()
study = optuna.create_study(direction="minimize",
                            sampler=optuna.samplers.TPESampler(seed=42))
study.optimize(objective, n_trials=20)
print(study.best_params, f"MAE {study.best_value:.0f}")
```
}

#grid(columns: (1fr, 1fr), gutter: 1.2em,
  [
    #code-file("output", ```text
    {'max_depth': 10,
     'min_samples_leaf': 5,
     'criterion': 'absolute_error'} MAE 139
    ```)
  ],
  [
    #small[*Optuna* @akiba2019optuna is the most widely used library today
    (`pip install optuna`). scikit-optimize, used in earlier years, is no
    longer maintained.]
  ],
)

== Some practical advice

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  [
    - *Start with a small budget*, see how long it takes, then increase it
    - If the best value is at the *edge* of the range, widen the range and
      search again
  ],
  [
    - Always compare with the *default* hyper-parameters: tuning does not
      always help
    - With few hyper-parameters, random and Bayesian search find similar
      results (136 € and 139 € here). Bayesian pays off when each try is
      expensive
  ],
)

#focus-slide[
  Scaling inside cross-validation: \
  are we leaking information? \
  #text(size: 0.7em)[Next: *preprocessing and pipelines* (topic 03.2)]
]

== Summary

#takeaways(
  [Hyper-parameters control *complexity*: too little underfits, too much overfits. The right amount is found on data the model has not seen.],
  [Data used to *choose* cannot *evaluate*: validation (inner) to choose, test or nested cross-validation (outer) to estimate.],
  [Tuning + training is one method: `GridSearchCV`, `RandomizedSearchCV` or Optuna, applied to all the data for the final model.],
)

== References

#references(bibliography("/references/mlfbdm.bib", title: none, style: "ieee"))

#closing-slide(
  name: [Lisardo Prieto González],
  email: "lpgonzal@inf.uc3m.es",
  photo: "/assets/people/lpgonzal.jpg",
)[Machine Learning for Business Decision Making]
