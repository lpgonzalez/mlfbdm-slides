// SPDX-FileCopyrightText: 2026 Lisardo Prieto González
// SPDX-FileCopyrightText: Ricardo Aler Mur (original course slides this work derives from)
// SPDX-License-Identifier: CC-BY-NC-SA-4.0
//
// 02.2 Model evaluation. Rebuilt from the 2025 slides "Methodology: Model
// evaluation", now taught before decision trees, with the course datasets.

#import "/template/theme/uc3m-slides.typ": *
#import "/decks/course.typ": course-roadmap, cover-author, cover-institution

#show: uc3m-theme.with(
  short-title: [Model evaluation],
  keywords: ("model evaluation", "train/test", "holdout", "cross-validation", "accuracy", "MAE", "RMSE", "R2", "dummy model"),
  config-info(
    title: [Model evaluation],
    subtitle: [How good will a model be with data it has never seen?],
    author: cover-author,
    institution: cover-institution,
  ),
)

// A row of data split into training (blue) and test (orange) parts.
#let split-bar(train: 2 / 3, train-label: [Training: 2/3], test-label: [Test: 1/3]) = {
  set text(size: size.sm, weight: "semibold")
  grid(
    columns: (train * 100%, 1fr),
    rows: 2em,
    block(width: 100%, height: 100%, fill: uc3m-blue-tint, stroke: 0.6pt + uc3m-blue-soft,
      radius: (left: 3pt), align(center + horizon, text(fill: uc3m-blue, train-label))),
    block(width: 100%, height: 100%, fill: accent, radius: (right: 3pt),
      align(center + horizon, text(fill: white, test-label))),
  )
}

#title-slide()

== Where we are

#course-roadmap(1)

= Why evaluate
A model is only useful with data it has not seen.

== The question we left open

#grid(columns: (1fr, 1.6fr), gutter: 1.2em, align: horizon,
  [
    #ds[Overfit Gym], KNN, accuracy for each $k$:

    - *Training data*: $k = 1$ gets *100%* (each member is its own
      nearest neighbour)
    - *New members*: $k = 1$ is the *worst*
    - Above $k approx 7$: around 81%
  ],
  fig(image("/figures/out/eval_k_curve.svg", width: 92%),
    caption: [Accuracy: share of members whose churn is predicted right.]),
)

#keyidea[Never evaluate a model with the data used to train it.]

== What we want to know, and why

The *performance* of a model: a measure of how well it does, such as the
accuracy. Measured on *new* data, because:

#grid(columns: (1fr, 1fr, 1fr), gutter: 1em,
  [*It may not generalise*\
  #small[It can learn the training data by heart, noise included
  (*overfitting*), and fail with new cases.]],
  [*The data have limits*\
  #small[If the classes overlap, no model gets everything right. How much
  can we expect?]],
  [*The business asks*\
  #small[Do we use it? How many of the members who will cancel will it
  catch? A number is needed before deciding.]],
)

#v(0.4em)

#definition(title: [Model evaluation])[
  Estimating how well a model will do with data it has never seen. Two
  common ways: *train/test* and *cross-validation*.
]

= Train/test
Keep part of the data apart, to test the model.

== The train/test method (holdout)

#split-bar()

#v(0.6em)

+ *Shuffle* the data and split it: 2/3 to train, 1/3 to test
#pause
+ Train the model with the *training* partition only
#pause
+ Predict the *test* partition and compare with the actual answers
#pause

#v(0.6em)

#tnote[Shuffling first matters: if the file is sorted (by date, by
district...), the last third is not like the rest.]

== Counting the hits: accuracy

$ "accuracy" = 1 / n sum_(k=1)^n [hat(y)_k = y_k] $

#notation(
  ($n$, [number of instances in the test partition]),
  ($y_k$, [actual answer for test instance $k$; $hat(y)_k$ ("y hat"), the model's prediction]),
  ($sum_(k=1)^n [hat(y)_k = y_k]$, [add up 1 for each right prediction, 0 for each wrong one ($sum$: *capital sigma*, "sum of")]),
)

#example[334 test members, 276 predicted right: accuracy 276 / 334 =
82.6%. The *error rate* is the rest, 17.4%.]

== And then, the final model

#grid(columns: (1fr, 1fr), gutter: 1.6em,
  [
    + Train/test gives a *number*: 82.6% on the test partition
    + That model is *discarded*
    + The *final model* is trained with *all* the data
    + We report 82.6% as its expected accuracy
  ],
  [
    #keyidea[
      Evaluating gives a *number*, not a model. The model we use is always
      trained with all the data.
    ]
    #small[The estimate is slightly *pessimistic*: the final model learnt
    from more data than the one we tested, so it should be at least as
    good.]
  ],
)

== Train/test in scikit-learn

#grid(columns: (1.6fr, 1fr), gutter: 1em,
  ```python
  from sklearn.model_selection import train_test_split
  ...  # X, y: Overfit Gym, as in topic 02.1, plus the monthly fee

  # 1. Split: 2/3 to train, 1/3 to test
  X_train, X_test, y_train, y_test = train_test_split(
      X, y, test_size=1/3, random_state=42, stratify=y)

  # 2. Train with one part, evaluate with the other
  knn = make_pipeline(StandardScaler(), KNeighborsClassifier(15))
  knn.fit(X_train, y_train)
  print(f"Test accuracy: {knn.score(X_test, y_test):.3f}")

  # 3. Final model, with all the data
  final = make_pipeline(StandardScaler(), KNeighborsClassifier(15))
  final.fit(X, y)
  ```,
  [
    #code-file("output", ```text
    Test accuracy: 0.826
    ```)
    #v(0.5em)
    #small[`random_state=42` fixes the shuffle, so the result is the same
    every time. `stratify=y` keeps 23% of cancellations in both partitions (more
    on this later).]
  ],
)

== How big should the test partition be?

#grid(columns: (1fr, 1.15fr), gutter: 1.2em, align: horizon,
  [
    A dilemma:
    - *Larger test*: more precise estimate
    - but *smaller training*: a worse model

    An accuracy measured on few instances is uncertain. A 95% *confidence
    interval* is a range that holds the true accuracy 95 times in 100:
    - 90% on 100 instances: between *83% and 95%*
    - 82.6% on #ds[Overfit Gym]'s 334: about *±4 points*

  ],
  fig(image("/figures/out/eval_ci_width.svg", width: 100%),
    caption: [Margin of error of the measured accuracy, by size of the test partition.]),
)

== Choosing the split for a problem (1): how many to test

2/3 and 1/3 is a habit, not a rule. Start from the precision you need
@beleites2013sample.

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  [
    Instances the test partition needs:

    $ n approx (z^2 dot f (1 - f)) / E^2 $

    #notation(
      ($f$, [accuracy we expect, as a proportion: 0.80 for 80%]),
      ($E$, [margin of error we accept: 0.05 for ±5 points]),
      ($z$, [depends on the confidence wanted: 1.645 for 90%, *1.96 for
        95%* (the usual), 2.576 for 99%]),
    )
  ],
  [
    #data-table(
      ([#ds[Overfit Gym], $f approx 0.80$, 95%], [Margin], [Test needs]),
      (
        ([Rough idea], [±5 points], [246]),
        ([Usual], [±3 points], [683]),
        ([Precise], [±2 points], [1537]),
      ),
    )
    #v(0.4em)
    #small[With ±3 points, only 317 of the 1000 members would be left to
    train. Is that enough? The next slide tells.]
  ],
)

== Choosing the split for a problem (2): how many to train

#grid(columns: (1fr, 1.2fr), gutter: 1.2em, align: horizon,
  [
    A *learning curve*: accuracy on new members as the training set grows.

    - #ds[Overfit Gym]: it rises up to about *500 members*, then barely moves
    - So 500 to train and up to *500 to test* (±3.5 points): 50/50 works
      here
    - If the curve were still rising at the end, every member would be
      needed for training: use *cross-validation*

    #small[In scikit-learn: `sklearn.model_selection.learning_curve`.]
  ],
  fig(image("/figures/out/eval_learning_curve.svg", width: 100%),
    caption: [Mean of 30 random splits; the shaded band is the spread between them.]),
)

== Uncertainty and test size in Python

#grid(columns: (1.35fr, 1fr), gutter: 1em,
  [
    ```python
    from statsmodels.stats.proportion import (
        proportion_confint, samplesize_confint_proportion)

    # 95% interval: 276 hits out of 334
    low, high = proportion_confint(276, 334, method="wilson")
    print(f"{low:.3f} to {high:.3f}")
    # Test size for 80% accuracy, +/- 3 points
    print(f"{samplesize_confint_proportion(0.80, 0.03):.0f}")
    ```
    #code-file("output", ```text
    0.782 to 0.863
    683
    ```)
  ],
  [
    95% interval for an accuracy of *90%*:

    #data-table(
      ([Test size], [Interval]),
      (
        ([100], [82.6% to 94.5%]),
        ([1000], [88.0% to 91.7%]),
        ([5000], [89.1% to 90.8%]),
        ([10 000], [89.4% to 90.6%]),
      ),
    )
  ],
)

#tnote[In *statsmodels*, not scikit-learn (Colab has it). `alpha=0.10` for
90% confidence. Wilson is more accurate than the formula above with small
tests or accuracies near 100%.]

== One split can be lucky, or unlucky

#fig(image("/figures/out/eval_holdout_spread.svg", width: 56%),
  caption: [The same model on #ds[Overfit Gym], with 30 different random splits: one dot per split.])

- Depending on which members fall in the test partition, the same model
  gets anything between *76.3% and 82.9%*

#think[
  Why not repeat train/test many times and average?
  #pause
  The test partitions *overlap*: the same members are tested again and
  again, so the repetitions are not independent.
]

= Cross-validation
Every instance is tested exactly once.

== k-fold cross-validation

Split the data into $k$ parts (*folds*). Each fold is the test partition
once, and the model is trained with the others:

#v(0.3em)

#kfold(k: 5, scores: ([79.0%], [83.0%], [80.5%], [83.5%], [81.5%]))

#v(0.5em)

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  [
    - Estimate: the *average* of the $k$ results: *81.5%*
    - The spread ($plus.minus 1.6$ points) says how stable it is
  ],
  [
    - $k = 5$ or $k = 10$ are the usual values
    - Then, as before: discard the $k$ models and train the *final model*
      with all the data
  ],
)

== Cross-validation in scikit-learn

#grid(columns: (1.6fr, 1fr), gutter: 1em,
  ```python
  from sklearn.model_selection import KFold, cross_val_score
  ...
  knn = make_pipeline(StandardScaler(), KNeighborsClassifier(15))
  cv = KFold(n_splits=5, shuffle=True, random_state=42)
  scores = cross_val_score(knn, X, y, cv=cv)
  print(scores.round(3))
  print(f"{scores.mean():.3f} +/- {scores.std():.3f}")

  knn.fit(X, y)  # final model, with all the data
  ```,
  [
    #code-file("output", ```text
    [0.79  0.83  0.805 0.835 0.815]
    0.815 +/- 0.016
    ```)
    #v(0.5em)
    #small[With another `random_state` the folds change and so does the
    result: 80.8% to 81.4% with seeds 0 to 4. `RepeatedKFold` repeats the
    whole cross-validation with several seeds and averages.]
  ],
)

== Keep the proportions: stratification

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  [
    Share of cancellations in each test fold of #ds[Overfit Gym]:

    #data-table(
      ([], [Fold 1], [2], [3], [4], [5]),
      (
        ([`KFold`], [26%], [22%], [21.5%], [19%], [26%]),
        ([`StratifiedKFold`], [23%], [23%], [23%], [23%], [22.5%]),
      ),
    )
  ],
  [
    - *Stratified* partitions keep the class proportions of the whole
      dataset in every fold
    - Essential when one class is rare (a later topic, 05.3)
    - In `train_test_split`: `stratify=y`
  ],
)

#tnote[`cross_val_score(model, X, y, cv=5)` with a classifier already
stratifies, but does not shuffle. Passing `StratifiedKFold(5, shuffle=True,
random_state=42)` does both.]

== When the rows are not independent: groups

// One row of cells: each cell is a record, labelled with its group.
// test: indices of the records in the test partition.
#let records(labels, test) = grid(
  columns: labels.len(),
  column-gutter: 2pt,
  ..labels.enumerate().map(((i, l)) => {
    let t = i in test
    box(width: 100%, height: 1.2em, radius: 2pt,
      fill: if t { accent } else { uc3m-blue-tint },
      align(center + horizon, text(size: size.xs, weight: "bold",
        fill: if t { white } else { uc3m-blue }, l)))
  }),
)
#let members = ("A", "A", "A", "B", "B", "B", "C", "C", "C", "D", "D", "D")

If #ds[Overfit Gym] kept one row per member and *month*, each member (A to
D) has several rows. In orange, the test partition:

#grid(columns: (auto, 1fr), column-gutter: 1em, row-gutter: 0.3em, align: horizon,
  small[*KFold*, iteration 1], records(members, (1, 4, 7, 10)),
  small[iteration 2], records(members, (2, 5, 6, 11)),
  small[*GroupKFold*, iteration 1], records(members, (3, 4, 5)),
  small[iteration 2], records(members, (9, 10, 11)),
)

#v(0.4em)

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  [
    #small[*KFold*: every member is on both sides. The model has seen
    other months of the member it is tested on and *recognises* them: the
    estimate is too optimistic.]
  ],
  [
    #small[*GroupKFold*: all the months of a member go to the same side,
    so the model is tested on *members it has never seen*, as in real
    use.]
  ],
)

#tnote[`cv=GroupKFold(5), groups=member_id`. The same with the purchases
of one customer, or the visits of one patient.]

== When the rows are not independent: time

#let months = ("J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D")
// Train with the first `n` months, test with the next two; later months unused.
#let window(n) = grid(
  columns: 12,
  column-gutter: 2pt,
  ..months.enumerate().map(((i, m)) => {
    let (fill, ink, stroke) = if i < n { (uc3m-blue-tint, uc3m-blue, none) }
      else if i < n + 2 { (accent, white, none) }
      else { (none, ink-faint, (paint: rule, dash: "dashed")) }
    box(width: 100%, height: 1.2em, radius: 2pt, fill: fill, stroke: stroke,
      align(center + horizon, text(size: size.xs, weight: "bold", fill: ink, m)))
  }),
)

Monthly sign-ups at #ds[Overfit Gym], to predict the next months. Blue, training;
orange, test; dashed, not used yet:

#grid(columns: (auto, 1fr), column-gutter: 1em, row-gutter: 0.3em, align: horizon,
  small[Split 1], window(4),
  small[Split 2], window(6),
  small[Split 3], window(8),
  small[Split 4], window(10),
)

#v(0.4em)

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  [
    #small[Always *train with the past* and *test with what comes after*,
    as the model will be used: in June we predict July, not March.]
  ],
  [
    #small[Shuffling would train with December to predict November: the
    model would know the future (trends, the sales season) and the estimate
    would be too good.]
  ],
)

#tnote[In scikit-learn: `TimeSeriesSplit(n_splits=4, test_size=2)`. The
rows must be sorted by date, and are not shuffled.]

= Measuring classification
Is 81.5% good?

== Compare with a trivial model

#grid(columns: (1fr, 1fr, 1fr), gutter: 1em, align: center,
  big-number([77.1%], [always "stays" \ (trivial model)]),
  big-number([81.5%], [KNN, $k = 15$], color: accent),
  big-number([+4.4], [points: what KNN \ really adds]),
)

#v(0.6em)

- The *trivial model* (or *naive*, or *baseline*) ignores the attributes
  and always predicts the majority class
- A model is only useful if it does *better than the trivial one*
- With balanced classes, the reference is chance: 50% with two classes,
  $1 slash c$ with $c$ classes

== When accuracy fools you

#grid(columns: (1fr, 1fr), gutter: 1.4em, align: horizon,
  [
    A screening test: 990 healthy people and 10 ill.

    #think[What accuracy does a model get that says "healthy" to everybody?]
    #pause
    *99%*, and it does not find a single ill person.
  ],
  [
    With *imbalanced* classes, accuracy says little. Other measures:
    - The confusion matrix, and the share of each class found
    - Balanced accuracy, the area under the ROC curve, F1

    #small[All of them, in a later topic, 05.3 (imbalanced classes).]
  ],
)

== Trivial models in scikit-learn

#grid(columns: (1.6fr, 1fr), gutter: 1em,
  ```python
  from sklearn.dummy import DummyClassifier

  dummy = DummyClassifier(strategy="most_frequent")
  print(f"{cross_val_score(dummy, X, y, cv=cv).mean():.3f}")
  ```,
  code-file("output", ```text
  0.771
  ```),
)

#v(0.6em)

#table(
  columns: (auto, 1fr),
  stroke: (_, y) => (bottom: 0.5pt + rule),
  inset: (x: 0.6em, y: 0.4em),
  [`most_frequent`], [Always the majority class],
  [`stratified`], [At random, keeping the class proportions],
  [`uniform`], [At random, every class equally likely],
  [`constant`], [Always the class we give it],
)

= Measuring regression
How far off are the predictions?

== Errors in regression

For each instance, the *error* is how far the prediction is from the
actual value. Three ways to summarise them:

#grid(columns: (1.1fr, 1fr), gutter: 1.4em, align: horizon,
  [
    $ "MAE" = 1 / n sum_(i=1)^n abs(p_i - y_i) $
    $ "MSE" = 1 / n sum_(i=1)^n (p_i - y_i)^2 #h(2em) "RMSE" = sqrt("MSE") $
  ],
  notation(
    ($y_i$, [actual value of instance $i$ (the rent)]),
    ($p_i$, [the model's prediction for it]),
    ($n$, [number of instances evaluated]),
    ($abs(dot)$, [the difference without its sign]),
  ),
)

#v(0.3em)

#grid(columns: (1fr, 1fr, 1fr), gutter: 1em,
  small[*MAE*, mean absolute error: in *euros*, like the rent.],
  small[*MSE*, mean squared error: in *euros squared*. KNN in #ds[Gradient Falls]: about 61 000 €², a number nobody can picture.],
  small[*RMSE*, its square root: back in *euros*. KNN: 247 €, which can be
  compared with a rent or with the MAE.],
)

== MAE or RMSE?

Three flats, with errors of 100, 50 and 400 €:

#grid(columns: (1fr, 1fr), gutter: 1.4em, align: horizon,
  [
    - *MAE* = (100 + 50 + 400) / 3 = *183 €*
    - *RMSE* = $sqrt((100^2 + 50^2 + 400^2) slash 3)$ = *240 €*

    Squaring makes the large error weigh much more.
  ],
  [
    - *RMSE* if large errors are especially bad
    - *MAE* if every euro counts the same
    - *Median absolute error*: ignores the few huge errors
  ],
)

#v(0.4em)

#pitfall[Both are in the units of the target. In euros or in thousands of
euros the number changes, but the model is just as good. On its own, "MAE
157" says nothing: compare it.]

== #ds[Gradient Falls]: what the errors look like

#grid(columns: (1fr, 1.1fr), gutter: 1.2em, align: horizon,
  [
    KNN ($k = 5$, scaled) with cross-validation:
    - *MAE 157 €*, *RMSE 247 €*
    - The gap comes from a few flats with very large errors: the
      penthouses and refurbished flats, much more expensive than their
      neighbours
    - Half the flats are predicted within 108 € (median absolute error)
  ],
  fig(image("/figures/out/eval_pred_vs_actual.svg", width: 95%),
    caption: [Each flat predicted by a model that did not see it.]),
)

== Compare with a trivial model, again

#grid(columns: (1fr, 1fr), gutter: 1.6em,
  [
    The trivial model in regression predicts a *constant*, whatever the
    attributes:
    - The *mean* of the target: the constant with the smallest MSE
    - The *median*: the constant with the smallest MAE
  ],
  data-table(
    ([#ds[Gradient Falls]], [MAE], [RMSE]),
    (
      ([Always the mean (1149 €)], [403 €], [530 €]),
      ([KNN, $k = 5$], [*157 €*], [*247 €*]),
    ),
  ),
)

#v(0.4em)

#tnote[In scikit-learn: `DummyRegressor(strategy="mean")` or
`strategy="median"`.]

== R²: compared with the mean, in one number

$ R^2 = 1 - "MSE"_"model" / "MSE"_"mean" $

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  notation(
    ($"MSE"_"model"$, [mean squared error of our model]),
    ($"MSE"_"mean"$, [the same, for the trivial model that always predicts the mean]),
  ),
  [
    - *1*: perfect predictions
    - *0*: no better than the mean
    - *Negative*: worse than the mean. It happens
    - #ds[Gradient Falls], KNN: *$R^2 = 0.78$*
  ],
)

#tnote[It has no units, so it can be compared across problems. The name
"coefficient of determination" comes from linear regression.]

== Regression in scikit-learn

```python
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import KFold, cross_validate
...
metrics = ["neg_mean_absolute_error", "neg_root_mean_squared_error", "r2"]
for name, model in [
    ("mean ", DummyRegressor(strategy="mean")),
    ("KNN  ", make_pipeline(StandardScaler(), KNeighborsRegressor(5))),
]:
    r = cross_validate(model, X, y, cv=cv, scoring=metrics)
    ...
```

#code-file("output", ```text
mean  MAE 403 RMSE 530 R2 -0.01
KNN   MAE 157 RMSE 247 R2 0.78
```)

#tnote[scikit-learn always *maximises* scores, so errors come with a minus
sign: `neg_mean_absolute_error`. The trivial model gets $R^2$ slightly
below 0 because, in each fold, its mean comes from the training part.]

#focus-slide[
  Now we can measure any model. \
  #text(size: 0.7em)[Next: *decision trees* (topic 02.3), measured from the first minute]
]

== Summary

#takeaways(
  [Never evaluate with the training data. *Train/test* keeps a part apart; *cross-validation* tests every instance once and averages.],
  [Evaluating gives a *number*. The final model is always trained with *all* the data.],
  [A result only means something *compared with a trivial model*: majority class, or the mean (accuracy, MAE, RMSE, $R^2$).],
)

== References

#references(bibliography("/references/mlfbdm.bib", title: none, style: "ieee"))

#closing-slide(
  name: [Lisardo Prieto González],
  email: "lpgonzal@inf.uc3m.es",
  photo: "/assets/people/lpgonzal.jpg",
)[Machine Learning for Business Decision Making]
