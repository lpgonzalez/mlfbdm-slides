// SPDX-FileCopyrightText: 2026 Lisardo Prieto González
// SPDX-FileCopyrightText: Ricardo Aler Mur (original course slides this work derives from)
// SPDX-License-Identifier: CC-BY-NC-SA-4.0
//
// 04.3 Boosting. Rebuilt from the 2025 slides "Advanced models: Boosting",
// with the course datasets. Every number comes from running the code shown.

#import "/template/theme/uc3m-slides.typ": *
#import "/decks/course.typ": course-roadmap, cover-author, cover-institution

#show: uc3m-theme.with(
  short-title: [Boosting],
  keywords: ("ensembles", "boosting", "AdaBoost", "weak learners", "decision stumps", "gradient boosting", "learning rate", "XGBoost", "LightGBM"),
  config-info(
    title: [Boosting],
    subtitle: [Each model fixes the mistakes of the previous ones],
    author: cover-author,
    institution: cover-institution,
  ),
)

// Boxes of the diagrams below.
#let step(body, fill: uc3m-blue-tint, ink: uc3m-blue) = block(fill: fill, radius: 4pt,
  inset: (x: 0.6em, y: 0.45em), text(size: size.sm, weight: "semibold", fill: ink, body))
#let think-step = step.with(fill: sem.think.tint, ink: sem.think.main)
#let out-step = step.with(fill: accent, ink: white)

#title-slide()

== Where we are

#course-roadmap(3)

= The idea
Weak models, one after another.

== Boosting

#align(center, diagram(
  spacing: (1.1em, 0.9em),
  edge-stroke: 1pt + uc3m-blue-mid,
  node((0, 0), step[Data], name: <d>),
  node((1, 0), think-step[Model 1], name: <m1>),
  node((2, 0), step[Reweight \ its mistakes], name: <e1>),
  node((3, 0), think-step[Model 2], name: <m2>),
  node((4, 0), step[Reweight \ its mistakes], name: <e2>),
  node((5, 0), think-step[Model 3], name: <m3>),
  node((3, 1), out-step[Weighted vote], name: <v>),
  edge(<d>, <m1>, "-|>"), edge(<m1>, <e1>, "-|>"), edge(<e1>, <m2>, "-|>"),
  edge(<m2>, <e2>, "-|>"), edge(<e2>, <m3>, "-|>"),
  edge(<m1>, <v>, "-|>"), edge(<m2>, <v>, "-|>"), edge(<m3>, <v>, "-|>"),
))

- Models are trained *in sequence*: each one concentrates on what the
  previous ones got *wrong*
- The base models are *weak learners*: only a little better than chance.
  Typical: *stumps*, trees with a single question (depth 1)
- Bagging (topic 04.2) averages strong, unstable models to reduce *variance*;
  boosting adds weak, simple models to reduce *bias*

= AdaBoost
Adaptive boosting.

== Weights on the instances

Each training instance $i$ gets a *weight* $w_i$; at the start, all equal
($1/N$). Each round, the instances the last model got wrong *weigh more*.

#grid(columns: (1fr, 1fr), gutter: 1.4em, align: horizon,
  data-table(
    ([Weight], [Outlook], [Humidity], [Play]),
    (
      ([2.0], [sunny], [85], [no]),
      ([1.5], [sunny], [90], [no]),
      ([1.0], [sunny], [95], [no]),
      ([1.0], [sunny], [70], [yes]),
      ([0.5], [sunny], [70], [yes]),
    ),
  ),
  [
    How does a tree use weights? It *adds weights* instead of counting
    instances:

    - Counting: 3 "no", 2 "yes"
    - Weighing: $2 + 1.5 + 1 = 4.5$ "no", $1 + 0.5 = 1.5$ "yes"

    #small[In scikit-learn, `fit(X, y, sample_weight=w)`. Models that cannot
    use weights get a resample instead, where heavy instances are drawn
    more often.]
  ],
)

== The AdaBoost algorithm

#grid(columns: (1.2fr, 1fr), gutter: 1.4em, align: horizon,
  code-file("idea", ```text
  every weight = 1/N
  for t = 1, 2, ..., T:
      train a stump h_t with the weights
      e_t = total weight of its mistakes
      alpha_t = 1/2 ln((1 - e_t) / e_t)
      wrong ones: w = w * exp(+alpha_t)
      right ones: w = w * exp(-alpha_t)
      divide by the sum: weights add to 1
  predict: sign(sum of alpha_t * h_t(x))
  ```),
  notation(
    ($h_t(bold(x))$, [prediction of model $t$: $+1$ or $-1$]),
    ($epsilon_t$, [*epsilon*: weighted error of model $t$, the `e_t` of the code]),
    ($alpha_t$, [*alpha*: the *say* of model $t$ in the final vote]),
    ($w_i$, [weight of instance $i$]),
    ($T$, [number of models]),
    ($ln$, [natural logarithm (base $e$); $exp$ is its inverse, $e^x$]),
  ),
)

#small[The algorithm of Freund and Schapire @freund1997decision, for two
classes. After each update, the instances the model got wrong hold
*half* of the total weight.]

== The say of each model

#grid(columns: (1fr, 1fr), gutter: 1.6em, align: horizon,
  fig(image("/figures/out/boost_alpha.svg", width: 100%),
    caption: [$alpha_t = 1/2 ln((1 - epsilon_t) / epsilon_t)$]),
  [
    - A model with *few mistakes* ($epsilon$ near 0) gets a *large say*
    - A model no better than a *coin toss* ($epsilon = 0.5$) gets *none*:
      $alpha = 0$
    - Worse than a coin would get a negative say: AdaBoost stops before
    - The same $alpha$ also decides how much the weights change
  ],
)

== AdaBoost by hand

#grid(columns: (1.5fr, 1fr), gutter: 1.2em, align: horizon,
  fig(image("/figures/out/boost_ada_rounds.svg", width: 100%),
    caption: [Ten made-up points; size: weight; circled: mistakes; dashed: the stump; background: the class it predicts.]),
  [
    - No single threshold separates "orange, blue, orange"
    - Round 1 misses the three on the right; they *grow*, and round 2
      gets them right
    - *Vote*: on each point, the sum of $alpha_t h_t$ (orange $+1$, blue
      $-1$). Its sign is right for all ten
  ],
)

== AdaBoost on #ds[Overfit Gym]

#grid(columns: (1.15fr, 1fr), gutter: 1.4em, align: horizon,
  fig(image("/figures/out/boost_ada_curve.svg", width: 100%),
    caption: [AdaBoost with stumps, 70% to train, 30% to test.]),
  [
    - One stump: 79.9% (5-fold CV). 50 stumps: *82.7%*
    - Training keeps rising; test peaks near 60 stumps, then *falls*
    - Noisy instances never get fixed: their weights grow and the last
      models chase the noise
  ],
)

#pitfall[Unlike a forest, *more models can overfit*: tune `n_estimators`.]

= Gradient boosting
Fitting what is still wrong.

== Fitting the residuals

For regression, the most used form: each new tree predicts the *residuals*,
what the model so far still gets wrong @friedman2001greedy.

#grid(columns: (1.3fr, 1fr), gutter: 1.4em, align: horizon,
  data-table(
    ([Flat], [Rent], [$F_0$], [Residual], [Tree 1], [$F_1$]),
    (
      ([40 m²], [600], [1150], [$-550$], [$-450$], [1105]),
      ([55 m²], [800], [1150], [$-350$], [$-450$], [1105]),
      ([90 m²], [1400], [1150], [$+250$], [$+450$], [1195]),
      ([120 m²], [1800], [1150], [$+650$], [$+450$], [1195]),
    ),
  ),
  [
    1. Start with the *mean*: $F_0 = 1150$ €
    2. Residuals: $y - F_0$
    3. A small tree learns them: size $<= 70$: $-450$, else $+450$
    4. Add a *fraction* of it: $F_1 = F_0 + 0.1 dot "tree"_1$
    5. Repeat with the new residuals
  ],
)

#small[Four made-up flats. The fraction, 0.1, is the *learning rate*. Each
step moves only a little in the right direction.]

== Step by step

#fig(image("/figures/out/boost_gb_steps.svg", width: 86%),
  caption: [Made-up data. Gradient boosting with depth-2 trees and learning rate 0.1.])

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  [- Each tree adds a small correction where the residuals are largest:
    the curve *bends towards the data* little by little],
  [- After 100 trees it follows single points: overfitting. "Gradient":
    the residual is the direction in which the error falls fastest],
)


== Learning rate and number of trees

#grid(columns: (1.15fr, 1fr), gutter: 1.4em, align: horizon,
  fig(image("/figures/out/boost_lr.svg", width: 100%),
    caption: [Depth-3 trees, 70% to train, 30% to test.]),
  [
    - *1*: each tree corrects all it can. Best at 7 trees (134 €), then
      overfits
    - *0.1*: best at 76 trees, *103 €*
    - *0.01*: slower but steadier: 105 € at 727 trees
    - Small learning rate: *more trees*, less overfitting. Tune both
      together
  ],
)

#tnote[*Early stopping*: set aside part of the training data and stop when
its error stops improving (`n_iter_no_change` in scikit-learn).]

= XGBoost, LightGBM, CatBoost
The libraries that win competitions.

== Implementations

#data-table(prose: true,
  ([Library], [Model], [Notes]),
  (
    ([scikit-learn], [`AdaBoostClassifier`, `GradientBoostingClassifier`], [the classic algorithms; fine for small data]),
    ([scikit-learn], [`HistGradientBoostingClassifier`], [much faster on large data; accepts missing values and categories]),
    ([XGBoost], [`XGBClassifier`], [the one that won Kaggle for years]),
    ([LightGBM], [`LGBMClassifier`], [very fast; same idea as the histogram version]),
    ([CatBoost], [`CatBoostClassifier`], [handles categorical attributes very well]),
  ),
)

#v(0.4em)

#small[All of them have regressor versions and follow the scikit-learn
interface: they fit in a pipeline and in `GridSearchCV`.]

== XGBoost: what it adds

*Extreme gradient boosting* @chen2016xgboost: the same idea, with a
*penalty* for complex trees and many engineering tricks.

$ "Objective" = sum_i "loss"(y_i, hat(y)_i) + sum_k (gamma T_k + 1/2 lambda norm(bold(w)_k)^2) $

#grid(columns: (1fr, 1fr), gutter: 1.4em, align: horizon,
  [
    #small[Error on the data, *plus* a price for each tree: for its number
    of leaves and for large leaf values. A split is only made if it lowers
    the error by more than $gamma$.]

    #small[Also: missing values handled inside (each split learns where to
    send them), random columns per tree (`colsample_bytree`), parallel and
    fast.]
  ],
  notation(
    ($"loss"(y_i, hat(y)_i)$, [error on instance $i$]),
    ($T_k$, [number of leaves of tree $k$]),
    ($bold(w)_k$, [the values in the leaves of tree $k$]),
    ($gamma$, [*gamma*: price per leaf (`gamma`)]),
    ($lambda$, [*lambda*: price for large leaf values (`reg_lambda`)]),
  ),
)


== XGBoost in code: early stopping

#{
set text(size: 0.86em)
```python
from xgboost import XGBRegressor
model = XGBRegressor(n_estimators=3000, learning_rate=0.02, max_depth=3,
                     subsample=0.8, colsample_bytree=0.8,
                     early_stopping_rounds=100, eval_metric="mae")
model.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
print(model.best_iteration, mean_absolute_error(y_test, model.predict(X_test)))
```
}

#grid(columns: (1fr, 1.6fr), gutter: 1.2em,
  code-file("output", ```text
  426 99.0
  ```),
  small[#ds[Gradient Falls]: 60% to fit, 20% to watch (validation), 20% to
  test. Up to 3000 trees, but it *stops* when the validation error has not
  improved for 100: the best was tree 426. Test MAE: *99 €*.],
)

#small[`pip install xgboost`. The attributes go through the same `prep`
first (fitted on `X_fit` only).]

== LightGBM: faster

@ke2017lightgbm, by Microsoft. Same results, much less time on large data:

#grid(columns: (1fr, 1fr), gutter: 1.4em, align: horizon,
  [
    #align(center, diagram(
      spacing: (0.8em, 1.0em),
      edge-stroke: 1pt + uc3m-blue-mid,
      node((1, 0), step[root], name: <r>),
      node((0, 1), step[A], name: <a>),
      node((2, 1), think-step[B: largest error], name: <b>),
      node((1.5, 2), think-step[B1: largest], name: <b1>),
      node((2.5, 2), step[B2], name: <b2>),
      node((1, 3), step[...], name: <c>),
      edge(<r>, <a>, "-|>"), edge(<r>, <b>, "-|>"),
      edge(<b>, <b1>, "-|>"), edge(<b>, <b2>, "-|>"), edge(<b1>, <c>, "-|>"),
    ))
    #small[*Leaf-wise* growth: split the leaf that lowers the error most,
    wherever it is (others grow level by level).]
  ],
  [
    - *Histograms*: each attribute grouped into 255 bins, so only 255
      thresholds to try
    - *Leaf-wise* trees, limited by `num_leaves`
    - *GOSS* (gradient-based one-side sampling): keep the instances with
      large errors, sample the rest
    - *EFB* (exclusive feature bundling): join columns that are never
      non-zero together (one-hot
      groups) into one
  ],
)

== CatBoost: categories made easy

@prokhorenkova2018catboost, by Yandex ("categorical boosting"):

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  [
    - *Categories as they are*: give it the column names, no one-hot
    - Inside, *target encoding* (topic 03.2) done *in order*: each instance is
      encoded only with the instances *before* it, so its own target never
      leaks
    - *Symmetric trees*: the same question across a whole level. Simple,
      fast to predict, hard to overfit
  ],
  [
    #code-file("python", ```python
    from catboost import CatBoostClassifier
    model = CatBoostClassifier(
        cat_features=["contract", "payment",
                      "signup_weekday"],
        verbose=0)
    model.fit(X_train, y_train)
    ```)
    #small[No `prep`: missing ages and words are handled inside.]
  ],
)

== The three on our data

#grid(columns: (1fr, 1fr), gutter: 1.6em,
  data-table(
    ([#ds[Overfit Gym]], [Defaults], [Rate 0.05]),
    (
      ([XGBoost], [80.3%], [81.8%]),
      ([LightGBM], [79.8%], [80.2%]),
      ([CatBoost], [*82.9%*], []),
    ),
  ),
  data-table(
    ([#ds[Gradient Falls]], [Defaults], [Rate 0.02]),
    (
      ([XGBoost], [132 €], [115 €]),
      ([LightGBM], [125 €], [118 €]),
      ([CatBoost], [*113 €*], [])
    ),
  ),
)

#v(0.4em)

- 5-fold CV. Slower rate: more, smaller trees (300 on the gym, 1000 on
  the rents). *CatBoost* is the best *without tuning*; the others need it
- None beats the tuned SVM (84.6%, 95 €) here: on small, smooth data,
  their advantage does not show. On large, messy tables, they shine

= In practice
Choosing and comparing.

== Hyper-parameters

#data-table(prose: true,
  ([Hyper-parameter], [In scikit-learn], [Advice]),
  (
    ([Number of models], [`n_estimators=100`], [too many overfits: tune it, or use early stopping]),
    ([Learning rate], [`learning_rate=0.1`], [smaller is safer but needs more trees]),
    ([Tree depth], [`max_depth=3`], [shallow: 1 to 5. Boosting wants weak models]),
    ([Row sampling], [`subsample=1.0`], [below 1, each tree sees a random part: less overfitting]),
  ),
)

#v(0.6em)

#small[Tuned with nested cross-validation (random search, 20
combinations): #ds[Gradient Falls] 113 €, with 1284 trees of depth 2 and
learning rate 0.011.]

== Block 4, side by side

#grid(columns: (1fr, 1fr), gutter: 1.6em,
  data-table(
    ([#ds[Overfit Gym]], [Accuracy]),
    (
      ([KNN (topic 03.2)], [82.1%]),
      ([Linear SVM (topic 04.1)], [*84.6%*]),
      ([Random forest (topic 04.2)], [81.9%]),
      ([AdaBoost, 50 stumps], [82.7%]),
      ([Gradient boosting, tuned], [82.4%]),
    ),
  ),
  data-table(
    ([#ds[Gradient Falls]], [MAE]),
    (
      ([KNN (topic 03.2)], [161 €]),
      ([RBF SVR (topic 04.1)], [*95 €*]),
      ([Random forest (topic 04.2)], [119 €]),
      ([Gradient boosting, tuned], [113 €]),
    ),
  ),
)

#v(0.4em)

- Boosting is often the best model on *tables of data*, and the first
  thing to try in competitions. Here it beats the forest, but not the SVM
- Each dataset has its own best model: *compare*, always with the same
  validation

== Bagging or boosting?

#data-table(prose: true,
  ([], [Bagging, random forests], [Boosting]),
  (
    ([Models], [trained *in parallel*, independent], [trained *in sequence*, each fixing the last]),
    ([Base model], [deep, unstable trees], [shallow, weak trees]),
    ([Reduces], [variance], [bias (and variance)]),
    ([More models], [never hurt], [can *overfit*]),
    ([Noise], [robust], [sensitive: chases noisy instances]),
    ([Tuning], [little needed], [needs care: rate, trees, depth]),
  ),
)

#focus-slide[
  Better models, done. \
  What about better *data*? \
  #text(size: 0.7em)[Next: *selecting attributes* (topic 05.1)]
]

== Summary

#takeaways(
  [*Boosting* trains weak models in sequence; each one concentrates on what the previous ones got wrong, and they vote weighted by their *say* $alpha$.],
  [*AdaBoost* reweights the instances; *gradient boosting* fits the residuals, a fraction (the learning rate) at a time.],
  [More models can *overfit*: tune the number of trees with the learning rate, or stop early. Often the best on tables, but compare.],
)

== References

#references(bibliography("/references/mlfbdm.bib", title: none, style: "ieee"))

#closing-slide(
  name: [Lisardo Prieto González],
  email: "lpgonzal@inf.uc3m.es",
  photo: "/assets/people/lpgonzal.jpg",
)[Machine Learning for Business Decision Making]
