// SPDX-FileCopyrightText: 2026 Lisardo Prieto González
// SPDX-License-Identifier: CC-BY-NC-SA-4.0
//
// 05.3 Imbalanced learning: evaluation and training.
// Rebuilt from the 2025 slides of the course and Ricardo Aler's short 2023
// version, with the new template.

#import "/template/theme/uc3m-slides.typ": *

#show: uc3m-theme.with(
  short-title: [Imbalanced learning],
  keywords: ("imbalanced learning", "confusion matrix", "balanced accuracy", "SMOTE", "class weights"),
  config-info(
    title: [Imbalanced learning],
    subtitle: [Evaluating and training models when one class is rare],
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
    [Preprocessing: feature selection and PCA],
    ([Imbalanced learning], ([Evaluation], [Training])),
  ),
  current: 5,
)

= The problem
When the interesting class is the rare one.

== What is an imbalanced dataset?

#definition(title: [Imbalanced dataset])[
  One class (the *minority* or *positive* class) has far fewer instances than
  the other (the *majority* or *negative* class). The rare class is usually
  the one that matters most to the business.
]

#grid(columns: (1fr, 1fr, 1fr), gutter: 1em,
  example(title: [Oil spills])[Only 41 of 937 satellite radar images contained a spill (about 4%).],
  example(title: [Fraud])[Fraudulent card payments are a tiny fraction of all payments.],
  example(title: [Churn])[In a given period, usually only a minority of customers cancel.],
)

#tnote[Oil spill data: M. Kubat, R. C. Holte and S. Matwin, "Machine learning for
the detection of oil spills in satellite radar images", _Machine Learning_,
vol. 30, pp. 195-215, 1998.]

== Accuracy can fool you

#grid(columns: (1fr, 1.2fr), gutter: 1.4em,
  big-number([95%], [accuracy of a model that *always* says "no spill"], color: accent),
  [
    - With 5% positives, the *dummy* model that always predicts the majority
      class is right 95% of the time
    - It never detects a single spill
    - Accuracy mixes both classes into one number, and the majority class wins
  ],
)

#v(0.6em)

#think[A fire alarm that never rings is right almost every day of the year.
Would you install it?]

= Evaluating models
Look at each class separately.

== Before anything: stratified partitions

- A random split may leave very few positives in the test set
- *Stratified* partitions keep the same class proportions in train and test
  (and in every cross-validation fold)

```python
from sklearn.model_selection import StratifiedKFold, train_test_split
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=1)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=1)
```

#pitfall[Always compare with the dummy model. In the oil spill example, some
"real" models were *worse* than predicting "no" every time.]

== The confusion matrix

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  data-table(
    ([], [Predicted +], [Predicted -]),
    (
      ([*Actual +*], [TP (true positive)], [FN (false negative)]),
      ([*Actual -*], [FP (false positive)], [TN (true negative)]),
    ),
  ),
  [
    - *TPR* = TP / (TP + FN): accuracy on the positive class (*recall*)
    - *TNR* = TN / (TN + FP): accuracy on the negative class (*specificity*)
    - Normalising by rows turns counts into these rates
  ],
)

#v(0.6em)

#keyidea[TPR or TNR below 0.5 means that class is predicted worse than by
flipping a coin.]

== One number that is fair to both classes

#definition(title: [Balanced accuracy])[
  $ "BAC" = ("TPR" + "TNR") / 2 $
]

- The dummy model gets $(0 + 1) / 2 = 0.5$, no matter how imbalanced the data are
- To score high, a model must do well on *both* classes
- If one class matters more, weight it: for instance $0.8 dot "TPR" + 0.2 dot "TNR"$

== Recall and precision

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  definition(title: [Recall (= TPR)])[
    Of all the real positives, how many did the model *detect*?
    $ "TP" / ("TP" + "FN") $
  ],
  definition(title: [Precision])[
    Of all the positives the model predicted, how many were *real*?
    $ "TP" / ("TP" + "FP") $
  ],
)

#v(0.5em)

#example(title: [100 real positives])[
  The model flags 130 instances and 90 are real: recall = 90/100 = *0.90*,
  precision = 90/130 = *0.69*. The F1 score combines both:
  $F_1 = 2 dot "precision" dot "recall" / ("precision" + "recall")$.
]

== The threshold decides the trade-off

#grid(columns: (1.3fr, 1fr), gutter: 1.2em,
  fig(image("/figures/out/imb_threshold.svg", width: 100%)),
  [
    - "+" if the probability is *above the threshold*
    - Rare positives get low probabilities: most fall *left* of 0.5 and are
      missed
    - Moving the line left catches more, with some false alarms
    #v(0.3em)
    #data-table(
      ([Threshold], [TPR], [TNR], [BAC]),
      (
        ([0.5], [0.05], [0.99], [0.52]),
        ([0.12], [0.54], [0.92], [*0.73*]),
      ),
    )
  ],
)

== What the threshold is for, and how to choose it

- *What for*: it turns the model's probability into a *decision*, for
  instance which customers get a retention call. `predict()` always uses
  0.5; to use another value, compare `predict_proba()` with your threshold
- *How to choose it*: as one more *hyper-parameter*. Try several values on
  validation data (never on test) and keep the one that maximises your
  metric: balanced accuracy, F1, or the real cost of each kind of error

```python
from sklearn.model_selection import TunedThresholdClassifierCV
model = TunedThresholdClassifierCV(base_model, scoring="balanced_accuracy", cv=5)
model.fit(X_tr, y_tr)        # model.best_threshold_ holds the chosen value
```

#example(title: [Churn])[
  An unnecessary call costs little; a lost customer costs a lot. A low
  threshold pays off.
]

= Training models
Help the model pay attention to the rare class.

== Why standard training struggles

- Most algorithms minimise the *overall* error, so the majority class dominates
- Typical result: high TNR, low TPR (recall)

#v(0.4em)

#data-table(
  ([Strategy], [Idea], [Watch out for]),
  (
    ([Class weights], [Errors on the minority class cost more], [Not every model supports it]),
    ([Undersampling], [Remove majority instances], [Information is lost]),
    ([Oversampling], [Replicate minority instances], [Overfitting to the copies]),
    ([SMOTE], [Create synthetic minority instances], [Needs distances: scale first]),
    ([Tune for a balanced metric], [Optimise BAC or F1 in the search], [Choose the metric up front]),
  ),
)

== Class weights: the simplest option

```python
from sklearn.linear_model import LogisticRegression
model = LogisticRegression(class_weight="balanced")
```

- `"balanced"` gives each class a weight inversely proportional to its size,
  so both classes count the same in training
- Available in many scikit-learn models: logistic regression, SVMs, trees,
  random forests, `HistGradientBoostingClassifier`

#pitfall[KNN and `GradientBoostingClassifier` do not have `class_weight`.
Use resampling with them.]

== SMOTE: synthetic minority instances

#fig(image("/figures/out/imb_smote.svg", width: 92%))

- Repeat with other instances until the classes are as balanced as wanted
- It is based on distances: *scale* the features first

== SMOTE and categorical attributes

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  pitfall(title: [Values that cannot exist])[
    After one-hot encoding, a customer from Spain is `Spain = 1, France = 0`
    and one from France is `Spain = 0, France = 1`. A synthetic point
    halfway between them gets `Spain = 0.5, France = 0.5`: a customer who is
    half Spanish, half French.
  ],
  keyidea(title: [Use the right variant])[
    - `SMOTENC`: numeric *and* categorical attributes. It interpolates the
      numeric ones and copies the most frequent category among the
      neighbours
    - `SMOTEN`: only categorical attributes
    - Or use random oversampling, which only copies real instances
  ],
)

== Resampling only touches the training data

```python
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline   # not the scikit-learn one

pipe = Pipeline([
    ("prep", preprocessor),
    ("smote", SMOTE(random_state=1)),
    ("model", model),
])
pipe.fit(X_tr, y_tr)              # SMOTE is applied here, on training data
pipe.predict(X_te)                # the test data are left untouched
```

#pitfall[Resampling *before* splitting, or outside the pipeline in
cross-validation, puts synthetic copies of test instances into training. The
evaluation must always use the original, imbalanced test data.]

== No silver bullet

- SMOTE is popular, but it is not always the best option: in some problems a
  simple random undersampler works better (for trees, for instance)
- Treat the strategy as one more *hyper-parameter*: compare a few with
  cross-validation, using a balanced metric

#keyidea[Evaluate with a metric that is fair to both classes first; only then
choose how to train.]

== Summary

#takeaways(
  [With imbalanced data, accuracy is misleading: always compare with the dummy model.],
  [Use stratified partitions and per-class metrics: TPR, TNR, balanced accuracy, precision, F1.],
  [Class weights and resampling (undersampling, oversampling, SMOTE) help the model learn the rare class.],
  [Resample inside an imblearn pipeline, on training data only.],
)

#closing-slide(
  name: [Lisardo Prieto González],
  email: "lpgonzal@inf.uc3m.es",
  photo: "/assets/people/lpgonzal.jpg",
)[Machine Learning for Business Decision Making]
