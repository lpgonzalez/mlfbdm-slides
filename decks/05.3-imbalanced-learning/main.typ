// SPDX-FileCopyrightText: 2026 Lisardo Prieto González
// SPDX-FileCopyrightText: Ricardo Aler Mur (original course slides this work derives from)
// SPDX-License-Identifier: CC-BY-NC-SA-4.0
//
// 05.3 Imbalanced learning: evaluation and training.
// Rebuilt from the 2025 slides of the course with the new template. The
// examples use the course datasets; every number comes from running the code
// shown.

#import "/template/theme/uc3m-slides.typ": *
#import "/decks/course.typ": course-roadmap, cover-author, cover-institution

#show: uc3m-theme.with(
  short-title: [Imbalanced learning],
  keywords: ("imbalanced learning", "confusion matrix", "balanced accuracy", "ROC curve", "AUC", "threshold", "SMOTE", "class weights"),
  config-info(
    title: [Imbalanced learning],
    subtitle: [Evaluating and training models when one class is rare],
    author: cover-author,
    institution: cover-institution,
  ),
)

#title-slide()

== Where we are

#course-roadmap(4)

= The problem
When the interesting class is the rare one.

== What is an imbalanced dataset?

#definition(title: [Imbalanced dataset])[
  One class (the *minority* or *positive* class) has far fewer instances than
  the other (the *majority* or *negative* class). The rare class is usually
  the one that matters most to the business.
]

#grid(columns: (1fr, 1fr, 1fr), gutter: 1em,
  example(title: [Oil spills])[41 of 937 satellite radar images showed a
    spill: 4% @kubat1998machine.],
  example(title: [Fraud, failures])[A fraudulent payment, a broken machine:
    often well below 1%.],
  example(title: [#ds[Overfit Gym]])[229 of 1000 cancel: 23%. Its *rare
    version*: all 771 who stay, only 40 who cancel (4.9%).],
)

== Accuracy can fool you

#grid(columns: (1fr, 1fr, 1fr), gutter: 1em, align: center,
  big-number([95.1%], [always "stays" \ (trivial model)]),
  big-number([95.1%], [KNN, $k = 15$], color: accent),
  big-number([0 of 12], [cancellations in the \ test that KNN finds]),
)

#v(0.6em)

- Rare version of #ds[Overfit Gym], 30% test (topic 02.2): with 1 cancellation in 20,
  KNN learns that "stays" is almost always right, and says it to everybody
- Accuracy mixes both classes into one number, and the majority wins

#think[A fire alarm that never rings is right almost every day of the year.
Would you install it?]

= Evaluating models
Look at each class separately.

== Stratify, and repeat

#grid(columns: (1fr, 1fr), gutter: 1.4em, align: horizon,
  [
    Cancellations in each test fold of the rare version (40 in total):

    #data-table(
      ([], [Fold 1], [2], [3], [4], [5]),
      (
        ([`KFold`], [5], [9], [10], [6], [10]),
        ([`StratifiedKFold`], [8], [8], [8], [8], [8]),
      ),
    )
  ],
  [
    - *Stratify* (topic 02.2): same share of each class in every partition
    - With 8 or 12 positives in a test, *one* more found moves the recall
      by 8 to 12 points: the estimates are very noisy
    - *Repeat* the cross-validation with several seeds and average:
      `RepeatedStratifiedKFold`
  ],
)

== The confusion matrix

#grid(columns: (1fr, 1fr), gutter: 1.4em, align: horizon,
  [
    #data-table(
      ([], [Predicted "cancels"], [Predicted "stays"]),
      (
        ([*Cancels*], [*21* TP], [*48* FN]),
        ([*Stays*], [*9* FP], [*222* TN]),
      ),
    )
    #v(0.3em)
    #small[KNN ($k = 15$) on 300 test members of #ds[Overfit Gym] (the
    real one, 23% cancel). Accuracy: 81%.]
  ],
  [
    - *TP*, true positives: cancellations detected
    - *FN*, false negatives: cancellations *missed*
    - *FP*, false positives: false alarms
    - *TN*, true negatives: stayers left alone
    - "Positive" is just the class we look for, not something good
  ],
)

```python
confusion_matrix(y_te, pred, labels=["yes", "no"])   # positive class first
```

== One rate per class

#grid(columns: (1.3fr, 1fr), gutter: 1.4em, align: horizon,
  [
    #data-table(
      ([Measure], [Share of...], [KNN]),
      (
        ([TPR, *recall*], [cancellations we *found*], [21/69 = *0.30*]),
        ([TNR, specificity], [stayers left alone], [222/231 = *0.96*]),
        ([*Precision*], [flagged who really *cancel*], [21/30 = *0.70*]),
      ),
      prose: true,
    )
  ],
  notation(
    ($"TPR" = "TP" / ("TP" + "FN")$, [true positive rate (recall, sensitivity)]),
    ($"TNR" = "TN" / ("TN" + "FP")$, [true negative rate (specificity)]),
    ($"Prec" = "TP" / ("TP" + "FP")$, [precision]),
  ),
)

#keyidea[81% accuracy, but the model finds fewer than *one in three*
cancellations.]

== One number that is fair to both classes

#grid(columns: (1fr, 1fr), gutter: 1.4em, align: horizon,
  [
    #notation(
      ($"BAC" = ("TPR" + "TNR") / 2$, [balanced accuracy: the mean of the two rates]),
      ($F_1 = 2 dot ("Prec" dot "TPR") / ("Prec" + "TPR")$, [F1: combines precision and recall of the positive class]),
    )
    #v(0.3em)
    - KNN: BAC *0.633*, $F_1$ *0.42*
    - Trivial model: BAC *0.5* always, $F_1$ 0
  ],
  [
    #text(size: 0.72em, code-file("classification_report", ```text
              precision    recall  f1-score   support

          no       0.82      0.96      0.89       231
         yes       0.70      0.30      0.42        69

    accuracy                           0.81       300
   macro avg       0.76      0.63      0.66       300
```))
    #small[The `recall` column holds TNR (row `no`) and TPR (row `yes`);
    their mean is the balanced accuracy.]
  ],
)

== Which measure for which question

#data-table(
  ([Measure], [Use it when], [Example]),
  (
    ([Recall (TPR)], [Missing a positive is expensive], [Fraud, a disease, a machine about to fail]),
    ([Precision], [Acting on each positive is expensive], [Each retention call costs an agent's time]),
    ([Balanced accuracy], [Both classes matter: a sensible default], [Comparing models on the gym]),
    ([F1], [Only the positive class matters, and negatives are many], [Searching documents, detecting spam]),
    ([AUC (next slides)], [Ranking matters, before choosing a threshold], [Who do we call first?]),
  ),
  prose: true,
)

#v(0.4em)

- In scikit-learn, as `scoring=` in `cross_val_score` or `GridSearchCV`:
  `"recall"`, `"precision"`, `"balanced_accuracy"`, `"f1"`, `"roc_auc"`

#tnote[With text labels, `"recall"`, `"precision"` and `"f1"` need to know
which one is positive: `make_scorer(recall_score, pos_label="yes")`, or
turn the target into 0 and 1.]

== Where the threshold comes from

#grid(columns: (1fr, 1fr), gutter: 1.4em, align: horizon,
  [
    + The model gives a *probability* of cancelling. KNN: the share of the 15
      neighbours who cancelled
    + `predict()` says "cancels" if it is *0.5 or more*: the *threshold*
    + A *decision rule* applied after the model: we can choose another
  ],
  [
    #data-table(
      ([Member], [Cancelled, of 15], [Prob.], [At 0.5], [Really]),
      (
        ([#ds[C0176]], [11 of 15], [0.73], ["cancels"], [cancelled]),
        ([#ds[C0419]], [6 of 15], [0.40], ["stays"], [*cancelled*]),
        ([#ds[C0607]], [1 of 15], [0.07], ["stays"], [stayed]),
      ),
    )
    #v(0.4em)
    #keyidea[Same KNN, threshold 0.3: it finds *70%* of the cancellations, not 30%.]
  ],
)

```python
proba = knn.predict_proba(X_te)[:, 1]        # column 1: probability of "yes"
pred = np.where(proba >= 0.3, "yes", "no")   # our own threshold, 0.3
```

== The threshold decides the trade-off

#grid(columns: (1.35fr, 1fr), gutter: 1.2em, align: horizon,
  fig(image("/figures/out/imb_threshold.svg", width: 100%)),
  [
    - Now *logistic regression* (a linear model that gives probabilities),
      all 1000 members
    - Many who cancel get low probabilities: 0.5 misses half
    - Moving the line left finds more, with more false alarms
    #v(0.3em)
    #data-table(
      ([Threshold], [TPR], [TNR], [BAC]),
      (
        ([0.5], [0.47], [0.93], [0.700]),
        ([0.2], [0.82], [0.75], [*0.784*]),
      ),
    )
  ],
)

== The ROC curve: every threshold at once

#grid(columns: (1fr, 1.15fr), gutter: 1.2em, align: horizon,
  fig(image("/figures/out/imb_roc.svg", width: 92%)),
  [
    - Each threshold is one point: false alarms (1 - TNR) against cancellations
      found (TPR). All of them: the *ROC curve* @fawcett2006introduction
    - Trivial model: the diagonal. Perfect: the top left corner
    - *AUC*, the area under the curve: 0.5 (chance) to 1 (perfect)
    - Meaning: the probability that a random member who cancels gets a *higher score*
      than a random stayer. Logistic regression: *0.87*
  ],
)

== A good AUC is not a good list

#grid(columns: (1fr, 1fr, 1fr), gutter: 1em, align: center,
  big-number([0.87], [AUC]),
  big-number([0.71], [recall: cancellations found], color: accent),
  big-number([0.17], [precision: flagged \ who really cancel]),
)

#v(0.6em)

- Logistic regression with class weights on the *rare* version (repeated
  cross-validation)
- With 1 cancellation in 20, even a good ranking flags many stayers: of every
  *6 members called, only 1* was going to cancel
- With very rare positives, look at precision too, or at the
  *precision-recall curve* (`average_precision` in scikit-learn)
  @saito2015precision

== Choosing the threshold

- What for: the threshold turns a probability into a *decision* (who gets
  a retention call). `predict()` always uses 0.5
- How: as one more *hyper-parameter*, chosen with cross-validation on the
  training data (never on the test), to maximise your measure

```python
from sklearn.model_selection import TunedThresholdClassifierCV
lr = Pipeline([("prep", prep), ("lr", LogisticRegression(max_iter=1000))])
tuned = TunedThresholdClassifierCV(lr, scoring="balanced_accuracy", cv=5)
tuned.fit(X_tr, y_tr)
print(f"{tuned.best_threshold_:.2f} {balanced_accuracy_score(y_te, tuned.predict(X_te)):.3f}")
```

#grid(columns: (1fr, 2.4fr), gutter: 1.2em, align: horizon,
  code-file("output", ```text
  0.21 0.824
  ```),
  [Real #ds[Overfit Gym]: the threshold goes from 0.5 to 0.21, and the
  test balanced accuracy from 0.739 to 0.824. With known costs per mistake,
  the measure can be the money itself.],
)

= Training models
Help the model pay attention to the rare class.

== Why standard training struggles

- Most algorithms minimise the *overall* error: the majority class weighs
  more, and "always the majority" is already a low error
- Typical result: high TNR, low TPR. Four families of remedies
  @he2009learning:

#data-table(
  ([Strategy], [Idea], [Watch out for]),
  (
    ([Class weights], [Mistakes on the rare class cost more in training], [Not every model accepts them]),
    ([Undersampling], [Drop instances of the majority class], [Information is thrown away]),
    ([Oversampling], [Repeat instances of the minority class], [The model may memorise the copies]),
    ([SMOTE], [Create synthetic minority instances], [Needs distances: scale first]),
    ([Threshold], [Train as usual, then move the threshold], [Needs probabilities that rank well]),
  ),
  prose: true,
)

== Class weights: the simplest option

#grid(columns: (1.1fr, 1fr), gutter: 1.4em, align: horizon,
  [
    ```python
    LogisticRegression(class_weight="balanced")
    ```
    - Each mistake counts with the weight of its class: both classes add up
      to the same
    - Real gym: stays 0.65, cancels *2.18*. Rare version: 0.53 and *10.14*,
      a cancellation counts like 19 stays
    - Logistic regression, SVMs, trees, forests, `HistGradientBoosting`
  ],
  notation(
    ($w_c = n / (2 dot n_c)$, [weight of class $c$ with two classes]),
    ($n$, [instances in the training data]),
    ($n_c$, [instances of class $c$]),
  ),
)

#pitfall[KNN and `GradientBoostingClassifier` have no `class_weight`.]

== Resampling: change the training data

#grid(columns: (1.5fr, 1fr), gutter: 1.2em, align: horizon,
  fig(image("/figures/out/imb_resampling.svg", width: 100%)),
  [
    - *Undersampling*: keep 40 of the 771 who stay, at random
    - *Oversampling*: repeat the 40 cancellations until there are 771
    - *SMOTE*: create 731 new cancellations, different from the real ones
  ],
)

== SMOTE: synthetic minority instances

#fig(image("/figures/out/imb_smote.svg", width: 92%))

- Repeat until the classes are as balanced as wanted @chawla2002smote
- Based on distances, as KNN: *scale* the attributes first (topic 03.2)

== SMOTE and categorical attributes

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  pitfall(title: [Members that cannot exist])[
    After one-hot encoding, SMOTE interpolates the 0s and 1s too. On the
    rare gym, *90%* of the synthetic cancellations have some impossible value:
    `contract_monthly = 0.92`, or a member who joined "0.7 on a Thursday
    and 0.3 on a Sunday".
  ],
  keyidea(title: [Use the right variant])[
    - `SMOTENC`: numeric *and* categorical attributes. Interpolates the
      numeric ones, takes the most frequent category among the neighbours
    - `SMOTEN`: only categorical attributes
    - Or plain oversampling, which only copies real members
  ],
)

#tnote[Here the impossible values do not hurt: KNN with SMOTE, 0.736 of
balanced accuracy; with `SMOTENC`, 0.707 (within the noise). But the model
is learning from members that do not exist, so check.]

== Resampling only touches the training data

```python
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline   # not the scikit-learn one

model = Pipeline([("prep", prep),                    # as in topic 03.2
                  ("smote", SMOTE(random_state=42)),
                  ("knn", KNeighborsClassifier(15))])
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
cross_val_score(model, rare, y_rare, cv=cv, scoring="balanced_accuracy")
```

- Library: `imbalanced-learn` @lemaitre2017imbalanced. Its `Pipeline`
  resamples in `fit`, and does *nothing* in `predict`

#pitfall[Resampling *before* splitting puts copies (or neighbours) of test
members into training: the evaluation is optimistic. Test data must stay
original and imbalanced, as in real life.]

== Results on the rare #ds[Overfit Gym]

#data-table(
  ([Strategy], [Logistic regression], [KNN, $k = 15$], [Random forest]),
  (
    ([Nothing], [0.576], [0.505], [0.545]),
    ([Class weights], [0.766], [no option], [0.542]),
    ([Undersampling], [0.770], [0.744], [0.722]),
    ([Oversampling], [0.765], [0.724], [0.530]),
    ([SMOTE], [0.759], [0.736], [0.537]),
    ([Threshold (tuned)], [*0.783*], [*0.777*], [*0.734*]),
  ),
)

#v(0.3em)

#small[Balanced accuracy, 5-fold stratified cross-validation repeated 5
times. The spread between folds is 0.07 to 0.09: differences of 0.02 mean
nothing.]

- Every strategy beats doing nothing, *except* some with the random forest

== Reading the table

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  [
    *Why the forest does not react*
    - Its trees grow until every leaf is pure (topic 04.2): each member who cancels gets its
      own leaf
    - A *weight* on a pure leaf does not change its vote; a *copy* falls
      in the same leaf; a SMOTE point lands right next to a real cancellation
    - Only dropping stayers, or moving the threshold, changes what the
      forest says
  ],
  [
    *What the strategies really change*
    - Logistic regression: AUC between 0.86 and 0.87 with every strategy.
      The *ranking* hardly changes
    - What changes is where the line falls: weights and resampling move
      the *threshold* in disguise
    - So try the cheapest first: class weights or the threshold
  ],
)

#tnote[On the real gym (23% cancel), the same story, smaller: logistic
regression goes from 0.708 to about 0.78 with any strategy.]

== No silver bullet

+ Choose the *measure* first, from the business question
+ Evaluate with *stratified*, repeated cross-validation, and compare with
  the trivial model
+ Try the cheap remedies first: *class weights* or a tuned *threshold*
+ Treat resampling as one more *hyper-parameter*, inside an `imblearn`
  pipeline
+ The final test, on *original* imbalanced data

#keyidea[Evaluate with a measure that is fair to the rare class first; only
then choose how to train.]

#focus-slide[
  Supervised learning, done. \
  And if there is no target *at all*? \
  #text(size: 0.7em)[Next: *clustering* (topic 06)]
]

== Summary

#takeaways(
  [With imbalanced classes, accuracy hides the problem: look at the confusion matrix, recall, precision, balanced accuracy, and compare with the trivial model.],
  [The threshold sets the trade-off between finding positives and raising false alarms; the ROC curve and its AUC judge the ranking across all thresholds.],
  [Class weights, resampling (under, over, SMOTE) and a tuned threshold help the model see the rare class; resample only the training data, inside an imblearn pipeline.],
)

== References

#references(bibliography("/references/mlfbdm.bib", title: none, style: "ieee"))

#closing-slide(
  name: [Lisardo Prieto González],
  email: "lpgonzal@inf.uc3m.es",
  photo: "/assets/people/lpgonzal.jpg",
)[Machine Learning for Business Decision Making]
