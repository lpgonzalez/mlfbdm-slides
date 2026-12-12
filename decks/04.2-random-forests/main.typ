// SPDX-FileCopyrightText: 2026 Lisardo Prieto González
// SPDX-FileCopyrightText: Ricardo Aler Mur (original course slides this work derives from)
// SPDX-License-Identifier: CC-BY-NC-SA-4.0
//
// 04.2 Bagging and random forests. Rebuilt from the 2025 slides "Advanced
// models: Bagging and Random Forests", with the course datasets. Every
// number comes from running the code shown.

#import "/template/theme/uc3m-slides.typ": *
#import "/decks/course.typ": course-roadmap, cover-author, cover-institution

#show: uc3m-theme.with(
  short-title: [Bagging and random forests],
  keywords: ("ensembles", "bagging", "bootstrap", "random forests", "out-of-bag", "feature importance", "permutation importance", "extra-trees"),
  config-info(
    title: [Bagging and random forests],
    subtitle: [Many unstable trees, one stable model],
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

= Ensembles
Asking many models instead of one.

== Ensembles of models

An *ensemble* combines the predictions of many *base models*. Three main
families:

#grid(columns: (1fr, 1fr, 1fr), gutter: 1em,
  definition(title: [Bagging])[
    Base models trained *in parallel*, each on a different sample of the
    data. *Random forests*: today
  ],
  definition(title: [Boosting])[
    Base models trained *in sequence*, each fixing the mistakes of the
    previous ones. Next topic, 04.3
  ],
  definition(title: [Stacking])[
    A model that learns how to *combine* the predictions of other models
  ],
)

#v(0.4em)

#small[The idea behind all of them: different models make *different
mistakes*, and combining them cancels part of those mistakes.]

== Why averaging helps

#fig(image("/figures/out/ens_average.svg", width: 70%),
  caption: [Made-up data (dashed: the true curve). Error: average distance to the true curve.])

- A deep tree follows the noise of *its* data: change the data slightly
  and the tree changes a lot. It is *unstable*
- Their mistakes go in different directions: the *average* is closer to
  the truth (0.14 against 0.22)

= Bagging
Bootstrap aggregating.

== Bootstrap samples

#fig(image("/figures/out/ens_bootstrap.svg", width: 58%),
  caption: [A data table with 6 instances (rows) and three bootstrap samples of it. Orange: rows drawn more than once.])

- *Rows*: drawn *at random, with replacement* (a row can be drawn again),
  as many as in the data
- *Columns*: *all* of them in bagging. Random attributes come with random
  forests, and change at *every node*, not per tree

#let hl(x) = text(fill: accent, weight: "bold", x)

== Bagging

#align(center, diagram(
  spacing: (1.4em, 0.3em),
  edge-stroke: 1pt + uc3m-blue-mid,
  node((0, 1), step[Data: 1 2 3 4 5 6], name: <d>),
  node((1, 0), think-step[1 2 2 4 5 6], name: <d1>),
  node((1, 1), think-step[1 3 3 4 6 6], name: <d2>),
  node((1, 2), think-step[2 3 4 4 5 5], name: <d3>),
  node((2, 0), step[Tree 1], name: <t1>),
  node((2, 1), step[Tree 2], name: <t2>),
  node((2, 2), step[Tree 3], name: <t3>),
  node((3, 1), out-step[Vote \ (or average)], name: <v>),
  edge(<d>, <d1>, "-|>"), edge(<d>, <d2>, "-|>"), edge(<d>, <d3>, "-|>"),
  edge(<d1>, <t1>, "-|>"), edge(<d2>, <t2>, "-|>"), edge(<d3>, <t3>, "-|>"),
  edge(<t1>, <v>, "-|>"), edge(<t2>, <v>, "-|>"), edge(<t3>, <v>, "-|>"),
))

- The samples of the previous slide, each one training its own tree
- To predict: *vote* (classification, also giving probabilities) or
  *average* (regression)
- The name: #hl[b]ootstrap #hl[agg]regat#hl[ing] @breiman1996bagging

== How many instances are left out?

#grid(columns: (1fr, 1fr), gutter: 1.4em, align: horizon,
  [
    Each draw misses a given instance with probability $1 - 1/N$. After $N$
    draws:

    $ (1 - 1/N)^N approx e^(-1) approx 0.368 $

    #small[About *37%* of the instances are *not* in each bootstrap sample
    (with $N = 1000$ members, 367 on average). They are its *out-of-bag*
    instances: useful in a few slides.]
  ],
  notation(
    ($N$, [number of training instances, and size of each sample]),
    ($1 - 1/N$, [probability that one draw picks some *other* instance]),
    ($(1 - 1/N)^N$, [probability of being missed by all $N$ draws]),
    ($e$, [Euler's number, 2.718...; $e^(-1) = 1/e$]),
  ),
)

== Which models benefit?

#grid(columns: (1fr, 1fr), gutter: 1.6em, align: horizon,
  data-table(
    ([#ds[Overfit Gym], 5-fold CV], [Alone], [Bagging 100]),
    (
      ([Deep tree], [74.9%], [*81.5%*]),
      ([KNN, $k = 15$], [82.7%], [83.2%]),
    ),
  ),
  [
    - *Unstable* models gain a lot: deep trees, neural networks (not in
      this course)
    - *Stable* ones barely change: KNN, SVMs, linear models. Different
      samples give almost the same model, so there is nothing to average
      out
  ],
)

#v(0.4em)

#keyidea[Bagging reduces *variance* (the model changing too much with the
data: overfitting), not *bias* (a model too simple: underfitting).]

= Random forests
Bagging plus a little extra randomness.

== Random forests

Bagged trees still look alike: they all pick the strongest attributes
first. A *random forest* @breiman2001random decorrelates them:

#grid(columns: (1fr, 1fr), gutter: 1.4em, align: horizon,
  [
    - Each tree on its own *bootstrap* sample, as in bagging
    - At *each node*, choose the best question among only $m$ attributes
      picked *at random* (out of $M$)
    - Typical: $m = sqrt(M)$ for classification, $m = M slash 3$ for
      regression. With $m = M$, it is plain bagging
  ],
  notation(
    ($M$, [number of attributes: 17 on #ds[Overfit Gym] after one-hot]),
    ($m$, [attributes drawn at each node: `max_features` (also called *mtry*)]),
    ($sqrt(M)$, [$sqrt(17) approx 4$]),
  ),
)

#small[Trees ask about different attributes, their mistakes become less
alike, and the vote improves. Also faster.]

== Random attributes at each node

#align(center, diagram(
  spacing: (1.2em, 1.0em),
  edge-stroke: 1pt + uc3m-blue-mid,
  node((1, 0), step[Draws: `age`, `contract`, `visits`, `payment` \ best: *`visits`*], name: <r>),
  node((0, 1), step[Draws: `fee`, `tenure`, `days`, `age` \ best: *`days`*], name: <a>),
  node((2, 1), step[Draws: `complaints`, `fee`, `payment`, `tenure` \ best: *`complaints`*], name: <b>),
  edge(<r>, <a>, "-|>"), edge(<r>, <b>, "-|>"),
))

- One tree, $m = 4$: *every node* draws 4 attributes and asks the best
  question *among those*. Made-up draws, shortened names
- The strongest attribute (`days`) was not drawn at the root: this tree
  starts differently from its neighbours
- Over its nodes, a tree still uses many attributes

== More trees never hurt

#grid(columns: (1.1fr, 1fr), gutter: 1.4em, align: horizon,
  fig(image("/figures/out/ens_oob_trees.svg", width: 100%),
    caption: [Out-of-bag accuracy (explained next) of a random forest.]),
  [
    - Accuracy rises quickly and then *levels off*: from 50 trees, the
      small ups and downs are noise
    - Adding trees does *not* overfit: it only averages more
    - The price is time and memory. A few hundred trees is usually
      plenty
  ],
)

== Out-of-bag: a free test set

#grid(columns: (1fr, 1.15fr), gutter: 1.4em, align: horizon,
  [
    #definition(title: [Out-of-bag (OOB)])[
      The instances a tree's bootstrap sample *left out*. The tree never
      saw them: they can test it.
    ]
    - *OOB prediction*: the vote of only the trees that did *not* see
      the instance
    - *OOB accuracy*: share of right OOB predictions
  ],
  data-table(
    ([Instance], [Left out by], [Predicted by]),
    (
      ([1], [Sample 3], [Tree 3]),
      ([2], [Sample 2], [Tree 2]),
      ([3], [Sample 1], [Tree 1]),
      ([4], [none], [(no OOB vote)]),
      ([5], [Sample 2], [Tree 2]),
      ([6], [Sample 3], [Tree 3]),
    ),
  ),
)

#small[Samples of the bootstrap slide. With hundreds of trees, each instance
is left out by about a third of them.]

== Out-of-bag estimation in code

Each tree never saw about 37% of the instances. For each instance, vote
only with the trees that did *not* train on it, and compare with its true
class: the *out-of-bag* (OOB) accuracy, with no data set aside.

#{
set text(size: 0.86em)
```python
rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=5,
                            oob_score=True, random_state=42)
model = Pipeline([("prep", prep), ("rf", rf)]).fit(gym, y)
print(model["rf"].oob_score_)
```
}

#grid(columns: (1fr, 2fr), gutter: 1.2em,
  code-file("output", ```text
  0.821
  ```),
  small[5-fold cross-validation of the same forest: 82.2%, with five
  trainings instead of one. To *compare* or *tune* models, still use the
  same cross-validation for all.],
)

== Random forests on the course datasets

#grid(columns: (1fr, 1fr), gutter: 1.6em,
  data-table(
    ([#ds[Overfit Gym]], [Accuracy]),
    (
      ([Deep tree], [74.9%]),
      ([Tree, depth 4], [78.4%]),
      ([Bagging, 100 trees], [81.5%]),
      ([Random forest, 100 trees], [81.9%]),
      ([(Linear SVM, topic 04.1)], [(84.6%)]),
    ),
  ),
  data-table(
    ([#ds[Gradient Falls]], [MAE]),
    (
      ([Deep tree], [164 €]),
      ([Tree, tuned (topic 03.1)], [146 €]),
      ([Bagging, 100 trees], [123 €]),
      ([Random forest, tuned (nested)], [119 €]),
      ([(RBF SVR, topic 04.1)], [(95 €)]),
    ),
  ),
)

#v(0.4em)

- Forests are *much better than one tree*, with almost no tuning
- But not the best everywhere: here a well-tuned SVM wins on both. There
  is no model that is best for every problem: *compare*

= Feature importance
Which attributes does the forest use?

== What is feature importance for?

*Feature importance*: how much a trained model *relies on* each attribute
for its predictions. One number per attribute.

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  definition(title: [What it is useful for])[
    - *Explaining* the model: "the forest looks mostly at recent visits
      and complaints"
    - *Finding useless attributes*, to remove them (a later topic, 05.1)
    - *Catching mistakes*: an attribute that should not matter but
      dominates may be a leak (topic 03.2)
  ],
  definition(title: [What it is not])[
    - *Not causation*: it says what the model *uses*, not what *causes*
      churn. Cutting complaints by decree will not keep members
    - Not unique: it depends on the model and on how it is measured
      (next slide)
  ],
)

== Two ways to measure importance

#fig(image("/figures/out/ens_importance.svg", width: 66%),
  caption: [Random forest, #ds[Overfit Gym] (70% train, 30% test). Orange: `age`, unrelated to churn here.])

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  [- *Impurity* (`feature_importances_`): how much the questions on each
    attribute *reduce the Gini* of the nodes, during training. `age`
    gets 7%],
  [- *Permutation*: how much *test* accuracy drops when the values of one
    attribute are shuffled. `age`: 0.5 points, almost nothing],
)

== Impurity importance: what one question earns

Each question of a tree splits a node into two *purer* ones (Gini, from
topic 02.3). The *decrease* in Gini is credited to the attribute asked about.

#align(center, diagram(
  spacing: (2.4em, 0.6em),
  edge-stroke: 1pt + uc3m-blue-mid,
  node((1, 0), step[100 members: 30 cancel, 70 stay \ Gini 0.42], name: <p>),
  node((0, 1), step[60 members: 5 cancel \ Gini 0.15], name: <l>),
  node((2, 1), step[40 members: 25 cancel \ Gini 0.47], name: <r>),
  edge(<p>, <l>, "-|>", label: text(size: size.xs)[`days` $<=$ 14], label-side: right),
  edge(<p>, <r>, "-|>", label: text(size: size.xs)[`days` $>$ 14], label-side: left),
))

- Gini after the question, each child weighted by its size:
  $0.6 dot 0.15 + 0.4 dot 0.47 = 0.28$. Decrease: $0.42 - 0.28 = 0.14$,
  *credited to `days`*

#small[Made-up numbers. "Cleaning" a node: making it purer (the left child
is almost all "stay"). Gini as in topic 02.3.]

== Impurity importance: adding it up

#grid(columns: (1fr, 1fr), gutter: 1.4em, align: horizon,
  [
    For attribute $j$, add the decreases of every node that asks about
    it, weighted by how many instances reach the node:

    $ I_j = sum_(t "asks about" j) n_t / N dot Delta G_t $

    Then normalise (all attributes add up to 1) and average over the
    trees.
  ],
  notation(
    ($t$, [a node of the tree]),
    ($n_t, N$, [instances reaching node $t$; instances in the training data]),
    ($Delta G_t$, [decrease in Gini at node $t$ (*Delta*: "change in")]),
    ($I_j$, [importance of attribute $j$]),
  ),
)

#pitfall[On the *training* data, attributes with many values (`age`)
offer many thresholds, and some lower the Gini *by chance*: the first
tree of our forest asks about `age` at its root.]

== Permutation importance: the algorithm

#grid(columns: (1.15fr, 1fr), gutter: 1.4em, align: horizon,
  code-file("idea", ```text
  split once: train and test (fixed)
  train the model once
  base = accuracy on the test
  for each attribute j:
      repeat 20 times:
          copy the test
          shuffle column j only
          acc = accuracy on that copy
      importance(j) = base - mean of acc
  ```),
  [
    - The split and the model *do not change*: the same trained model
      predicts the same test members
    - Only *one column* changes at a time; the others keep their true
      values. Any drop in accuracy can only come from that column
    - Shuffling keeps the column's values, but *breaks their link* with
      each member: as if the model had to do without that attribute
  ],
)

== Permutation importance: an example

Shuffling `days_since_last_visit` among the 300 test members, once:

#grid(columns: (1.4fr, 1fr), gutter: 1.4em, align: horizon,
  data-table(
    ([Member], [`days`], [Shuffled], [True], [Before], [After]),
    (
      ([#ds[C0176]], [7], [3], [yes], [yes], [yes]),
      ([#ds[C0626]], [13], [3], [no], [no], [no]),
      ([#ds[C0730]], [1], [25], [no], [no], [*yes*]),
      ([#ds[C0849]], [44], [1], [yes], [yes], [*no*]),
      ([#ds[C0998]], [56], [0], [yes], [yes], [*no*]),
    ),
  ),
  [
    - *Before* and *After*: the model's prediction with the true and with
      the shuffled value; everything else equal
    - 30 of 300 predictions change: 23 go from right to wrong, 7 the other
      way
    - Accuracy: 84.3% before, 79.0% after
    - Averaged over 20 shuffles: a drop of *4.4 points*
  ],
)

== Permutation importance in code

#{
set text(size: 0.86em)
```python
from sklearn.inspection import permutation_importance
model.fit(X_train, y_train)
result = permutation_importance(model, X_test, y_test,
                                n_repeats=20, random_state=42)
for name, value in zip(X_test.columns, result.importances_mean):
    print(f"{name:22} {value:.3f}")
```
}

#grid(columns: (1fr, 1fr), gutter: 1.2em,
  code-file("output", ```text
  complaints_3m          0.044
  days_since_last_visit  0.044
  visits_per_week        0.031
  contract               0.026
  age                    0.005
  ```),
  small[Works with *any* model (it only needs predictions), on the
  *original* columns, through the whole pipeline. Each attribute is
  shuffled 20 times; the result is the average drop. The impurity bias
  is well known @strobl2007bias.],
)

= Extra-trees
Even more randomness.

== Extremely randomised trees

*Extra-trees* @geurts2006extremely push randomness further:

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  definition(title: [Random forest])[
    - A bootstrap sample per tree
    - At each node, $m$ random attributes, each with its *best* threshold
  ],
  definition(title: [Extra-trees])[
    - All the training data per tree
    - At each node, $m$ random attributes, each with a *random* threshold
  ],
)

- The best threshold is most of a tree's work: random ones are *faster*
  (500 trees, #ds[Gradient Falls]: 1.0 s against 1.3 s)
- Results close to a forest: 80.7% and 127 € here, against 81.9% and
  123 €. Worth trying with large data

== Hyper-parameters

#data-table(prose: true,
  ([Hyper-parameter], [In scikit-learn], [Advice]),
  (
    ([Number of trees], [`n_estimators=100`], [more is never worse, only slower; a few hundred]),
    ([Attributes per node], [`max_features`], [the main one: try $sqrt(M)$, $M slash 3$, $M slash 2$, $M$]),
    ([Leaf size], [`min_samples_leaf=1`], [larger leaves: smoother, less memory]),
    ([Depth], [`max_depth=None`], [usually left deep: the vote controls overfitting]),
    ([Parallel training], [`n_jobs=-1`], [all the processor cores: trees are independent]),
  ),
)

#v(0.4em)

#pitfall[The default `max_features` differs: `"sqrt"` in
`RandomForestClassifier` but `1.0` (all of them, so plain bagging) in
`RandomForestRegressor`. Tune it.]

#focus-slide[
  Bagging: many trees, side by side. \
  What if each tree learnt from the previous one? \
  #text(size: 0.7em)[Next: *boosting* (topic 04.3)]
]

== Summary

#takeaways(
  [*Bagging* trains one model per bootstrap sample and votes: it reduces *variance*, so it helps unstable models such as deep trees.],
  [*Random forests* add random attributes at each node; more trees never overfit, and the *out-of-bag* instances (about 37%) give a free estimate.],
  [For importance, prefer *permutation* to impurity. Forests beat single trees easily, but compare: on our data, a tuned SVM still wins.],
)

== References

#references(bibliography("/references/mlfbdm.bib", title: none, style: "ieee"))

#closing-slide(
  name: [Lisardo Prieto González],
  email: "lpgonzal@inf.uc3m.es",
  photo: "/assets/people/lpgonzal.jpg",
)[Machine Learning for Business Decision Making]
