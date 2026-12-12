// SPDX-FileCopyrightText: 2026 Lisardo Prieto González
// SPDX-FileCopyrightText: Ricardo Aler Mur (original course slides this work derives from)
// SPDX-License-Identifier: CC-BY-NC-SA-4.0
//
// 02.3 Decision trees, for classification and regression. Rebuilt from
// pages 26-75 of the 2025 slides "Basic models for classification and
// regression". The play tennis tree is built by hand; every number comes
// from datasets/tennis/tennis.csv. Trees are measured with the tools of
// 02.2 from the start.

#import "/template/theme/uc3m-slides.typ": *
#import "/decks/course.typ": course-roadmap, cover-author, cover-institution

#show: uc3m-theme.with(
  short-title: [Decision trees],
  keywords: ("decision trees", "entropy", "information gain", "Gini", "regression trees", "max_depth", "overfitting"),
  config-info(
    title: [Decision trees],
    subtitle: [A model made of questions, for classification and regression],
    author: cover-author,
    institution: cover-institution,
  ),
)

// The play tennis tree, as built in this deck.
#let tennis-tree = (
  test: [Sky?],
  branches: (
    ([Sunny], (
      test: [Humidity?],
      branches: (([$<= 77.5$], (leaf: [Yes])), ([$> 77.5$], (leaf: [No], positive: false))),
    )),
    ([Overcast], (leaf: [Yes])),
    ([Rainy], (
      test: [Windy?],
      branches: (([Yes], (leaf: [No], positive: false)), ([No], (leaf: [Yes]))),
    )),
  ),
)

// A bag of balls: `green` green ones and `orange` orange ones, five a row.
#let bag(green, orange) = box(
  stroke: 1pt + uc3m-blue-soft, radius: 10pt, inset: 0.55em,
  grid(columns: 5, gutter: 4pt,
    ..range(green).map(_ => circle(radius: 0.42em, fill: sem.example.main, stroke: none)),
    ..range(orange).map(_ => circle(radius: 0.42em, fill: accent, stroke: none)),
  ),
)
// A fair coin: heads or tails.
#let coin = circle(radius: 1.7em, fill: uc3m-blue-tint, stroke: 1.5pt + uc3m-blue,
  align(center + horizon, text(size: 0.75em, weight: "bold", fill: uc3m-blue)[heads\ or tails]))

// Three cases side by side: picture, caption and the value of a measure.
#let three-cases(cases) = grid(
  columns: (1fr, 1fr, 1fr), column-gutter: 1em, row-gutter: 0.6em, align: center + horizon,
  ..cases.map(c => c.at(0)),
  ..cases.map(c => small(c.at(1))),
  ..cases.map(c => text(size: 1.15em, weight: "bold", fill: uc3m-blue, c.at(2))),
)

// A candidate split at the root: the attribute and, for each branch, how
// many days of each class reach it.
#let split(test, branches) = scale(80%, reflow: true, tree-diagram(
  (test: test, branches: branches.map(((label, yes, no)) => (label, (
    leaf: [#yes Yes, #no No], positive: yes >= no)))),
  spacing: (0.5em, 1.8em),
))

#title-slide()

== Where we are

#course-roadmap(1)

= What a decision tree is
A model made of questions.

== Do we play tennis today?

#grid(columns: (1.15fr, 1fr), gutter: 1.2em, align: horizon,
  {
  set text(size: 0.8em)
  set table(inset: (x: 0.5em, y: 0.22em))
  data-table(
    ([Sky], [Temp. (F)], [Humidity (%)], [Windy], [Play]),
    (
      ([sunny], [85], [85], [no], [no]),
      ([sunny], [80], [90], [yes], [no]),
      ([overcast], [83], [86], [no], [yes]),
      ([rainy], [70], [96], [no], [yes]),
      ([rainy], [68], [80], [no], [yes]),
      ([rainy], [65], [70], [yes], [no]),
      ([overcast], [64], [65], [yes], [yes]),
      ([sunny], [72], [95], [no], [no]),
      ([sunny], [69], [70], [no], [yes]),
      ([rainy], [75], [80], [no], [yes]),
      ([sunny], [75], [70], [yes], [yes]),
      ([overcast], [72], [90], [yes], [yes]),
      ([overcast], [81], [75], [no], [yes]),
      ([rainy], [71], [91], [yes], [no]),
    ),
    target: 4,
  )},
  [
    14 days: the weather, and whether tennis was played.

    - Small enough to build a tree *by hand*
    - Two categorical attributes (sky, windy) and two numeric ones
      (temperature, humidity)
    - The classic example of the field, from Quinlan @quinlan1986induction

    #tnote[`datasets/tennis/tennis.csv`. Temperature is in degrees
    Fahrenheit, as in the original.]
  ],
)

== A tree for play tennis

#grid(columns: (1.4fr, 1fr), gutter: 1.2em, align: horizon,
  align(center, tree-diagram(tennis-tree)),
  [
    - *Root*: the first question
    - *Internal nodes*: more questions, one attribute each
    - *Branches*: the possible answers
    - *Leaves*: the prediction
  ],
)

#v(0.4em)

#example(title: [A new day: sunny, 60 F, humidity 65%, no wind])[
  Sky? Sunny. Humidity? 65 $<= 77.5$. Prediction: *Yes*.
]

== A tree is a set of rules

Each path from the root to a leaf is a rule:

#v(0.3em)

```text
IF sky = sunny AND humidity <= 77.5 THEN play = yes
IF sky = sunny AND humidity >  77.5 THEN play = no
IF sky = overcast                   THEN play = yes
IF sky = rainy AND windy = yes      THEN play = no
IF sky = rainy AND windy = no       THEN play = yes
```

#v(0.4em)

#keyidea[
  A tree can be *read and explained*: a bank can tell a customer why a loan
  was refused. Most models cannot.
]

#tnote[Temperature does not appear: the tree did not need it.]

== What a tree does in the feature space

#fig(image("/figures/out/tree_regions.svg", width: 84%),
  caption: [#ds[Overfit Gym], two attributes. Blue region: predicts "stays"; orange: "cancels".])

- Each question cuts the space with a line *parallel to an axis*, so the
  regions are always boxes
- The deeper the tree, the more boxes: with 188 leaves it is fencing in
  single members

= Building a tree
Choose the best question, split, and repeat.

== The algorithm

Starting at the root, with all the data:

+ *Stop* if all the instances have the same class, or there are too few,
  or no question improves anything: make a *leaf* with the majority class
#pause
+ Otherwise, choose the *best attribute* for this node
#pause
+ *Split* the data by its answers, and build each branch with the same
  procedure (*recursively*)
#pause

#v(0.6em)

#tnote[ID3 was the first algorithm of this kind @quinlan1986induction;
C4.5 added numeric attributes and statistical stopping rules
@quinlan1993c45; CART, the one in scikit-learn, always asks yes/no
questions @breiman1984classification.]

== Which question at the root?

Four candidates, and how many days of each class each branch receives:

#grid(columns: (1.3fr, 1fr), gutter: 1.2em, row-gutter: 0.6em, align: center,
  split([Sky?], (([Sunny], 2, 3), ([Overcast], 4, 0), ([Rainy], 3, 2))),
  split([Humidity $<= 82.5$?], (([Yes], 6, 1), ([No], 3, 4))),
  split([Temperature $<= 84$?], (([Yes], 9, 4), ([No], 0, 1))),
  split([Windy?], (([Yes], 3, 3), ([No], 6, 2))),
)

#think[Which one separates the classes best? We need a number to compare.]

== Measuring purity: entropy

#grid(columns: (1fr, 1fr), gutter: 1.4em, align: horizon,
  [
    How *mixed* a group is, for two classes:

    $ H = -p log_2 p - (1 - p) log_2 (1 - p) $

    #notation(
      ($p$, [proportion of one class in the group, e.g. of "yes"]),
      ($log_2$, [logarithm in base 2: the power of 2 that gives the number ($log_2 8 = 3$, $log_2 0.5 = -1$); by convention $0 dot log_2 0 = 0$]),
    )

    - *0*: pure, all the same class
    - *1*: half and half, the worst case
  ],
  fig(image("/figures/out/impurity_measures.svg", width: 100%),
    caption: [Entropy and two alternatives, by proportion of one class.]),
)

== Entropy, with an example

How *surprised* will we be by the result?

#v(0.3em)

#three-cases((
  (bag(10, 0), [All green: we *know* the next ball is green. No surprise], [$H = 0$]),
  (bag(9, 1), [9 green, 1 orange: almost sure, a small surprise now and then], [$H = 0.47$]),
  (coin, [A fair coin, 50/50: impossible to guess. The most uncertain case], [$H = 1$]),
))

#v(0.5em)

#small[$H$ is measured in *bits*: how many yes/no questions we need, on
average, to learn the result. The coin needs one; the green bag, none.
For 9 and 1: $-0.9 log_2 0.9 - 0.1 log_2 0.1 = 0.137 + 0.332 = 0.47$.]

== Gini, with an example

$ "Gini" = 1 - sum_c p_c^2 $
#align(center, small[$p_c$: proportion of colour (class) $c$ in the bag])

Take a ball, put it back, take another: Gini is the *probability that the
two are of different colours*.

#three-cases((
  (bag(10, 0), [$1 - 1^2$], [$0$]),
  (bag(9, 1), [$1 - 0.9^2 - 0.1^2$], [$0.18$]),
  (bag(5, 5), [$1 - 0.5^2 - 0.5^2$, like the coin], [$0.5$]),
))

== Misclassification error, with an example

$ "Error" = 1 - max_c p_c $
#align(center, small[$max_c p_c$: proportion of the most common colour (class)])

Always guess the most common colour: how often are we *wrong*?

#three-cases((
  (bag(10, 0), [Guess green: never wrong], [$0$]),
  (bag(9, 1), [Guess green: wrong 1 time in 10], [$0.1$]),
  (bag(5, 5), [Either guess: wrong half the time], [$0.5$]),
))

== The three measures, side by side

#grid(columns: (1fr, 1fr), gutter: 1.2em, align: horizon,
  [
    #data-table(
      ([Bag], [Entropy], [Gini], [Error]),
      (
        ([10 green], [0], [0], [0]),
        ([9 green, 1 orange], [0.47], [0.18], [0.10]),
        ([7 green, 3 orange], [0.88], [0.42], [0.30]),
        ([5 green, 5 orange], [1], [0.5], [0.5]),
      ),
    )
    #v(0.4em)
    - All three: *0 when pure*, largest at *50/50*
    - Entropy and Gini are curves and react to every change in the mix;
      the error is made of straight lines and often cannot tell two
      splits apart. That is why trees are built with the first two
  ],
  fig(image("/figures/out/impurity_measures.svg", width: 100%),
    caption: [The three measures, by proportion of one class.]),
)

== The entropy of a split: Sky

#data-table(
  ([Branch], [Days], [Yes / No], [$p$ (yes)], [Entropy $H$]),
  (
    ([Sunny], [5], [2 / 3], [0.4], [0.971]),
    ([Overcast], [4], [4 / 0], [1.0], [0]),
    ([Rainy], [5], [3 / 2], [0.6], [0.971]),
  ),
  target: 4,
)

#v(0.4em)

A split is as good as the *weighted average* of its branches, each
weighing its share of the days:

$ H_"Sky" = 5 / 14 dot 0.971 + 4 / 14 dot 0 + 5 / 14 dot 0.971 = bold(0.694) $

#small[Sunny: $-0.4 log_2 0.4 - 0.6 log_2 0.6 = 0.971$. Before any split,
with 9 yes and 5 no, the entropy is 0.940.]

== Numeric attributes: choosing a threshold

A numeric attribute becomes a yes/no question, "$<= X$?". Which $X$?

#v(0.3em)

#align(center, small[
  Temperature, sorted, with the class of each day:\
  #text(font: font-mono)[64 #text(fill: sem.example.main)[Y], 65 #text(fill: accent)[N], 68 #text(fill: sem.example.main)[Y], 69 #text(fill: sem.example.main)[Y], 70 #text(fill: sem.example.main)[Y], 71 #text(fill: accent)[N], 72 #text(fill: accent)[N]#text(fill: sem.example.main)[Y], 75 #text(fill: sem.example.main)[YY], 80 #text(fill: accent)[N], 81 #text(fill: sem.example.main)[Y], 83 #text(fill: sem.example.main)[Y], 85 #text(fill: accent)[N]]
])

#v(0.3em)

- Try a threshold between each pair of consecutive values: 64.5, 66.5...
- Keep the one with the *lowest weighted entropy*: $X = 84$, entropy 0.827
- Humidity, the same way: best $X = 82.5$, entropy 0.788

#tnote[Only thresholds where the class changes can be the best one.
scikit-learn uses the midpoint between the two values.]

== The root: Sky wins

#grid(columns: (1fr, 1fr), gutter: 1.6em, align: horizon,
  data-table(
    ([Attribute], [Weighted entropy], [Information gain]),
    (
      ([*Sky*], [*0.694*], [*0.247*]),
      ([Humidity $<= 82.5$], [0.788], [0.152]),
      ([Temperature $<= 84$], [0.827], [0.113]),
      ([Windy], [0.892], [0.048]),
    ),
    highlight-rows: (0,),
  ),
  [
    - The *lowest* entropy after the split wins
    - *Information gain* says the same the other way round: entropy before
      (0.940) minus entropy after. The *highest* wins
  ],
)

$ "Gain" = H_"before" - H_"after" $

#small[$H_"before"$: entropy of the node before splitting (0.940 at the
root). $H_"after"$: weighted entropy of its branches.]

== Then, recursively

#grid(columns: (1.3fr, 1fr), gutter: 1.2em, align: horizon,
  align(center, scale(85%, reflow: true, tree-diagram(tennis-tree))),
  [
    - *Overcast*: 4 yes. Pure: a leaf
    - *Sunny* (5 days): humidity $<= 77.5$ gives two pure groups
    - *Rainy* (5 days): windy gives two pure groups
  ],
)

#think[
  In the sunny branch, could the algorithm ask about the sky again?
  #pause
  It could, but it is useless: all the days there are sunny, so the
  question does not separate anything.
]

== Other purity measures

#grid(columns: (1fr, 1fr), gutter: 1.6em,
  [
    *Gini impurity*, the default in scikit-learn:

    $ "Gini" = 1 - sum_c p_c^2 $

    #notation(
      ($p_c$, [proportion of class $c$ in the group]),
      ($sum_c$, [add up over all the classes ($sum$: *capital sigma*)]),
    )
  ],
  [
    - Same idea as entropy: 0 when pure, largest when mixed
    - Faster to compute (no logarithms), and nearly always picks the same
      questions
    - In scikit-learn: `criterion="gini"` (default), `"entropy"` or
      `"log_loss"`
  ],
)

= When to stop
A tree can grow until it memorises the data.

== Why stop, and how

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  [
    A tree can keep asking until every leaf has one instance: perfect on
    the training data, and useless with new data. Leaves built on 2 or 3
    instances are just noise.
  ],
  [
    *Hyper-parameters* that stop it:
    - `max_depth`: maximum number of questions in a row
    - `min_samples_split`: instances a node needs to be split
    - `min_samples_leaf`: instances every leaf must keep
  ],
)

#pitfall[With the default values, scikit-learn grows the tree until every
leaf is pure: almost always too much.]

== Deeper is not better

#fig(image("/figures/out/tree_depth_curve.svg", width: 80%),
  caption: [Measured with cross-validation, as in topic 02.2. Dashed line: always "stays".])

- *Training data*: always better with more depth, up to 100% and 0 €
- *New data*: #ds[Overfit Gym] is best with depth 1 (79.9%); #ds[Gradient Falls] with
  depth 6 (MAE 149 €). Beyond that, the tree memorises

== Attributes that need care

#grid(columns: (1fr, 1fr, 1fr), gutter: 1em,
  [*Many different values*\
  #small[A customer ID gives one pure branch per customer: perfect
  entropy, zero use. C4.5 penalises such attributes (*gain ratio*); CART
  only asks yes/no questions.]],
  [*Missing values*\
  #small[C4.5 sends an instance with a missing value down every branch,
  with a weight. scikit-learn trees accept missing values since version
  1.3.]],
  [*Categories*\
  #small[In theory trees handle them directly. scikit-learn's trees need
  numbers: categories must be encoded first (a later topic, 03.2).]],
)

= Trees for regression
The same questions, a number in each leaf.

== Regression trees

- Each leaf predicts the *average* of the targets that reach it
- The best question leaves the *most similar values together*: the lowest
  weighted *variance* of the branches #small[(variance: mean squared distance
  of the values to their average; 0 if they are all equal)]

#fig(image("/figures/out/tree_regression_steps.svg", width: 76%),
  caption: [Rent from size alone in #ds[Kernel Park]. Each step is a leaf.])

== A regression tree for #ds[Gradient Falls]

#grid(columns: (1.5fr, 1fr), gutter: 1.2em, align: horizon,
  align(center, tree-diagram((
    test: [Size $<= 79.5$ m²?],
    branches: (
      ([Yes], (test: [Distance $<= 1.4$ km?], branches: (
        ([Yes], (leaf: [1282 € (91)])),
        ([No], (leaf: [772 € (355)])),
      ))),
      ([No], (test: [Distance $<= 3.6$ km?], branches: (
        ([Yes], (leaf: [1874 € (141)])),
        ([No], (leaf: [1239 € (213)])),
      ))),
    ),
  ), spacing: (0.8em, 3em))),
  [
    - Depth 2, all 800 flats
    - Each leaf: average rent, and how many flats it has
    - The tree found on its own what matters most: *size*, then
      *distance to the centre*
  ],
)

#tnote[Each leaf predicts a single number for very different flats. A
*model tree* does better: next slide.]

== Regression tree or model tree?

Salary by age, for data miners and for everybody else (a small made-up
example: data miners earn 100 € more per year of age, the rest 10 €).

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  [
    *Regression tree*: an *average* in each leaf
    #v(0.3em)
    #align(center, scale(85%, reflow: true, tree-diagram((
      test: [Data miner?],
      branches: (
        ([Yes], (test: [Age $<= 30$?], branches: (
          ([Yes], (leaf: [2500 €])), ([No], (leaf: [4250 €])),
        ))),
        ([No], (test: [Age $<= 30$?], branches: (
          ([Yes], (leaf: [2050 €])), ([No], (leaf: [2225 €])),
        ))),
      ),
    ), spacing: (0.6em, 2.6em))))
  ],
  [
    *Model tree*: a *formula* in each leaf, a straight line fitted to its
    instances (a linear regression)
    #v(0.3em)
    #align(center, scale(85%, reflow: true, tree-diagram((
      test: [Data miner?],
      branches: (
        ([Yes], (leaf: [$2000 + 100 dot ("age" - 20)$])),
        ([No], (leaf: [$2000 + 10 dot ("age" - 20)$])),
      ),
    ), spacing: (0.6em, 2.6em))))
  ],
)

== Regression tree or model tree: what they predict

#fig(image("/figures/out/tree_model_vs_regression.svg", width: 90%),
  caption: [Points: the data. Lines: what each tree predicts for every age.])

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  small[*Regression tree*: steps. It needs more leaves to follow a trend,
  and each step is an average of few instances.],
  small[*Model tree*: two leaves and *no error*, because inside each leaf
  the salary grows in a straight line. M5 and Cubist build them; they are
  not in scikit-learn.],
)

= In practice

== What the tree found in #ds[Overfit Gym]

#grid(columns: (1.5fr, 1fr), gutter: 1.2em, align: horizon,
  align(center, tree-diagram((
    test: [Days since visit $<= 27.5$?],
    branches: (
      ([Yes], (test: [Contract?], branches: (
        ([Annual], (leaf: [6% cancel])),
        ([Monthly], (test: [Complaints?], branches: (
          ([0], (leaf: [14% cancel])),
          ([1 or more], (leaf: [48% cancel], positive: false)),
        ))),
      ))),
      ([No], (leaf: [75% cancel], positive: false)),
    ),
  ), spacing: (0.8em, 2.6em))),
  [
    - Complaints only matter on *monthly* contracts: an *interaction*,
      which the tree finds by asking one question after another
    - KNN cannot show this; a tree tells the gym *whom* to call first

    #small[Simplified from a depth-3 tree trained with all the members.]
  ],
)

== Trees in scikit-learn

#grid(columns: (1.5fr, 1fr), gutter: 1em,
  ```python
  from sklearn.tree import DecisionTreeClassifier, export_text
  ...
  gym["monthly"] = (gym["contract"] == "monthly").astype(int)
  cols = ["tenure_months", "monthly_fee", "visits_per_week",
          "days_since_last_visit", "complaints_3m", "monthly"]
  X, y = gym[cols], gym["churn"]

  tree = DecisionTreeClassifier(max_depth=2, random_state=42)
  cv = KFold(n_splits=5, shuffle=True, random_state=42)
  print(f"{cross_val_score(tree, X, y, cv=cv).mean():.3f}")

  tree.fit(X, y)  # final model, with all the data
  print(export_text(tree, feature_names=cols))
  ```,
  code-file("output", ```text
  0.794
  |--- days_since_last_visit <= 27.50
  |   |--- monthly <= 0.50
  |   |   |--- class: no
  |   |--- monthly >  0.50
  |   |   |--- class: no
  |--- days_since_last_visit >  27.50
  |   |--- visits_per_week <= 3.30
  |   |   |--- class: yes
  |   |--- visits_per_week >  3.30
  |   |   |--- class: no
  ```),
)

#tnote[No scaling needed: a tree compares each attribute with a threshold,
never two attributes with each other. Two leaves that both say "no" still
help: one is much purer than the other. For regression,
`DecisionTreeRegressor`.]

== KNN or tree?

#grid(columns: (1fr, 1fr), gutter: 1.6em,
  data-table(
    ([#ds[Overfit Gym]], [Accuracy]),
    (
      ([Always "stays"], [77.1%]),
      ([Tree, depth 1], [79.9%]),
      ([KNN, $k = 15$], [*81.5%*]),
    ),
  ),
  data-table(
    ([#ds[Gradient Falls]], [MAE]),
    (
      ([Always the mean], [403 €]),
      ([KNN, $k = 5$], [157 €]),
      ([Tree, depth 6], [*149 €*]),
    ),
  ),
)

#v(0.4em)

- Neither model always wins: it depends on the problem, so both are
  measured the same way
- Here the depth was chosen by looking at the cross-validation results:
  slightly optimistic. How to do it properly, in a later topic, 03.1

== Advantages and drawbacks

#grid(columns: (1fr, 1fr), gutter: 1.6em,
  [
    *Advantages*
    - *Interpretable*: the attributes near the root matter most
    - No scaling needed
    - Fast to train, and many classes are no problem
    - They can deal with missing values
  ],
  [
    *Drawbacks*
    - Boundaries in boxes: poor for oblique ones
    - They *overfit* easily: depth must be tuned
    - Unstable: small changes in the data can change the whole tree

    #small[Combining many trees fixes most of this: random forests and
    boosting (later topics, 04.2 and 04.3).]
  ],
)

#focus-slide[
  How do we choose `max_depth`, or the `k` of KNN, properly? \
  #text(size: 0.7em)[Next: *hyper-parameter tuning* (topic 03.1)]
]

== Summary

#takeaways(
  [A tree asks one question per node, chosen to leave the *purest groups* (lowest entropy or Gini; lowest variance in regression).],
  [It reads as *rules*, needs no scaling and finds interactions; its regions are boxes parallel to the axes.],
  [Left alone it *memorises*: limit it with `max_depth` and its relatives, and measure it with cross-validation.],
)

== References

#references(bibliography("/references/mlfbdm.bib", title: none, style: "ieee"))

#closing-slide(
  name: [Lisardo Prieto González],
  email: "lpgonzal@inf.uc3m.es",
  photo: "/assets/people/lpgonzal.jpg",
)[Machine Learning for Business Decision Making]
