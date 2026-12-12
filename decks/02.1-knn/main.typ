// SPDX-FileCopyrightText: 2026 Lisardo Prieto González
// SPDX-FileCopyrightText: Ricardo Aler Mur (original course slides this work derives from)
// SPDX-License-Identifier: CC-BY-NC-SA-4.0
//
// 02.1 Basic concepts and k-nearest neighbours. Rebuilt from pages 1-25 of
// the 2025 slides "Basic models for classification and regression", with
// the course datasets (Overfit Gym, Gradient Falls) and a regression
// example next to every classification one.

#import "/template/theme/uc3m-slides.typ": *
#import "/decks/course.typ": course-roadmap, cover-author, cover-institution

#show: uc3m-theme.with(
  short-title: [Basic concepts and KNN],
  keywords: ("k-nearest neighbours", "KNN", "feature space", "distance", "scaling", "classification", "regression"),
  config-info(
    title: [Basic concepts and KNN],
    subtitle: [The vocabulary of machine learning, and a first model: the $k$ nearest neighbours],
    author: cover-author,
    institution: cover-institution,
  ),
)

#title-slide()

== Where we are

#course-roadmap(1)

= The vocabulary
Rows, columns, and the column we want to predict.

== A dataset: the members of #ds[Overfit Gym]

#data-table(
  ([Member], [Months enrolled], [Contract], [Fee (€)], [Visits/week], [Days since visit], [Cancels?]),
  (
    ([#ds[C0001]], [8], [annual], [30.90], [1.4], [39], [yes]),
    ([#ds[C0002]], [15], [monthly], [47.92], [2.2], [2], [no]),
    ([#ds[C0003]], [14], [annual], [33.50], [4.9], [6], [no]),
    ([#ds[C0005]], [6], [monthly], [53.63], [2.9], [0], [yes]),
    ([#ds[C0006]], [11], [annual], [31.90], [2.4], [0], [no]),
    ([New], [3], [monthly], [49.00], [0.5], [40], unknown),
  ),
  target: 6,
  highlight-rows: (5,),
)

#v(0.4em)

- Each *row* is a member: an *instance*. Each *column* is an *attribute*
- The last column is the *target*: what we want to predict for the new member

#tnote[From `datasets/churn`, the dataset we use all through the course
(1000 members, some columns left out here).]

== Many names for the same thing

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  definition(title: [Attributes $x$])[
    The columns used to predict. Also called #alert[features],
    #alert[predictors], #alert[input variables], #alert[independent] or
    #alert[explanatory variables].
  ],
  definition(title: [Target $y$])[
    The column to predict. Also called #alert[label], #alert[class],
    #alert[response], #alert[output] or #alert[dependent variable].
  ],
)

#v(0.4em)

- #alert[Instances] are also called #alert[examples], #alert[samples] or
  simply #alert[rows]
- Each field uses its own words: statisticians, computer scientists and
  scikit-learn do not always agree. They all mean the same

== Types of attributes, and of target

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  [
    *Attributes*
    - #alert[Numeric]: months enrolled, fee, visits per week
    - #alert[Categorical]: contract (monthly or annual), payment method
    - #alert[Ordinal]: categories with an order, like a plan that is basic,
      plus or premium
  ],
  [
    *The target decides the task*
    - Categorical: #alert[classification]
      - Two classes (cancels or stays): #alert[binary]
      - More than two (which plan): #alert[multi-class]
    - Numeric (the rent of a flat): #alert[regression]
  ],
)

== The feature space: classification

#grid(columns: (1fr, 1.15fr), gutter: 1.2em, align: horizon,
  [
    - With two attributes, each member is a *point* on a plane
    - With $d$ attributes, a point in a space of $d$ dimensions: we cannot
      draw it, but the maths are the same
    - *Classifying* is finding the *boundary* between the classes
  ],
  fig(image("/figures/out/knn_space_churn.svg", width: 100%),
    caption: [#ds[Overfit Gym]. Real data overlap: there is no clean boundary.]),
)

== The feature space: regression

#grid(columns: (1fr, 1.15fr), gutter: 1.2em, align: horizon,
  [
    - Now the target is a number: it goes on the vertical axis
    - *Regression* is finding a *function* that turns the attributes into
      the target
    - Here, rent grows with size, but flats of the same size do not all
      rent for the same
  ],
  fig(image("/figures/out/knn_space_rents.svg", width: 100%),
    caption: [Flats in #ds[Kernel Park], a district of #ds[Gradient Falls].]),
)

== One workflow, many models

#align(center, ml-workflow(highlight: "algorithm", algorithm: [KNN, trees, SVMs...]))

#v(0.6em)

- The workflow is always the same; what changes is *how the model is
  learnt* and *what it looks like*: rules, a tree, a formula...
- Today, the simplest of all: the *$k$ nearest neighbours* (KNN)

= KNN: k nearest neighbours
Tell me who your neighbours are, and I will tell you who you are.

== The idea

#example(title: [How an estate agent prices a flat])[
  She does not use a formula. She looks for *similar flats* (same area,
  similar size) that were rented recently, and goes for something around
  their price. In the trade they are called *comparables*.
]

#v(0.5em)

#keyidea[
  KNN predicts for a new instance from the *$k$ most similar* instances in
  the training data: their majority class, or the average of their target.
]

#small[One of the oldest methods in the field: described by Fix and Hodges in
1951, and studied in depth by Cover and Hart @cover1967nearest.]

== Training: just keep the data

#grid(columns: (1fr, 1fr), gutter: 1.4em, align: horizon,
  definition(title: [Lazy learner])[
    An algorithm that builds nothing during training: it *stores the
    training data* and does all the work when asked for a prediction.
  ],
  [
    - In KNN, the *model is the data*
    - Training is instant
    - Predicting is the costly part: the new instance is compared with
      every stored one
  ],
)

== Predicting, step by step

To predict for a new instance:

+ Compute its *distance* to every training instance
#pause
+ Keep the $k$ closest ones: its *neighbourhood*
#pause
+ *Classification*: predict the majority class among the $k$ neighbours.\
  *Regression*: predict the average of their targets
#pause

#v(0.8em)

#tnote[Everything depends on two choices: how many neighbours ($k$) and
what "close" means (the distance). The rest of the session is about both.]

== The vote can change with k

#grid(columns: (1fr, 1fr), gutter: 1.2em, align: horizon,
  [
    - $k = 3$: two triangles and one square. Prediction: *triangle*
    - $k = 5$: two triangles and three squares. Prediction: *square*

    #v(0.4em)

    #think[
      With two classes, why is $k$ usually odd? What could happen with
      three classes?
    ]
  ],
  fig(image("/figures/out/knn_vote.svg", width: 95%)),
)

== KNN for regression

#grid(columns: (1.1fr, 1fr), gutter: 1.4em, align: horizon,
  [
    A new flat of *80 m²* in #ds[Kernel Park]. Its 3 nearest neighbours by size:

    #data-table(
      ([Flat], [Size (m²)], [Rent (€)]),
      (
        ([#ds[F0026]], [80], [1 555]),
        ([#ds[F0171]], [80], [1 660]),
        ([#ds[F0374]], [80], [1 205]),
      ),
      target: 2,
    )
  ],
  [
    Prediction: the *average*

    $ (1555 + 1660 + 1205) / 3 approx 1473 " €" $

    #v(0.4em)

    #small[Same size, very different rents: #ds[F0374] is 3.3 km from the
    centre, the others under 2 km. Using more attributes would find better
    neighbours.]
  ],
)

== Choosing k: classification

#grid(columns: (1fr, 1.45fr), gutter: 1.2em, align: horizon,
  [
    - $k = 1$ follows *every* point, noise included
    - Larger $k$: smoother, less fooled by noise
    - Too large: local detail is lost

    #think[
      What does KNN predict if $k$ is the number of training instances?
    ]
  ],
  fig(image("/figures/out/knn_k1_vs_k15.svg", width: 100%),
    caption: [Two noisy classes, as is usual in real data.]),
)

#tnote[With $k$ = all the members, #ds[Overfit Gym] says "stays" to everybody
and is right 77.1% of the time: the share of members who stay.]

== Choosing k: regression

#fig(image("/figures/out/knn_regression_k.svg", width: 84%),
  caption: [Rent predicted from size alone in #ds[Kernel Park] (orange line).])

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  [- $k = 1$ copies every flat, even the two outliers at the top: it *memorises*],
  [- $k = 15$ follows the trend and ignores the outliers],
)

#tnote[$k$ is a *hyper-parameter*: a setting chosen before training. How to choose it properly comes in a later topic, 03.1.]

= Distances and scaling
What "close" means.

== The Euclidean distance

#grid(columns: (1fr, 1fr), gutter: 1.6em,
  [
    The straight-line distance between two instances:

    $ d(bold(x), bold(x)') = sqrt(sum_(j=1)^m (x_j - x'_j)^2) $

    Subtract attribute by attribute, square, add up, and take the square
    root.

    #small[*Example*: members N (12 months, 3.0 visits) and A (22 months,
    3.0 visits) are at $sqrt((12 - 22)^2 + (3.0 - 3.0)^2) = 10$.]
  ],
  [
    #notation(
      ($bold(x), bold(x)'$, [the two instances, e.g. two members]),
      ($x_j$, [value of attribute $j$ in $bold(x)$, e.g. months enrolled]),
      ($m$, [number of attributes]),
      ($sum_(j=1)^m$, [add up for $j = 1, 2, ..., m$: every attribute ($sum$: *capital sigma*, "sum of")]),
    )
    #v(0.3em)
    #small[*Categorical attributes*: count 0 if the values are equal and 1
    if not, or turn each category into a 0/1 column (*one-hot encoding*, a later topic, 03.2). scikit-learn uses the Euclidean distance by default.]
  ],
)

== Euclidean is not the only distance

#fig(image("/figures/out/knn_distances.svg", width: 74%))

#grid(columns: (1fr, 1fr, 1fr), gutter: 1em,
  small[*Manhattan*: add up the differences, like walking along the
  streets: $sum_j abs(x_j - x'_j)$, where $abs(dot)$ is the difference
  without its sign],
  small[*Chebyshev*: only the largest difference counts:
  $max_j abs(x_j - x'_j)$, the largest over all attributes $j$],
  small[*Minkowski*: one formula with a setting $p$ that gives Manhattan,
  Euclidean or Chebyshev. Next slides],
)

== Chebyshev distance

#grid(columns: (1.5fr, 1fr), gutter: 1.2em, align: horizon,
  [
    #definition[
      Only the *largest* difference counts:
      $d(bold(x), bold(x)') = max_j abs(x_j - x'_j)$, the largest
      difference over all attributes $j$.
    ]
    #example(title: [The king in chess])[
      It moves one square in any direction, diagonals too. To reach the
      blue square: max(3 columns, 2 rows) = *3 moves*. Manhattan says 5.
    ]
    #small[Also when the *worst* attribute decides: a part passes quality
    control only if *every* measure is within tolerance.]
  ],
  fig(image("/figures/out/knn_chebyshev.svg", width: 90%),
    caption: [Moves the king (K) needs to reach each square.]),
)

== Minkowski distance: one formula for all

#grid(columns: (1.1fr, 1fr), gutter: 1.6em, align: horizon,
  [
    $ d_p (bold(x), bold(x)') = (sum_(j=1)^m abs(x_j - x'_j)^p)^(1 slash p) $

    In words: raise each difference to the power $p$, add them up, and
    take the $p$-th root.

    - $p = 1$: plain sum of the differences, *Manhattan*
    - $p = 2$: squares and square root, *Euclidean*
    - $p$ very large: the largest difference swamps all the others,
      *Chebyshev*
  ],
  notation(
    ($p$, [a number *we choose*, 1 or more. Not a probability: just the
      power used]),
    ($abs(x_j - x'_j)$, [difference in attribute $j$, without its sign]),
    ($(dots)^(1 slash p)$, [$p$-th root: square root if $p = 2$, cube root if
      $p = 3$...]),
    ($m$, [number of attributes]),
  ),
)

== Minkowski distance: what p changes

#grid(columns: (1.2fr, 1fr), gutter: 1.2em, align: horizon,
  [
    Two members who differ by *3* in one attribute and by *4* in another:

    #data-table(
      ([$p$], [Name], [Distance]),
      (
        ([1], [Manhattan], [$3 + 4 = 7$]),
        ([2], [Euclidean], [$sqrt(3^2 + 4^2) = 5$]),
        ([3], [], [$root(3, 3^3 + 4^3) approx 4.50$]),
        ([$infinity$], [Chebyshev], [$max(3, 4) = 4$]),
      ),
    )

    #small[The larger $p$, the more the *largest difference* decides.
    scikit-learn uses Minkowski with $p = 2$ by default: `p=1` gives
    Manhattan.]
  ],
  fig(image("/figures/out/knn_minkowski.svg", width: 90%),
    caption: [Points at distance 1 from the centre, for several values of $p$.]),
)

== Distances between words

#grid(columns: (1fr, 1fr), gutter: 1.6em,
  [
    *Hamming*: positions with a different letter (same length)

    #align(center, text(font: font-mono)[k a #alert[r] #alert[o] #alert[l] i n\ k a #alert[t] #alert[h] #alert[r] i n])

    Distance *3*
  ],
  [
    *Edit distance* (Levenshtein): fewest insertions, deletions or
    substitutions
    #pause
    + #text(font: font-mono)[#alert[k]itten] becomes #text(font: font-mono)[#alert[s]itten]
    #pause
    + #text(font: font-mono)[sitt#alert[e]n] becomes #text(font: font-mono)[sitt#alert[i]n]
    #pause
    + #text(font: font-mono)[sittin] becomes #text(font: font-mono)[sittin#alert[g]]
    #pause
    Distance *3*
  ],
)

== Edit distance (Levenshtein)

#let edit-view(top, bottom, ops) = {
  let cell(c, changed) = box(
    width: 1.35em, height: 1.5em, radius: 2pt,
    fill: if changed { accent } else if c == "" { none } else { uc3m-blue-tint },
    stroke: if c == "" { (dash: "dashed", paint: ink-faint) } else { none },
    align(center + horizon, text(font: font-mono, weight: "bold",
      fill: if changed { white } else { uc3m-blue }, c)),
  )
  set text(size: 0.9em)
  grid(columns: top.len(), column-gutter: 2pt, row-gutter: 3pt,
    ..top.zip(ops).map(((c, o)) => cell(c, o != "" and c != "")),
    ..bottom.zip(ops).map(((c, o)) => cell(c, o != "")),
    ..ops.map(o => align(center, text(size: 0.75em, weight: "bold", fill: accent, o))),
  )
}

#definition[
  The *fewest changes*, one character at a time, to turn one word into
  another. A change is a *substitution* (S), a *deletion* (D) or an
  *insertion* (I).
]

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  [
    #edit-view(
      ("G", "o", "n", "z", "a", "l", "e", "s"),
      ("G", "o", "n", "z", "á", "l", "e", "z"),
      ("", "", "", "", "S", "", "", "S"),
    )
    #small[Two substitutions: distance *2*]
  ],
  [
    #edit-view(
      ("J", "o", "", "n", " ", "S", "m", "i", "t", "h"),
      ("J", "o", "h", "n", " ", "S", "m", "i", "t", "h"),
      ("", "", "I", "", "", "", "", "", "", ""),
    )
    #small[One insertion: distance *1*]
  ],
)

#tnote[Used to find *duplicate customers* typed twice, for *"Did you
mean...?"* in a search box, for product searches that survive typos, and to
compare DNA sequences.]

== Which distance for which data

#set text(size: 0.86em)
#table(
  columns: (auto, 0.75fr, 1.6fr),
  align: (left, left, left),
  stroke: (_, y) => (bottom: if y > 0 { 0.5pt + rule }),
  fill: (_, y) => if y == 0 { uc3m-blue },
  inset: (x: 0.6em, y: 0.42em),
  table.header(..([Distance], [Measures], [Useful for]).map(h => text(fill: white, weight: "semibold", h))),
  [*Euclidean*], [Straight line], [Numeric attributes, once scaled (the default)],
  [*Manhattan*], [Sum of the differences], [Many attributes; one big difference weighs less],
  [*Chebyshev*], [The largest difference], [When the worst attribute decides, e.g. a tolerance],
  [*Cosine*], [The angle, not the size], [Texts and ratings: what a customer likes, not how much],
  [*Hamming*], [Positions that differ], [Categorical attributes, codes of the same length],
  [*Edit* (Levenshtein)], [Changes to turn one word into another], [Names and words with typos],
)

#tnote[In scikit-learn: `KNeighborsClassifier(metric="manhattan")`, or `p=1`
with the default Minkowski distance.]

== Why scaling matters

Which member is more similar to *N*?

#data-table(
  ([Member], [Months enrolled], [Visits/week], [Raw distance to N], [Scaled distance to N]),
  (
    ([N], [12], [3.0], [], []),
    ([A], [22], [3.0], [10.0], [0.77]),
    ([B], [12], [0.0], [*3.0*], [2.38]),
  ),
  highlight-rows: (0,),
)

#v(0.4em)

- *Raw*: B looks closer, yet B never goes to the gym. 10 months enrolled
  weigh more than 3 visits a week only because the numbers are larger
- *Scaled* (each attribute divided by its *standard deviation*, the typical
  distance of a value from the mean: 13.0 months and 1.26 visits): A is the closest, as it should be

== Scaling: two common ways

#grid(columns: (1fr, 1fr), gutter: 1.6em, align: horizon,
  [
    *Min-max*: every attribute between 0 and 1

    $ x'_j = (x_j - min(x_j)) / (max(x_j) - min(x_j)) $

    *Standardisation*: mean 0, standard deviation 1

    $ x'_j = (x_j - macron(x)_j) / sigma_j $
  ],
  notation(
    ($x_j$, [value of attribute $j$, e.g. 12 months enrolled]),
    ($x'_j$, [the same value, scaled]),
    ($min(x_j), max(x_j)$, [smallest and largest value of attribute $j$]),
    ($macron(x)_j$, [mean of attribute $j$]),
    ($sigma_j$, [*sigma*: standard deviation of attribute $j$, how spread out it is]),
  ),
)

== Scaling pays off

#grid(columns: (1fr, 1fr), gutter: 1em, align: center,
  big-number([78.9%], [#ds[Overfit Gym], \ KNN without scaling]),
  big-number([81.5%], [the same, \ standardised], color: accent),
)

#v(0.4em)

#align(center, small[Accuracy (share of members whose churn is predicted right) with
$k = 15$, measured with cross-validation: how, in topic 02.2.])

#v(0.6em)

#pitfall[Compute min, max, mean and standard deviation on the *training*
data only, and apply them as they are to new data. Why, in a later topic, 03.2.]

== Weighting the neighbours

#grid(columns: (1fr, 1fr), gutter: 1.2em, align: horizon,
  [
    Closer neighbours can count more: each one weighs $1 slash d$, where
    $d$ is its distance to the new instance.

    - *Uniform* (the default): two triangles against one square.
      Prediction: *triangle*
    - *By distance*: square $1.00$, triangles $0.40 + 0.33 = 0.73$.
      Prediction: *square*

    #small[In scikit-learn: `weights="distance"`. For regression, it is a
    weighted average of the neighbours' targets.]
  ],
  fig(image("/figures/out/knn_weighted.svg", width: 72%),
    caption: [Line width shows how much each neighbour weighs.]),
)

== Limitations of KNN

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  [
    - *Sensitive to noise*\
      #small[Use a larger $k$]
    - *Slow to predict*: one distance to every stored instance\
      #small[Search structures such as ball trees speed it up]
  ],
  [
    - *Needs all the data in memory*\
      #small[Keep only the useful instances]
    - *Confused by irrelevant attributes*: they add distance that means
      nothing\
      #small[Select the attributes first (a later topic, 05.1)]
  ],
)

== KNN in scikit-learn

#grid(columns: (1.5fr, 1fr), gutter: 1em,
  ```python
  import pandas as pd
  from sklearn.neighbors import KNeighborsClassifier
  from sklearn.pipeline import make_pipeline
  from sklearn.preprocessing import StandardScaler

  gym = pd.read_csv("churn.csv")
  cols = ["tenure_months", "visits_per_week",
          "days_since_last_visit", "complaints_3m"]
  X, y = gym[cols], gym["churn"]

  # Scale, then KNN with k = 15
  knn = make_pipeline(StandardScaler(),
                      KNeighborsClassifier(n_neighbors=15))
  knn.fit(X, y)

  new = pd.DataFrame([[3, 0.5, 40, 2]], columns=cols)
  print(knn.predict(new), knn.predict_proba(new))
  ```,
  [
    #code-file("output", ```text
    ['yes'] [[0.13 0.87]]
    ```)
    #v(0.5em)
    #small[`predict_proba`: probability of "no" and of "yes". A member
    of 3 months who goes half a day a week, has not been
    for 40 days and complained twice: 13 of the 15 neighbours cancelled.]

    #v(0.4em)
    #small[For rents, the same with `KNeighborsRegressor`.]
  ],
)

#focus-slide[
  KNN gets 81.5% right. \
  How do we know it will do as well with new members? \
  #text(size: 0.7em)[Next: *model evaluation* (topic 02.2)]
]

== Summary

#takeaways(
  [Instances are rows, attributes are columns, and the *target* is the column to predict: a category in classification, a number in regression.],
  [KNN predicts from the $k$ most similar training instances: majority class or average. The *model is the data*.],
  [Small $k$ memorises noise and large $k$ loses detail; and *without scaling*, the attributes with the largest numbers decide.],
)

== References

#references(bibliography("/references/mlfbdm.bib", title: none, style: "ieee"))

#closing-slide(
  name: [Lisardo Prieto González],
  email: "lpgonzal@inf.uc3m.es",
  photo: "/assets/people/lpgonzal.jpg",
)[Machine Learning for Business Decision Making]
