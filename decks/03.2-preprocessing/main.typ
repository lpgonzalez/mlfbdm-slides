// SPDX-FileCopyrightText: 2026 Lisardo Prieto González
// SPDX-FileCopyrightText: Ricardo Aler Mur (original course slides this work derives from)
// SPDX-License-Identifier: CC-BY-NC-SA-4.0
//
// 03.2 Preprocessing and pipelines. Rebuilt from the 2025 slides
// "Methodology: Preprocessing (pipelines)", with the course datasets. The
// resampling and feature selection material of those slides lives in 05.1
// and 05.3. Every number comes from running the code shown.

#import "/template/theme/uc3m-slides.typ": *
#import "/decks/course.typ": course-roadmap, course-workflow, cover-author, cover-institution

#show: uc3m-theme.with(
  short-title: [Preprocessing and pipelines],
  keywords: ("preprocessing", "scaling", "missing values", "imputation", "categorical encoding", "one-hot encoding", "target encoding", "information leakage", "pipelines", "ColumnTransformer"),
  config-info(
    title: [Preprocessing and pipelines],
    subtitle: [Preparing the data without peeking at the test],
    author: cover-author,
    institution: cover-institution,
  ),
)

// A box of the diagrams below.
#let step(body, fill: uc3m-blue-tint, ink: uc3m-blue) = block(fill: fill, radius: 4pt,
  inset: (x: 0.7em, y: 0.5em), text(size: size.sm, weight: "semibold", fill: ink, body))
#let test-step = step.with(fill: accent, ink: white)
#let think-step = step.with(fill: sem.think.tint, ink: sem.think.main)

#title-slide()

== Where we are

#course-roadmap(2)

= Preprocessing
Transforming the data matrix before learning.

== What preprocessing is

Everything we do to the *data matrix* before training:

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  definition(title: [On the instances (rows)])[
    - Removing *outliers* (values far from all the others) and *noisy*
      instances
    - *Resampling* to balance the classes (SMOTE): a later topic, 05.3
  ],
  definition(title: [On the attributes (columns)])[
    - *Scaling*
    - Filling in *missing values*
    - *Encoding* categories as numbers
    - *Selecting* or *transforming* attributes: later topics, 05.1 and 05.2
    - *Feature engineering*
  ],
)

#tnote[Feature engineering: new attributes from domain knowledge, e.g. wind
speed $sqrt(u^2 + v^2)$ from its east ($u$) and north ($v$) components. No
library does it for you.]

== #ds[Overfit Gym], as it comes

#data-table(
  ([`customer_id`], [`age`], [`tenure_months`], [`contract`], [`monthly_fee`], [`payment`], [...], [`signup_weekday`], [`churn`]),
  (
    ([#ds[C0001]], [33], [8], [annual], [30.90], [card], [...], [Wed], [yes]),
    ([#ds[C0002]], [34], [15], [monthly], [47.92], [card], [...], [Fri], [no]),
    ([#ds[C0017]], [*(empty)*], [16], [monthly], [43.44], [card], [...], [Thu], [no]),
  ),
)

#v(0.4em)

- *Very different scales*: euros, months, days, visits
- *Missing values*: `age` is empty for 52 of the 1000 members
- *Categorical* attributes: `contract`, `payment`, `signup_weekday`
- An *identifier*, `customer_id`, that must stay out of the model

#small[So far we used only the five numeric attributes with no gaps. Today,
all of them.]

= Scaling
A reminder, and what outliers do to it.

== Three ways to scale

Two from topic 02.1, and a third for attributes with outliers. On
`days_since_last_visit` (0 to 107 days, half the members at 6 or fewer):

#data-table(
  ([Scaler], [What it does], [Result here], [Negatives?], [Outliers]),
  (
    ([*Min-max*], [Minus the minimum, over the range], [0 to 1], [No], [Squeeze the rest]),
    ([*Standardisation*], [Minus the mean, over the standard deviation], [$-0.87$ to 8.89], [Yes, 66%], [Pull mean and deviation]),
    ([*Robust*], [Minus the median, over the middle half's width], [$-0.60$ to 10.1], [Yes, 46%], [Barely move it]),
  ),
  prose: true,
)

#tnote[Negative values do not bother KNN, SVMs or trees. They matter only for
the few methods that need values of 0 or more, such as the chi-square filter
(a later topic, 05.1).]

== Robust scaling, in detail

#grid(columns: (1fr, 1fr), gutter: 1.6em, align: horizon,
  [
    *Robust scaling*: the median goes to 0, and the middle half of the
    members spans a width of 1

    $ x'_j = (x_j - "median"(x_j)) / (Q_3(x_j) - Q_1(x_j)) $

    #small[On `days_since_last_visit`: median 6, $Q_1 = 3$, $Q_3 = 13$. A
    member at 25 days becomes $(25 - 6) / 10 = 1.9$.]
  ],
  notation(
    ($x_j$, [value of attribute $j$, e.g. 25 days since the last visit]),
    ($x'_j$, [the same value, scaled]),
    ($"median"(x_j)$, [the middle value: half the members are below it]),
    ($Q_1(x_j), Q_3(x_j)$, [quartiles: a quarter of the members below $Q_1$, three quarters below $Q_3$]),
    ($Q_3 - Q_1$, [interquartile range (IQR): the width of the middle half]),
  ),
)

== Outliers squash min-max scaling

#fig(image("/figures/out/prep_scalers.svg", width: 72%),
  caption: [Days since the last visit, #ds[Overfit Gym]. Box: the middle half of the members. Most came a few days ago; a few, months ago (up to 107 days).])

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  [- *Min-max*: the extreme members fix the range, and half the members
    end up squeezed between 0.03 and 0.12],
  [- KNN, $k = 15$, with cross-validation: min-max *79.7%*,
    standardisation *81.5%*, robust *81.8%*],
)

== Which models need scaling?

#data-table(prose: true,
  ([Model], [Needs scaling?], [Why]),
  (
    ([KNN, SVM\*, neural networks], [*Yes*], [They use distances or add up attributes: the largest numbers dominate]),
    ([Decision trees, random forests\*, boosting\*], [No], [Each question looks at one attribute at a time: "is it above 82.5?" works on any scale]),
  ),
)

#v(0.6em)

#keyidea[When unsure, scale: it never hurts a tree, and it can save a KNN.]

#tnote[\* Models of block 4, later in the course: SVMs (topic 04.1), random forests
(topic 04.2) and boosting (topic 04.3).]

= Missing values
What to do when the data have gaps.

== Missing values break most models

#{
set text(size: 0.86em)
```python
knn.fit(X_with_age, y)
```
}

#code-file("output", ```text
ValueError: Input X contains NaN.
KNeighborsClassifier does not accept missing values encoded as NaN natively.
```)

#v(0.4em)

- KNN, SVM and most models in scikit-learn *refuse* data with gaps (`NaN`,
  "not a number", is how they are stored)
- Decision trees in scikit-learn accept them (since version 1.3)
- First question: *why* is the value missing? Members who did not want to
  say their age? A form that changed? A sensor that broke?

#tnote[If the gap itself means something (for example, "income above
10 000 € left blank"), the gap is information: keep it.]

== The simple options: deleting

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  [
    *Delete the rows* with gaps

    #small[Keeps `age`, but loses 52 members (5%), and any new member with
    no age cannot be predicted.]

    #big-number([79.9%], [KNN, 948 members])
  ],
  [
    *Delete the column* with gaps

    #small[Keeps every member, but throws away `age`. Reasonable when a
    column is mostly empty.]

    #big-number([81.5%], [KNN, without `age`], color: accent)
  ],
)

#v(0.4em)

#small[Both throw information away. With a few gaps in many rows or many
columns, we can lose most of the data. The alternative: *fill the gaps in*.]

== Imputation: filling the gaps in

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  definition(title: [Univariate: one value per attribute])[
    - The *mean* or the *median* (numeric)
    - The *most frequent* value (categorical)
    - Optionally, a new 0/1 column "was missing", so that the gap itself
      is not lost
  ],
  definition(title: [Multivariate: predict each gap])[
    - A model guesses the missing value from the *other attributes* of
      that same instance
    - More work, better guesses when the attributes are related. In a few
      slides
  ],
)

#v(0.4em)

#small[In scikit-learn: `SimpleImputer(strategy="median", add_indicator=True)`
(univariate) and `IterativeImputer` (multivariate).]

== Imputation on #ds[Overfit Gym]

#grid(columns: (1fr, 1fr), gutter: 1.6em, align: horizon,
  data-table(
    ([Filling `age` with], [KNN, $k = 15$]),
    (
      ([The mean (36.0 years)], [81.0%]),
      ([The median (36 years)], [81.1%]),
      ([The median + "was missing"], [81.0%]),
      ([A model (multivariate)], [81.0%]),
      ([(Deleting the column)], [81.5%]),
    ),
  ),
  [
    - Here *it hardly matters*: `age` has almost nothing to do with churn,
      and the gaps are random (19% of churn among members with no age,
      23% among the rest)
    - With an attribute that matters and many gaps, the choice does
      matter
    - The median is a safe default: outliers do not move it
  ],
)

== Multivariate imputation: how it works

A *helper model* fills in the gaps: the attribute with gaps becomes, for a
moment, the *target*.

#align(center, diagram(
  spacing: (1.6em, 0.6em),
  edge-stroke: 1pt + uc3m-blue-mid,
  node((0, 0), step[Flats *with* `size_m2`], name: <k>),
  node((1, 0), think-step[Train helper model \ `size_m2` from `rooms`, `distance`...], name: <f>),
  node((0, 1), step[Flats *without* `size_m2`], name: <u>),
  node((1, 1), think-step[Helper model predicts \ their `size_m2`], name: <p>),
  node((2, 1), step[Gaps filled in], name: <g>),
  edge(<k>, <f>, "-|>"), edge(<f>, <p>, "-|>", label: text(size: size.xs)[same model], label-side: left),
  edge(<u>, <p>, "-|>"), edge(<p>, <g>, "-|>"),
))

#v(0.4em)

- Uses *all the other attributes* by default (`n_nearest_features`: only
  the most related). *Never the target*: a new flat has no rent yet
- It only *repairs the data*; the final model comes after

== When the other attributes have gaps too

The helper for `size_m2` needs `rooms`... but `rooms` may be missing too.
`IterativeImputer` goes in *rounds*:

#align(center, diagram(
  spacing: (1.4em, 0.6em),
  edge-stroke: 1pt + uc3m-blue-mid,
  node((0, 0), step[1\. Start: the mean \ in every gap], name: <a>),
  node((1, 0), think-step[2\. Re-predict the gaps \ of `size_m2` from the rest], name: <b>),
  node((2, 0), think-step[3\. Re-predict the gaps \ of `rooms` from the rest], name: <c>),
  node((2, 1), step[4\. Values stopped changing? \ Yes: done. No: back to 2], name: <d>),
  edge(<a>, <b>, "-|>"), edge(<b>, <c>, "-|>"), edge(<c>, <d>, "-|>"),
  edge(<d>, (1, 1), <b>, "-|>"),
))

#grid(columns: (1.1fr, 1fr), gutter: 1.4em, align: horizon,
  data-table(
    ([#ds[Gradient Falls], flats with...], [Median], [Rounds]),
    (
      ([only `size_m2` missing], [17.7 m²], [*12.0 m²*]),
      ([`size_m2` *and* `rooms` missing], [25.5 m²], [24.5 m²]),
    ),
  ),
  small[20% of the sizes and 20% of the rooms hidden; average error of the
  filled sizes. With its best clue missing too, the helper can do little.
  It converged in 3 rounds (at most 10 by default).],
)

== Multivariate imputation: an example

#ds[Gradient Falls], with the size *hidden for 20% of the flats* (177 of 800).
How well is each gap filled in?

#grid(columns: (1.2fr, 1fr), gutter: 1.4em, align: horizon,
  data-table(
    ([Flat], [Rooms], [True size], [Median], [Helper model]),
    (
      ([#ds[F0050]], [1], [46 m²], [76 m²], [35 m²]),
      ([#ds[F0036]], [4], [86 m²], [76 m²], [100 m²]),
      ([#ds[F0060]], [5], [131 m²], [76 m²], [117 m²]),
      ([#ds[F0099]], [6], [204 m²], [76 m²], [139 m²]),
      ([*Average error*], [], [], [19.4 m²], [*12.5 m²*]),
    ),
    highlight-rows: (4,),
  ),
  [
    - The median gives *every* flat 76 m²; the helper model follows the
      rooms (size and rooms are strongly related)
    - Not perfect: it learns a straight line, and the large flats are
      larger than the line says
    - Rent MAE with KNN: 185 € (median), *182 €* (helper model), 159 €
      with no gaps: a better repair helps, but nothing replaces the real
      value
  ],
)

= Categorical attributes
Turning words into numbers.

== Integer encoding

Most models in scikit-learn only accept numbers. The simplest way: give
each category an *integer*, for example in order of appearance.

#data-table(
  ([`signup_weekday`], [Wed], [Fri], [Sat], [Sun], [Tue], [Thu], [Mon]),
  (
    ([Code], [0], [1], [2], [3], [4], [5], [6]),
  ),
)

#v(0.3em)

- Also called *label encoding*. One column, any number of categories
- But the numbers *invent an order and distances*: for KNN, Wednesday (0)
  is closer to Friday (1) than to Thursday (5). Another order
  (alphabetical, say) gives other distances and another model
- Trees cope better: several questions can isolate any category

#small[`pd.factorize` (order of appearance), `OrdinalEncoder`
(alphabetical). `LabelEncoder` is meant for the target $y$, not for the
attributes.]

== One-hot encoding

*One-hot encoding*: one 0/1 column per category. No invented order.

#grid(columns: (1fr, 1.6fr), gutter: 1.6em, align: horizon,
  data-table(
    ([Member], [`contract`]),
    (
      ([#ds[C0001]], [annual]),
      ([#ds[C0002]], [monthly]),
      ([#ds[C0003]], [annual]),
    ),
  ),
  data-table(
    ([Member], [`contract_annual`], [`contract_monthly`]),
    (
      ([#ds[C0001]], [1], [0]),
      ([#ds[C0002]], [0], [1]),
      ([#ds[C0003]], [1], [0]),
    ),
  ),
)

#v(0.4em)

- Also called *dummy variables*. `OneHotEncoder` in scikit-learn
- No category is "bigger" than another: right for categories with no order
- Problem: an attribute with 200 categories (towns, products) becomes 200
  columns

== Ordinal encoding

When the categories *do* have an order, the integers should follow it:
*cold* 0, *warm* 1, *hot* 2, *very hot* 3.

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  [
    *Good* for sizes S, M, L; education levels; ratings; temperatures.
    One column, and the distances make sense: "hot" is between "warm" and
    "very hot"

  ],
  [
    *Give the order explicitly*:

    `OrdinalEncoder(categories=[["S", "M", "L"]])`

    #small[By default it is alphabetical ("L", "M", "S"): back to an
    invented order.]
  ],
)

#v(0.4em)

#keyidea[Integer and ordinal encoding are the same operation. The
difference: whether the order comes from the *data* or from *chance*.]

== Cyclical attributes

Days of the week, months, hours: the order is real, but it *wraps around*.
With Monday 0 and Sunday 6, two consecutive days end up as far apart as
possible.

#fig(image("/figures/out/prep_cyclical.svg", width: 74%),
  caption: [Green: Monday to Tuesday. Orange: Sunday to Monday. On the circle, both are equally short.])

== Cyclical encoding: sine and cosine

#grid(columns: (1fr, 1fr), gutter: 1.4em, align: horizon,
  [
    Place each value on a circle, with *two* columns:

    $ x_"sin" = sin(2 pi v / P), quad x_"cos" = cos(2 pi v / P) $

    #small[Two, because one is not enough: with months (January 0), March
    and May have exactly the same sine; the cosine tells them apart.]
  ],
  notation(
    ($v$, [the value: day 0 to 6, month 0 to 11, hour 0 to 23]),
    ($P$, [the period: 7 days, 12 months, 24 hours]),
    ($x_"sin", x_"cos"$, [the two new columns, replacing $v$]),
    ($2 pi$, [a full turn, in radians ($pi$: *pi*, 3.14159...)]),
  ),
)

#v(0.3em)

- December and January become neighbours, *whatever the year*: the circle
  keeps the season, not the year. For a trend, add another column (the
  year, months since opening)
- With few values, *one-hot* also works. The circle pays off with many:
  hours, minutes, wind direction

== Target encoding

Replace each category by the *average of the target* in that category: in
#ds[Gradient Falls], each district by its average rent.

#grid(columns: (1fr, 1fr), gutter: 1.4em, align: horizon,
  [
    With few instances that average is unreliable, so it is pulled towards
    the overall average @micci-barreca2001preprocessing:

    $ "enc"(c) = (n_c dot macron(y)_c + m dot macron(y)) / (n_c + m) $
  ],
  notation(
    ($c$, [a category, e.g. the district #ds[Old Town]]),
    ($n_c$, [instances in category $c$: 137 flats]),
    ($macron(y)_c$, [average target in $c$: 1636 € rent]),
    ($macron(y)$, [average target in all the training data: 1149 €]),
    ($m$, [smoothing: how many instances the overall average is worth]),
  ),
)

#v(0.3em)

#small[With $m = 10$: #ds[Old Town] becomes *1603 €*, close to its own average.
A district with only 2 flats at 2000 € would become *1291 €*, close to the
overall one. For classification, $macron(y)_c$ is the share of class 1.]

== Target encoding uses the target

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  [
    - One column, however many categories: good for *many categories*
    - But the encoding is computed *with the target*: done carelessly, it
      leaks the answer into the attributes
  ],
  [
    - `TargetEncoder` in scikit-learn (since 1.3) *protects itself*: when
      training, each instance is encoded with averages from the other
      folds (*cross fitting*)
    - It chooses $m$ by itself (`smooth="auto"`)
  ],
)

#v(0.4em)

#pitfall[With a target made of whole numbers (rents in euros), give
`target_type="continuous"`. Otherwise it takes each rent for a class and
creates hundreds of columns.]

== Encoding on #ds[Gradient Falls]

Suppose the listing *hides the distance to the centre*: then `district` is
our only clue about location. KNN regression ($k = 10$), MAE with 5-fold
cross-validation:

#grid(columns: (1fr, 1fr), gutter: 1.6em, align: horizon,
  data-table(
    ([`district`], [MAE]),
    (
      ([Left out], [210 €]),
      ([Integer, alphabetical], [178 €]),
      ([Integer, order of appearance], [172 €]),
      ([One-hot (5 columns)], [173 €]),
      ([Target encoding], [*171 €*]),
    ),
  ),
  [
    - Any encoding helps: the district says a lot about the rent
    - The two integer encodings differ only in an *arbitrary* order, and
      give different results: luck
    - *With* the distance, the district adds nothing (159 € without it,
      168 € with one-hot, even worse): they carry the same information. Choosing
      attributes is a later topic, 05.1
  ],
)

== Other encoders

#data-table(prose: true,
  ([Encoder], [Each category becomes], [Useful when]),
  (
    ([*Frequency* (count)], [how often it appears: #ds[Sigmoid Hills] 0.25, #ds[Bias Bay] 0.14], [frequency itself means something (popular products)]),
    ([*Binary*], [its integer code written in 0/1 digits: 5 categories, 3 columns], [many categories, fewer columns than one-hot]),
    ([*Hashing*], [a fixed number of columns, by a formula (hash)], [huge or changing lists: words, product codes]),
  ),
)

#v(0.4em)

- Frequency on #ds[Gradient Falls]: 192 €, worse than any other. How common a
  district is says little about its rents, and two districts with the
  same count would get the same number
- Many more in the `category_encoders` library, all with `fit` and
  `transform`: they fit in a pipeline

= Information leakage
Preprocessing that peeks at the test.

== The trap: preprocessing before splitting

This looks like the natural order of things. It is one of the most common
mistakes in machine learning:

#align(center, diagram(
  spacing: (1.4em, 0.5em),
  edge-stroke: 1pt + uc3m-blue-mid,
  node((0, 0.5), step[All the data], name: <d>),
  node((1, 0.5), test-step[1\. Preprocess \ (scale, impute, select...)], name: <p>),
  node((2, 0), step[2\. Split: training], name: <tr>),
  node((2, 1), step[2\. Split: test], name: <te>),
  node((3, 0), step[3\. Model], name: <m>),
  node((3, 1), test-step[4\. Evaluation: \ too optimistic], name: <e>),
  edge(<d>, <p>, "-|>"), edge(<p>, <tr>, "-|>"), edge(<p>, <te>, "-|>"),
  edge(<tr>, <m>, "-|>"), edge(<m>, <e>, "-|>"), edge(<te>, <e>, "-|>"),
))

#pitfall(title: [The trap])[
  In step 1 the preprocessing *already sees the test data* (their mean,
  their range, even their target), and that ends up inside the model: the
  test is no longer new. This is *information leakage*
  @kaufman2012leakage.
]

== A dramatic example

100 members (50 cancelled, 50 stayed) and *5000 columns of random numbers*:
nothing to predict. Keep the 10 columns most related to churn, then KNN
with 5-fold cross-validation:

#grid(columns: (1fr, 1fr), gutter: 1em, align: center,
  big-number([77%], [Selecting the columns \ with *all* the data], color: accent),
  big-number([49%], [Selecting them inside \ each training fold]),
)

#v(0.4em)

#small[With 5000 random columns, some look related to churn *by chance*,
test members included. Selecting before splitting picks exactly those: the
model looks good on a test it has already seen. Inside the folds, we get
the truth: 49%, a coin toss. A classic mistake in genetics
@ambroise2002selection.]

== The right way: preprocessing is part of training

#align(center, diagram(
  spacing: (1.4em, 1.4em),
  edge-stroke: 1pt + uc3m-blue-mid,
  node((0, 0.5), step[All the data], name: <d>),
  node((1, 0), step[Training], name: <tr>),
  node((1, 1), step[Test], name: <te>),
  node((2, 0), step[Preprocess], name: <p>),
  node((3, 0), step[Train], name: <t>),
  node((4, 0), step[Model], name: <m>),
  node((4, 1), test-step[Evaluation], name: <e>),
  edge(<d>, <tr>, "-|>"), edge(<d>, <te>, "-|>"), edge(<tr>, <p>, "-|>"),
  edge(<p>, <t>, "-|>"), edge(<t>, <m>, "-|>"),
  edge(<m>, <e>, "-|>"), edge(<te>, <e>, "-|>"),
  node(enclose: (<p>, <t>), stroke: (paint: accent, dash: "dashed", thickness: 1pt),
    corner-radius: 6pt, inset: 0.6em),
))

#v(0.4em)

- Split *first*; preprocessing and training together are the learning
  method (the dashed box), as tuning was in topic 03.1
- The test only sees the finished model

== What preprocessing learns

What preprocessing *learns* from the training data is kept in the model and
reused, unchanged, on the test and on new data:

#data-table(prose: true,
  ([Step], [Learns from training], [Applies to new data]),
  (
    ([Scaling], [mean and standard deviation (or min, max)], [the same formula with those values]),
    ([Imputation], [the median of `age`: 36], [fills gaps with 36]),
    ([Encoding], [the list of categories, their averages], [the same columns, the same averages]),
    ([Selection], [which columns to keep], [keeps those columns]),
  ),
)

#v(0.4em)

#small[A new member with no age gets 36, the median of the *training*
members, not of whatever data arrive later.]

== How much does each leak cost?

#data-table(prose: true,
  ([Kind of step], [Examples], [Risk if done before splitting]),
  (
    ([Learns nothing from the data], [Drop `customer_id`, drop constant columns, fix typos], [None: can be done on all the data]),
    ([Learns from the attributes], [Scaling, imputation, one-hot], [*Mild*: the test attributes are seen, not their target]),
    ([Learns from the *target*], [Feature selection, target encoding, resampling (SMOTE)], [*Severe*: the test answers leak into the model]),
  ),
)

#v(0.4em)

#small[#ds[Overfit Gym], scaling before splitting: 80.6%; inside the folds: 81.5%.
No visible gain from leaking here, but nothing guarantees it. Easiest rule:
*everything inside*, and there is nothing to think about.]

= Pipelines in scikit-learn
Preprocessing and model as one object.

== Transformers and models

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  definition(title: [Transformer (preprocessing)])[
    - `fit(X)`: learns from the training data (means, categories...)
    - `transform(X)`: applies what it learnt to any data
  ],
  definition(title: [Model (classifier or regressor)])[
    - `fit(X, y)`: learns from the training data
    - `predict(X)`: predicts for any data
  ],
)

#v(0.4em)

#align(center, diagram(
  spacing: (1.4em, 1em),
  edge-stroke: 1pt + uc3m-blue-mid,
  node((0, 0), step[Data], name: <d>),
  node((1, 0), think-step[Transformer], name: <t1>),
  node((2, 0), think-step[Transformer], name: <t2>),
  node((3, 0), step[Model], name: <m>),
  node((4, 0), test-step[Predictions], name: <p>),
  edge(<d>, <t1>, "-|>"), edge(<t1>, <t2>, "-|>"), edge(<t2>, <m>, "-|>"),
  edge(<m>, <p>, "-|>"),
  node(enclose: (<t1>, <t2>, <m>), stroke: (paint: accent, dash: "dashed", thickness: 1pt),
    corner-radius: 6pt, inset: 0.6em),
))

#align(center, small[A *pipeline*: transformers followed by a model *is* a model, with
`fit` and `predict`.])

== A first pipeline

#{
set text(size: 0.86em)
```python
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
...
cols = ["age", "tenure_months", "monthly_fee", "visits_per_week",
        "days_since_last_visit", "complaints_3m"]
knn = make_pipeline(SimpleImputer(strategy="median"),
                    StandardScaler(), KNeighborsClassifier(15))
scores = cross_val_score(knn, gym[cols], y, cv=cv)
print(f"{scores.mean():.3f}")
```
}

#grid(columns: (1fr, 1fr), gutter: 1.2em,
  [
    #code-file("output", ```text
    0.811
    ```)
  ],
  [
    #small[In each fold, `fit` computes the median and the scaling with the
    training part only; `predict` reuses them on the test part. No
    leakage, and no extra code.]
  ],
)

== Different columns, different steps

#align(center, diagram(
  spacing: (1.4em, 0.8em),
  edge-stroke: 1pt + uc3m-blue-mid,
  node((0, 1), step[Members], name: <d>),
  node((1, 0), think-step[Numeric: impute + scale], name: <n>),
  node((1, 1), think-step[Categorical: one-hot], name: <c>),
  node((1, 2), step(fill: rule, ink: ink-muted)[`customer_id`: dropped], name: <i>),
  node((2, 1), step[Joined \ 17 columns], name: <j>),
  node((3, 1), step[KNN], name: <m>),
  edge(<d>, <n>, "-|>"), edge(<d>, <c>, "-|>"), edge(<d>, <i>, "-|>"),
  edge(<n>, <j>, "-|>"), edge(<c>, <j>, "-|>"), edge(<j>, <m>, "-|>"),
))

#v(0.4em)

- A `ColumnTransformer` sends each group of columns through its own steps
  and joins the results
- Columns not listed are *dropped* (`remainder="drop"`, the default): the
  identifier stays out
- 6 numeric columns + 2 + 2 + 7 one-hot columns = *17 columns*

== ColumnTransformer in code

#{
set text(size: 0.86em)
```python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
...
numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler())])
prep = ColumnTransformer([
    ("num", numeric, ["age", "tenure_months", "monthly_fee",
                      "visits_per_week", "days_since_last_visit", "complaints_3m"]),
    ("cat", OneHotEncoder(handle_unknown="ignore"),
            ["contract", "payment", "signup_weekday"])])
model = Pipeline([("prep", prep), ("knn", KNeighborsClassifier(15))])
members = gym.drop(columns="churn")              # attributes only
scores = cross_val_score(model, members, y, cv=cv)
print(scores.round(3), f"{scores.mean():.3f}")
```
}

#grid(columns: (1fr, 1fr), gutter: 1.2em,
  [
    #code-file("output", ```text
    [0.785 0.86  0.815 0.845 0.83 ] 0.827
    ```)
  ],
  [
    #small[82.7%, from 81.5% with the five numeric attributes: the contract
    helps. `handle_unknown="ignore"`: a category never seen in training
    becomes all zeros instead of an error.]
  ],
)

== Tuning the whole pipeline

#{
set text(size: 0.86em)
```python
grid = {"prep__num__scale": [StandardScaler(), RobustScaler()],
        "knn__n_neighbors": [5, 15, 31, 61]}
search = GridSearchCV(model, grid,
                      cv=KFold(n_splits=3, shuffle=True, random_state=42))
outer = cross_val_score(search, members, y, cv=cv)   # nested, as in 03.1
search.fit(members, y)                               # final model
print(f"{outer.mean():.3f}", search.best_params_)
```
}

#grid(columns: (1fr, 1fr), gutter: 1.2em,
  [
    #code-file("output", ```text
    0.821 {'knn__n_neighbors': 15,
           'prep__num__scale': RobustScaler()}
    ```)
  ],
  [
    #small[Names: step, two underscores, step inside it... down to the
    hyper-parameter. With `make_pipeline` the names are automatic
    (`kneighborsclassifier`, as in topic 03.1); with `Pipeline` we choose them.
    Even a *whole step* can be a hyper-parameter.]
  ],
)

== Training and inference

A model is trained once and used many times, often by another program:

#align(center, diagram(
  spacing: (1.2em, 1.2em),
  edge-stroke: 1pt + uc3m-blue-mid,
  node((0, 0), text(size: size.sm, weight: "bold", fill: uc3m-blue)[Training \ (once, data team)]),
  node((1, 0), step[Data], name: <d>),
  node((2, 0), think-step[Pipeline: \ preprocess + train], name: <t>),
  node((3, 0), step[Evaluation], name: <e>),
  node((4, 0), test-step[Model file], name: <f>),
  node((0, 1), text(size: size.sm, weight: "bold", fill: uc3m-blue)[Inference \ (many times, users)]),
  node((1, 1), step[A new member], name: <n>),
  node((2, 1), step[App], name: <a>),
  node((3, 1), step[Prediction], name: <p>),
  edge(<d>, <t>, "-|>"), edge(<t>, <e>, "-|>"), edge(<e>, <f>, "-|>"),
  edge(<n>, <a>, "-|>"), edge(<a>, <p>, "-|>"),
  edge(<f>, <a>, "-|>", label: text(size: size.xs)[loads], label-side: left),
))

#v(0.4em)

- The app *never retrains*: it loads the file and asks it for predictions
- If the file holds the *whole pipeline*, the app cannot apply a slightly
  different preprocessing by mistake: median, scaling and categories
  travel inside
- Putting a model behind a real app (Streamlit, Gradio): in the course
  notebooks

== Saving a model artifact

#{
set text(size: 0.86em)
```python
import joblib
from importlib.metadata import version
artifact = {"model": search.best_estimator_,          # the whole pipeline
            "accuracy": float(outer.mean()),       # nested estimate
            "versions": {"scikit-learn": version("scikit-learn")}}
joblib.dump(artifact, "churn_model.joblib")
loaded = joblib.load("churn_model.joblib")   # another day, another program
new = pd.DataFrame([{"customer_id": "C1001", "age": None,
    "tenure_months": 3, "contract": "monthly", "monthly_fee": 52.0,
    "payment": "card", "visits_per_week": 0.5, "days_since_last_visit": 25,
    "complaints_3m": 2, "signup_weekday": "Mon"}])
print(loaded["versions"], f"{loaded['accuracy']:.3f}")
print(loaded["model"].predict(new), loaded["model"].predict_proba(new).round(2))
```
}

#grid(columns: (1fr, 1fr), gutter: 1.2em,
  [
    #code-file("output", ```text
    {'scikit-learn': '1.9.1'} 0.821
    ['yes'] [[0.13 0.87]]
    ```)
  ],
  [
    #small[A dictionary: the pipeline plus what the app may show (accuracy, versions). The new
    member, with no age, is filled in, encoded and predicted: 87% likely
    to cancel. *Careful*: same scikit-learn version, and only load files you
    trust (loading one can run any code).]
  ],
)

== Why pipelines?

#grid(columns: (1fr, 1fr, 1fr), gutter: 1em,
  [*No leakage*\
  #small[Every step learns only from the training part of each fold,
  automatically.]],
  [*Clear code*\
  #small[The whole recipe, preprocessing and model, in one place and in
  order.]],
  [*Tuning and deployment*\
  #small[Every step can be tuned, and one file holds everything needed to
  predict.]],
)

#v(0.6em)

#keyidea[In this course, *every* model that needs preprocessing is a
pipeline. From now on, no `StandardScaler().fit_transform(X)` on all the
data.]

== The whole workflow

#align(center, course-workflow())

#v(0.2em)

#small[The hyper-parameter search tunes the *whole pipeline*, preprocessing
included; the outer evaluation repeats that *whole search* in each fold. The
final model runs the same search once more, on all the data.]

#focus-slide[
  KNN and trees are done. \
  Can we draw a better boundary? \
  #text(size: 0.7em)[Next: *advanced models*, starting with SVMs (topic 04.1)]
]

== Summary

#takeaways(
  [Preprocessing fixes the data matrix: *scale* (robust with outliers), *fill* missing values, *encode* categories (one-hot, ordinal with order, target for many categories).],
  [Preprocessing that learns from the data is part of *training*: done before splitting, it *leaks* the test into the model, badly when it uses the target.],
  [A *pipeline* (with a `ColumnTransformer` for mixed columns) does it right automatically, can be tuned as a whole, and is saved as one model.],
)

== References

#references(bibliography("/references/mlfbdm.bib", title: none, style: "ieee"))

#closing-slide(
  name: [Lisardo Prieto González],
  email: "lpgonzal@inf.uc3m.es",
  photo: "/assets/people/lpgonzal.jpg",
)[Machine Learning for Business Decision Making]
