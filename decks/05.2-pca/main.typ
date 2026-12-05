// SPDX-FileCopyrightText: 2026 Lisardo Prieto González
// SPDX-License-Identifier: CC-BY-NC-SA-4.0
//
// 05.2 Feature importance by permutation and feature generation with PCA.
// Rebuilt from the 2025 slides of the course with the new template.

#import "/template/theme/uc3m-slides.typ": *

#show: uc3m-theme.with(
  short-title: [Permutation importance and PCA],
  keywords: ("permutation importance", "PCA", "principal component analysis", "dimensionality reduction"),
  config-info(
    title: [Permutation importance and PCA],
    subtitle: [Ranking features with a model, and building new ones],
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
    ([Preprocessing], ([Feature selection], [Feature generation: PCA])),
    [Imbalanced learning],
  ),
  current: 4,
)

= Permutation importance
Which features does *my* model actually use?

== The idea

#definition(title: [Permutation importance])[
  The importance of a feature is *how much the model gets worse* when the
  values of that feature are shuffled at random.
]

#v(0.5em)

#think(title: [An analogy])[
  To find out which ingredient matters in a recipe, swap it for a random one
  and taste. If the dish is ruined, it mattered. If nobody notices, it did not.
]

== How it works

#align(center, pipeline-diagram((
  ([Measure the error\ on validation data], "transformer"),
  ([Shuffle one column\ and measure again], "transformer"),
  ([Importance = increase\ in the error], "estimator"),
)))

#v(0.6em)

#grid(columns: (1fr, 1fr), gutter: 1.2em,
  [
    - Shuffling a column breaks its link with the target, but keeps its values
    - Repeat for every column and sort them by importance
  ],
  example(title: [Churn model with 10% error])[
    Shuffle *days without purchase*: error 25%, importance *15 points*.\
    Shuffle *gender*: error 10.5%, importance *0.5 points*.
  ],
)

#tnote[It is neither a filter nor a wrapper: features are scored one at a time,
but using an already trained model. In scikit-learn:
`sklearn.inspection.permutation_importance`.]

= PCA
Building new, uncorrelated features.

== What is PCA?

#definition(title: [Principal component analysis (PCA)])[
  Builds *new features* (components), each a weighted sum of the original
  ones, ordered by how much *variance* (spread) they capture.
]

#grid(columns: (1fr, 1fr), gutter: 1.2em,
  [
    #example(title: [Height and weight of people])[
      - PC1 $= 0.7 dot "height" + 0.7 dot "weight"$: *size*
      - PC2 $= 0.7 dot "height" - 0.7 dot "weight"$: *body shape*,
        heavy or light for one's height
    ]
  ],
  think(title: [An analogy])[
    Photographing a pencil: from the side you see its full length; from the
    tip, just a dot. PCA looks for the "side view" that shows most of the
    shape.
  ],
)

== Choosing how many components

- Each component explains a share of the total variance; the shares add up to 100%
- Typical rule: keep the smallest number of components that explains *at least 95%*
- If a few components explain almost everything, the data really lives in
  fewer dimensions

#example(title: [Hidden dimension])[
  Points that lie on a flat sheet inside a 3D space: two components explain
  almost all the variance, and the third can be dropped.
]

#tnote[In scikit-learn, `PCA(n_components=0.95)` keeps as many components as
needed to reach 95%. Scale the features first: PCA is driven by variance,
so a feature in euros would dominate one in percentages.]

== Beware: PCA ignores the class

#grid(columns: (1fr, 1.15fr), gutter: 1.2em,
  fig(image("/figures/out/pca_pitfall.svg", height: 5.8cm)),
  [
    - Points: customers with two features, coloured by class
    - *PC1* follows the long side of the cloud: 88% of the variance
    - But the classes differ *across* it, along PC2: keep only PC1 and
      they end up mixed
  ],
)

#pitfall[PCA ignores the target: the direction with most variance is not
necessarily the most useful one for prediction.]

== PCA: pros and cons

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  [
    *Advantages*
    - Can reveal the actual dimensionality of the data
    - Removes correlation (redundancy) between features
  ],
  [
    *Disadvantages*
    - Unsupervised: no guarantee that the kept components help classify
    - New features are mixtures, harder to interpret than the originals
    - Slow with very many features
  ],
)

#v(0.6em)

#keyidea[Feature selection keeps original columns; PCA creates new ones. Both
go inside the pipeline, and the number to keep is tuned with cross-validation.]

== Summary

#takeaways(
  [Permutation importance measures how much a trained model depends on each feature.],
  [PCA builds uncorrelated features ordered by explained variance; keeping the first ones reduces dimensionality.],
  [PCA ignores the target: always check that the reduced data still predicts well.],
)

#closing-slide(
  name: [Lisardo Prieto González],
  email: "lpgonzal@inf.uc3m.es",
  photo: "/assets/people/lpgonzal.jpg",
)[Machine Learning for Business Decision Making]
