// SPDX-FileCopyrightText: 2026 Lisardo Prieto González
// SPDX-FileCopyrightText: Ricardo Aler Mur (original course slides this work derives from)
// SPDX-License-Identifier: CC-BY-NC-SA-4.0
//
// 05.2 Feature importance by permutation and feature generation with PCA.
// Rebuilt from the 2025 slides of the course with the new template. The
// examples use the course datasets; every number comes from running the code
// shown.

#import "/template/theme/uc3m-slides.typ": *
#import "/decks/course.typ": course-roadmap, cover-author, cover-institution

#show: uc3m-theme.with(
  short-title: [Permutation importance and PCA],
  keywords: ("permutation importance", "PCA", "principal component analysis", "dimensionality reduction"),
  config-info(
    title: [Permutation importance and PCA],
    subtitle: [Ranking features with a model, and building new ones],
    author: cover-author,
    institution: cover-institution,
  ),
)

#title-slide()

== Where we are

#course-roadmap(4)

= Permutation importance
A reminder from topic 04.2, now to select attributes.

== Permutation importance, in one slide

#grid(columns: (1.1fr, 1fr), gutter: 1.4em, align: horizon,
  code-file("idea", ```text
  train the model once, on the training data
  base = accuracy on the test
  for each attribute:
      shuffle its column in the test (20 times)
      importance = base - mean accuracy
  ```),
  [
    - Shuffling breaks the link between the attribute and each instance:
      as if the model had to do without it
    - Works with *any* model: KNN has no `feature_importances_`, but this
      works
    - Not a filter (it uses a trained model) nor a wrapper (it does not
      retrain): a third way
  ],
)

#small[The algorithm and an example, step by step, in topic 04.2.]

== Using it to select: KNN on #ds[Overfit Gym]

#grid(columns: (1fr, 1fr), gutter: 1.6em, align: horizon,
  data-table(
    ([Attribute], [Importance], [Spread]),
    (
      ([`complaints_3m`], [2.4], [1.0]),
      ([`days_since_last_visit`], [2.2], [1.1]),
      ([`contract`], [0.5], [1.0]),
      ([`visits_per_week`], [0.4], [0.9]),
      ([`tenure_months`], [$-0.4$], [1.3]),
      ([`age`], [$-1.1$], [1.1]),
      ([`monthly_fee`], [$-1.4$], [1.0]),
    ),
  ),
  [
    - In accuracy points, on a 30% test; *spread*: standard deviation of
      the 20 shuffles
    - Negative: shuffling *improved* accuracy, by chance. Both negative and
      small positive values are *within the noise*
    - Keeping only the top 3: *81.1%* (5-fold CV), against *82.7%* with
      all
  ],
)

#pitfall[Importance from *one* test of 300 members is noisy, and attributes
that are weak alone may help together. Decide with cross-validation, not
with the ranking alone.]

= PCA
Building new, uncorrelated attributes.

== What is PCA?

#grid(columns: (1fr, 1fr), gutter: 1.4em, align: horizon,
  [
    #definition(title: [Principal component analysis (PCA)])[
      Builds *new attributes* (components), each a weighted sum of the
      original ones, ordered by how much *variance* (spread) they capture
      @jolliffe2016principal.
    ]

    $ z_1 = 0.71 dot "size" + 0.71 dot "rooms" $
    $ z_2 = 0.71 dot "size" - 0.71 dot "rooms" $

    #small[$z_1$: how *big* the flat is (92% of the variance). $z_2$: size
    *for its number of rooms* (8%).]
  ],
  fig(image("/figures/out/pca_rents.svg", width: 100%),
    caption: [Size and rooms, scaled (rooms jittered to be seen).]),
)

== How the components are built

#grid(columns: (1fr, 1fr), gutter: 1.4em, align: horizon,
  [
    + *Scale* the attributes (topic 03.2): PCA follows variance, and euros would
      dominate percentages
    + *PC1*: the direction in which the data spread the most
    + *PC2*: the one that spreads the most among those *perpendicular* to
      PC1. And so on: as many as attributes
    + Each instance gets new coordinates $z_1, z_2, ...$ along those
      directions
  ],
  notation(
    ($z_j$, [component $j$ of an instance: its new coordinate]),
    ($w_(j i)$, [weight of attribute $i$ in component $j$ (`components_`)]),
    ($z_j = sum_i w_(j i) x_i$, [a weighted sum of the scaled attributes]),
  ),
)

#small[Perpendicular components are *uncorrelated* (one does not rise or
fall with the other): PCA removes the redundancy between attributes.]

== Choosing how many components

#grid(columns: (1.2fr, 1fr), gutter: 1.4em, align: horizon,
  fig(image("/figures/out/pca_gym_variance.svg", width: 100%),
    caption: [Variance explained by each component of #ds[Overfit Gym].]),
  [
    - Typical rule: the fewest that explain *95%*: here *12* of 17
    - Not much to compress: the numeric attributes of the gym are almost
      *uncorrelated* (about 16% to 22% each)
    - In #ds[Gradient Falls], size and rooms: 1 component explains 92%
    - Or tune the number like any hyper-parameter
  ],
)

#tnote[`PCA(n_components=0.95)` keeps as many components as needed to reach
95%; `PCA(n_components=4)`, exactly 4.]

== PCA in a pipeline

#{
set text(size: 0.86em)
```python
from sklearn.decomposition import PCA
model = Pipeline([("prep", prep), ("pca", PCA()),       # prep: as in topic 03.2
                  ("knn", KNeighborsClassifier(15))])
search = GridSearchCV(model, {"pca__n_components": [2, 4, 6, 8, 10, 13]},
                      cv=KFold(n_splits=3, shuffle=True, random_state=42))
outer = cross_val_score(search, gym, y, cv=cv)          # nested
search.fit(gym, y)
print(f"{outer.mean():.3f}", search.best_params_)
```
}

#grid(columns: (1fr, 1.4fr), gutter: 1.2em,
  code-file("output", ```text
  0.833 {'pca__n_components': 4}
  ```),
  small[83.3% with *4* components, against 82.7% with the 17 columns: here
  PCA helps KNN a little. With 2 components, 79.9%: too few.],
)

== Beware: PCA ignores the class

#grid(columns: (1fr, 1.15fr), gutter: 1.2em, align: horizon,
  fig(image("/figures/out/pca_pitfall.svg", height: 5.4cm),
    caption: [Made-up data with two classes.]),
  [
    - *PC1* follows the long side of the cloud: 88% of the variance. But
      the classes differ *across* it, along PC2
    - On #ds[Overfit Gym] with 50 columns of *random noise* added, PCA
      keeps their variance: KNN stays at *79%* with 5, 10 or 20
      components. A filter (topic 05.1), which looks at the class, got 82.8%
  ],
)

#pitfall[The direction with most variance is not necessarily the most
useful one for predicting.]

== PCA to look at the data

#grid(columns: (1.15fr, 1fr), gutter: 1.4em, align: horizon,
  fig(image("/figures/out/pca_gym_2d.svg", width: 100%),
    caption: [The 1000 members on their first two components.]),
  [
    - 17 columns cannot be drawn; 2 components can
    - PC1 is roughly `days_since_last_visit` minus `visits_per_week`
      (weights $+0.69$ and $-0.69$): "stopped coming". Members who cancel
      sit on its *right*
    - Only 34% of the variance: a *view*, not the whole story
    - Useful to explore, and before clustering (a later topic, 06)
  ],
)

== PCA: pros and cons

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  [
    *Advantages*
    - Removes the correlation (redundancy) between attributes
    - Fewer columns, sometimes with no loss
    - Lets us *see* data with many attributes
  ],
  [
    *Disadvantages*
    - Ignores the target: no guarantee that the kept components predict
    - Components are mixtures, harder to explain than "days since the last
      visit"
    - Needs scaling, and only finds *straight* directions
  ],
)

#v(0.6em)

#keyidea[Feature selection keeps original columns; PCA creates new ones. Both
go inside the pipeline, and how many to keep is tuned with cross-validation.]

#focus-slide[
  Better attributes, done. \
  What if one class is *rare*? \
  #text(size: 0.7em)[Next: *imbalanced data* (topic 05.3)]
]

== Summary

#takeaways(
  [Permutation importance ranks the attributes a trained model uses, but one test is noisy: validate any selection with cross-validation.],
  [PCA builds uncorrelated components ordered by explained variance; keeping the first ones reduces dimensionality.],
  [PCA ignores the target: tune how many components to keep, and check that the reduced data still predict well.],
)

== References

#references(bibliography("/references/mlfbdm.bib", title: none, style: "ieee"))

#closing-slide(
  name: [Lisardo Prieto González],
  email: "lpgonzal@inf.uc3m.es",
  photo: "/assets/people/lpgonzal.jpg",
)[Machine Learning for Business Decision Making]
