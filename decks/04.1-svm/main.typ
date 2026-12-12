// SPDX-FileCopyrightText: 2026 Lisardo Prieto González
// SPDX-FileCopyrightText: Ricardo Aler Mur (original course slides this work derives from)
// SPDX-License-Identifier: CC-BY-NC-SA-4.0
//
// 04.1 Support vector machines. Rebuilt from the 2025 slides "Advanced
// models: Support Vector Machines (SVMs)", with the course datasets. Every
// number comes from running the code shown.

#import "/template/theme/uc3m-slides.typ": *
#import "/decks/course.typ": course-roadmap, cover-author, cover-institution

#show: uc3m-theme.with(
  short-title: [Support vector machines],
  keywords: ("support vector machines", "SVM", "maximum margin", "soft margin", "kernels", "RBF kernel", "support vector regression", "SVR"),
  config-info(
    title: [Support vector machines],
    subtitle: [The boundary with the widest margin],
    author: cover-author,
    institution: cover-institution,
  ),
)

#title-slide()

== Where we are

#course-roadmap(3)

= A straight boundary
Classifying with a line, a plane, a hyperplane.

== A linear boundary

KNN compares with neighbours; a tree asks questions. An SVM draws a
*boundary* and looks at which side each instance falls on.

#grid(columns: (1fr, 1fr), gutter: 1.4em, align: horizon,
  [
    In two dimensions, a line: $w_1 x_1 + w_2 x_2 + b = 0$. In any number
    of dimensions, a *hyperplane*:

    $ bold(w) dot bold(x) + b = 0 $

    The class is the *side*:

    $ hat(y) = "sign"(bold(w) dot bold(x) + b) $
  ],
  notation(
    ($bold(x) = (x_1, ..., x_n)$, [an instance, e.g. a member's attributes]),
    ($bold(w) = (w_1, ..., w_n)$, [one weight per attribute, learnt]),
    ($bold(w) dot bold(x)$, [$w_1 x_1 + ... + w_n x_n$]),
    ($b$, [the intercept (bias), learnt]),
    ($"sign"$, [$+1$ if positive (one class), $-1$ if negative (the other)]),
  ),
)

#small[The further from the boundary, the larger $|bold(w) dot bold(x) + b|$:
the more certain the prediction.]

== Which line?

#grid(columns: (1fr, 1.1fr), gutter: 1.6em, align: horizon,
  fig(image("/figures/out/svm_which_line.svg", width: 92%),
    caption: [Made-up data. All three lines separate the two classes.]),
  [
    - On the training data, the three lines are *perfect*
    - On new data they will not be: a new blue point near the orange
      group falls on the wrong side of the pink line
    - Intuition: the safest line is the one that stays *as far as
      possible* from both groups

    #keyidea[An SVM chooses the line with the *widest margin*
    @cortes1995support.]
  ],
)

= The widest margin
Maximum margin and support vectors.

== Margin and support vectors

#grid(columns: (1fr, 1.1fr), gutter: 1.6em, align: horizon,
  fig(image("/figures/out/svm_margin.svg", width: 92%),
    caption: [Solid: the boundary. Dashed: the margins. Circled: the support vectors.]),
  [
    - *Margin*: the empty strip around the boundary, up to the closest
      instances of each class
    - The closest instances, on the dashed lines, are the *support
      vectors*: here, only 3 of 40
    - The boundary depends *only* on them. Move or delete any other
      point (without crossing the margin) and nothing changes
  ],
)

== The optimisation problem

#grid(columns: (1fr, 1fr), gutter: 1.4em, align: horizon,
  [
    The margin is $2 / norm(bold(w))$, so to *widen* it, make $bold(w)$
    *small*:

    $ min_(bold(w), b) 1/2 norm(bold(w))^2 $
    $ "such that" y_i (bold(w) dot bold(x)_i + b) >= 1 "for every" i $

    #small[Every instance on its side, at least on the margin. A *quadratic* optimisation problem (shaped like a bowl, with a single
    lowest point): one solution, found efficiently.]
  ],
  notation(
    ($min_(bold(w), b)$, [find the $bold(w)$ and $b$ that make what follows as small as possible]),
    ($norm(bold(w))$, [length of $bold(w)$: $sqrt(w_1^2 + ... + w_n^2)$]),
    ($2 / norm(bold(w))$, [width of the margin]),
    ($bold(x)_i, y_i$, [training instance $i$ and its class, $+1$ or $-1$]),
    ($y_i (bold(w) dot bold(x)_i + b) >= 1$, [instance $i$ is on its side, outside the margin]),
  ),
)

#small[*Catch*: if no line separates the classes, this problem has *no
solution*. Real data are almost never separable: next section.]

== What the optimisation does

#fig(image("/figures/out/svm_margin_search.svg", width: 62%),
  caption: [Same made-up data. Green: the margin, as wide as possible without touching any point.])

#grid(columns: (1.3fr, 1fr), gutter: 1.2em, align: horizon,
  code-file("idea", ```text
  among the lines with each class on its side:
    margin = 2 x distance to the closest point
  keep the line with the widest margin
  ```),
  small[What it *finds*, not how: it does not try lines one by one, it
  goes straight to the widest (1.43, against 0.78 and 0.85).],
)

= Soft margin
When the classes overlap.

== Allowing mistakes: slack variables

#grid(columns: (1fr, 1fr), gutter: 1.4em, align: horizon,
  [
    Allow some instances inside the margin, or on the wrong side, at a
    price:

    $ min_(bold(w), b) 1/2 norm(bold(w))^2 + C sum_i xi_i $

    #small[Two goals at once: a *wide margin* (first term) and *few,
    small mistakes* (second term). $C$ sets the balance.]
  ],
  notation(
    ($xi_i$, [*xi*: slack of instance $i$. 0 if on its side outside the margin; how far it intrudes otherwise]),
    ($sum_i xi_i$, [total intrusion of all the training instances ($sum$: *capital sigma*, "sum of")]),
    ($C$, [cost of each unit of intrusion: a *hyper-parameter*]),
  ),
)

#v(0.3em)

#small[This *soft margin* always has a solution. It is what scikit-learn's
`SVC` solves; the strict version of the previous slide is the limit of a
huge $C$.]

== The hyper-parameter C

#fig(image("/figures/out/svm_soft_margin.svg", width: 56%),
  caption: [Same made-up data, two values of C. Circled: the support vectors (every instance on or inside the margin).])

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  [- *Small C*: mistakes are cheap. Wide margin, many support vectors, a
    simpler model: risk of *underfitting*],
  [- *Large C*: mistakes are expensive. Narrow margin, the boundary bends
    to every training point: risk of *overfitting* noisy data],
)

== Which are the hyper-parameters?

The slacks $xi_i$ are *not* hyper-parameters: the SVM *learns* them, one per
training instance, like $bold(w)$ and $b$. What we choose:

#data-table(prose: true,
  ([Hyper-parameter], [In scikit-learn], [What it controls]),
  (
    ([$C$], [`C=1.0`], [cost of the slacks: how much mistakes matter]),
    ([Kernel], [`kernel="rbf"`], [shape of the boundary: `"linear"`, `"rbf"`, `"poly"`]),
    ([$gamma$ (*gamma*)], [`gamma="scale"`], [reach of each support vector (RBF, next section)]),
    ([Degree], [`degree=3`], [degree of the polynomial, only with `kernel="poly"`]),
    ([Class weights], [`class_weight=None`], [make mistakes on a rare class cost more (a later topic, 05.3)]),
    ([$epsilon$ (*epsilon*)], [`epsilon=0.1`], [width of the tube, only in regression (`SVR`)]),
  ),
)

#v(0.3em)

#small[In practice: the *kernel*, $C$ and, with RBF, $gamma$. The other ones
only in special cases.]

= Kernels
Curved boundaries with the same machinery.

== When no line works

#fig(image("/figures/out/svm_kernel_trick.svg", width: 56%),
  caption: [Made-up data: one class inside a ring of the other. Right: the same points with each coordinate squared.])

- In $(x_1, x_2)$ the boundary is a *circle*; in $(v_1, v_2) = (x_1^2,
  x_2^2)$ it is a *straight line*
- Transform the data into a new space where a line works; a line there is
  a curve back in the original space

== The kernel trick

The SVM solution can be written using only *similarities* to the support
vectors:

#grid(columns: (1fr, 1fr), gutter: 1.4em, align: horizon,
  [
    $ hat(y) = "sign"(sum_(i in "SV") alpha_i y_i K(bold(x)_i, bold(x)) + b) $

    #small[Each support vector "votes" for its class, with more weight the
    more similar it is to the new instance. A *kernel* $K$ measures the
    similarity as if in the transformed space, *without ever building
    it*.]
  ],
  notation(
    ($"SV"$, [the support vectors]),
    ($bold(x)$, [the new instance to classify]),
    ($y_i$, [class of support vector $i$: $+1$ or $-1$]),
    ($alpha_i >= 0$, [*alpha*: weight of support vector $i$, learnt]),
    ($K(bold(x)_i, bold(x))$, [kernel: similarity between support vector $i$ and $bold(x)$]),
  ),
)

#small[With $K(bold(x)_i, bold(x)) = bold(x)_i dot bold(x)$ we are back to the
linear SVM: the *linear kernel*.]

== The kernel trick, in pictures

#fig(image("/figures/out/svm_lift_1d.svg", width: 60%),
  caption: [Made-up data with one attribute. Right: the same points with a second coordinate, $x^2$.])

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  [- Building the new space: one new column here; with 50 attributes and
    all their products in pairs, *1275*],
  [- The kernel answers *from the original values*: here
    $K(x, z) = x z + x^2 z^2$, no new column],
)

== And back to the original space?

There is *nothing to undo*: the model is always used with the original
values.

#fig(image("/figures/out/svm_back_1d.svg", width: 64%),
  caption: [The same data, original space. Shaded: the class predicted for each value of $x$.])

- To predict a new $x$: compute the decision function with the kernel,
  from $x$ itself, and take its sign. No new space is ever built
- The line $x^2 = 1.7$ of the new space *is* these two thresholds,
  $x = plus.minus 1.3$. Every boundary here was drawn so: predicting a fine
  grid of original points

== The RBF kernel

#grid(columns: (1fr, 1fr), gutter: 1.4em, align: horizon,
  [
    The most used: *radial basis function* (RBF), or Gaussian.

    $ K(bold(x)_i, bold(x)) = exp(-gamma norm(bold(x)_i - bold(x))^2) $

    #notation(
      ($norm(bold(x)_i - bold(x))$, [distance between the two instances, as in KNN]),
      ($gamma$, [*gamma*: how fast similarity fades with distance, a *hyper-parameter*]),
      ($exp(-z)$, [$e^(-z)$: 1 when $z = 0$, shrinking towards 0 as $z$ grows]),
    )
  ],
  fig(image("/figures/out/svm_rbf_kernel.svg", width: 100%),
        caption: [Similarity 1 at distance 0, fading to 0. Large $gamma$: only
    very close support vectors count, a wiggly boundary (like KNN with a
    small $k$). Small $gamma$: far ones count too, a smooth boundary.]),
)

== RBF: one bump per support vector

#fig(image("/figures/out/svm_rbf_bumps.svg", width: 64%),
  caption: [Same data, RBF SVM. Dashed: one bump per support vector (circled). Solid: their sum. Shaded: the predicted class.])

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  [- RBF's transformed space has *infinitely many* dimensions: it could
    never be built],
  [- Never needed: the prediction is a *sum of bumps*, computed from
    distances in the original space],
)


== C and $gamma$ together

#grid(columns: (1.5fr, 1fr), gutter: 1.2em, align: horizon,
  image("/figures/out/svm_c_gamma.svg", width: 92%),
  [
    #small[RBF SVM, made-up data: half to train, half to test.]
    - Top left: *underfitting*, 79% even on training
    - Bottom right: *overfitting*, 99% on training, 83% on test
    - Best: $C = 1$, $gamma = 1$, 93%
    - They *interact*: tune them together
  ],
)

== Reading the C and $gamma$ grid

#grid(columns: (1fr, 1.25fr), gutter: 1.2em, align: horizon,
  image("/figures/out/svm_c_gamma.svg", width: 100%),
  [
    - $C$ grows *downwards*, $gamma$ to the *right*. Background: the
      class each SVM predicts
    - *Large $gamma$*: each support vector reaches only its neighbours;
      boundaries wrap small groups
    - *Large $C$*: mistakes are expensive; the boundary bends to every
      training point
    - Both large: islands, 99% train, 83% test. Both small: almost a
      line, 79% even on training
    - The clue: the *train-test gap*
  ],
)

= SVMs in practice
#ds[Overfit Gym] and #ds[Gradient Falls].

== How to use an SVM

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  [
    1. *Scale* the attributes: SVMs use distances and dot products (topic 03.2)
    2. Try the *linear* kernel first: fast, and often enough
    3. Then *RBF*, tuning $C$ and $gamma$ together
    4. Search on a *logarithmic* scale (topic 03.1): $10^(-2), 10^(-1), ...,
      10^3$
  ],
  [
    #definition(title: [Hyper-parameters in scikit-learn])[
      - `SVC(kernel="linear", C=...)`
      - `SVC(kernel="rbf", C=..., gamma=...)`
      - Defaults: `C=1`, `gamma="scale"` (adapted to the scaled data)
    ]
  ],
)

#v(0.4em)

#small[A practical guide by the authors of LIBSVM, the library under
`SVC`, recommends exactly this recipe @hsu2003practical.]

== SVMs on #ds[Overfit Gym]

#{
set text(size: 0.86em)
```python
from sklearn.svm import SVC
model = Pipeline([("prep", prep), ("svm", SVC())])   # prep: as in topic 03.2
grid = [{"svm__kernel": ["linear"], "svm__C": [0.01, 0.1, 1, 10, 100]},
        {"svm__kernel": ["rbf"], "svm__C": [0.1, 1, 10, 100, 1000],
         "svm__gamma": [0.0001, 0.001, 0.01, 0.1, 1]}]
search = GridSearchCV(model, grid,
                      cv=KFold(n_splits=3, shuffle=True, random_state=42))
outer = cross_val_score(search, gym, y, cv=cv)   # nested
search.fit(gym, y)
print(f"{outer.mean():.3f}", search.best_params_)
```
}

#grid(columns: (1fr, 1fr), gutter: 1.2em,
  [
    #code-file("output", ```text
    0.846 {'svm__C': 1, 'svm__kernel': 'linear'}
    ```)
  ],
  [
    #small[84.6%, from 82.1% with KNN (topic 03.2). A list of two grids: $gamma$
    only makes sense with RBF. The *linear* kernel wins: 377 of the 1000
    members are support vectors.]
  ],
)

== A linear SVM can be read

The weights $bold(w)$ of the linear SVM, on the scaled attributes. Positive:
pushes towards *cancelling*.

#grid(columns: (1fr, 1fr), gutter: 1.6em, align: horizon,
  data-table(
    ([Attribute], [Weight]),
    (
      ([`days_since_last_visit`], [+0.70]),
      ([`contract_monthly`], [+0.57]),
      ([`complaints_3m`], [+0.55]),
      ([`signup_weekday_Mon`], [+0.51]),
      ([`visits_per_week`], [-0.40]),
      ([`tenure_months`], [-0.38]),
    ),
  ),
  [
    - Members who stopped coming, on a monthly contract, who complain:
      *churn*. Regular, long-standing members: stay
    - `model["svm"].coef_` gives them. Only for the *linear* kernel: with
      RBF there are no weights to read
    - Signing up on a *Monday* matters? That column is noise: some
      weights fit chance. Selecting attributes is a later topic, 05.1
  ],
)

== Regression: support vector regression

#grid(columns: (1fr, 1fr), gutter: 1.4em, align: horizon,
  fig(image("/figures/out/svm_svr_tube.svg", width: 100%),
    caption: [Made-up data. Grey: inside the tube, no cost. Orange: outside, the support vectors.]),
  [
    *SVR*: a tube of width $2 epsilon$ around the prediction. Errors
    smaller than $epsilon$ are *free*:

    $ "error" = max(0, |y - hat(y)| - epsilon) $

    #notation(
      ($y, hat(y)$, [true value and prediction]),
      ($epsilon$, [*epsilon*: half the width of the tube, in the units of $y$, a hyper-parameter]),
    )
  ],
)

#small[Same $C$ (cost of errors) and same kernels as for classification:
`SVR(kernel="rbf", C=..., gamma=..., epsilon=...)`.]

== SVR on #ds[Gradient Falls]

#grid(columns: (1fr, 1fr), gutter: 1.6em, align: horizon,
  data-table(
    ([Model (5-fold CV)], [MAE]),
    (
      ([KNN, $k = 10$], [161 €]),
      ([`SVR()`, defaults], [*361 €*]),
      ([Linear SVR, $C = 100$, $epsilon = 50$], [133 €]),
      ([RBF SVR, $C = 1000$, $epsilon = 50$], [106 €]),
      ([RBF SVR, tuned (nested CV)], [*95 €*]),
    ),
  ),
  [
    - With the defaults, *worse than KNN*: `C=1` means an error of one
      euro costs as much as... one unit of $norm(bold(w))^2$. Rents are in
      the hundreds: $C$ must be much larger
    - Tuned: $C = 10^5$, $gamma = 0.01$, $epsilon = 50$ €, nested MAE
      *95 €*, the best model so far
    - $epsilon$ is in euros: errors under 50 € are not worth chasing
  ],
)

#pitfall[In regression, $C$ and $epsilon$ depend on the *units of the
target*. Search wide, or scale $y$ too.]

== More than two classes

An SVM separates *two* classes. With more:

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  definition(title: [One versus rest (OvR)])[
    - One SVM per class: "this class or any other"
    - 4 classes: 4 SVMs
    - Wins the class whose SVM is most confident (furthest from its
      boundary)
  ],
  definition(title: [One versus one (OvO)])[
    - One SVM per *pair* of classes
    - 4 classes: 6 SVMs (1-2, 1-3, 1-4, 2-3, 2-4, 3-4)
    - They *vote*. Many models, but each on less data
  ],
)

#v(0.4em)

#small[`SVC` uses one versus one inside, automatically. Probabilities:
`SVC(probability=True)`, estimated with an extra internal
cross-validation (slower).]

== Strengths and weaknesses

#grid(columns: (1fr, 1fr), gutter: 1.4em,
  definition(title: [Strengths])[
    - Very good with *many attributes* and medium-size data
    - The margin protects against overfitting
    - Kernels: curved boundaries, one method
    - Linear SVM: weights that can be read
  ],
  definition(title: [Weaknesses])[
    - *Slow* with many instances: training grows faster than the data
      (from tens of thousands, use `LinearSVC`)
    - Needs *scaling* and careful tuning of $C$ and $gamma$
    - RBF: hard to explain why a prediction was made
  ],
)

#focus-slide[
  One model, carefully tuned. \
  What if we asked *many* models? \
  #text(size: 0.7em)[Next: *bagging and random forests* (topic 04.2)]
]

== Summary

#takeaways(
  [An SVM draws the boundary with the *widest margin*; it depends only on the *support vectors*.],
  [The *soft margin* allows mistakes at cost $C$; *kernels* (RBF, with $gamma$) give curved boundaries. Scale, and tune $C$ and $gamma$ together on a log scale.],
  [On #ds[Overfit Gym] a linear SVM reaches 84.6%; on #ds[Gradient Falls], a tuned RBF SVR, 95 € of MAE. In regression, $C$ and $epsilon$ depend on the units of the target.],
)

== References

#references(bibliography("/references/mlfbdm.bib", title: none, style: "ieee"))

#closing-slide(
  name: [Lisardo Prieto González],
  email: "lpgonzal@inf.uc3m.es",
  photo: "/assets/people/lpgonzal.jpg",
)[Machine Learning for Business Decision Making]
