// SPDX-FileCopyrightText: 2026 Lisardo Prieto González
// SPDX-License-Identifier: CC-BY-NC-SA-4.0
//
// Template catalogue: one example of every slide type and component.
// Use it to check the format and as a source to copy from: each slide shows
// the call that produces it. The grey "Note" boxes are for lecturers.

#import "/template/theme/uc3m-slides.typ": *

#show: uc3m-theme.with(
  short-title: [Template catalogue],
  keywords: ("Typst", "Touying", "slide template"),
  config-info(
    title: [Template catalogue],
    subtitle: [All slide types and useful components],
    author: [Lisardo Prieto González],
    institution: [Universidad Carlos III de Madrid],
    date: datetime(year: 2026, month: 11, day: 25),
  ),
  config-common(datetime-format: "[month repr:long] [year]"),
)

#title-slide()

// Slides before the first "=" heading belong to no section; they still get
// the same layout, just without the grey kicker text.

== About this template

- *Corporate identity* follows the UC3M graphic standards manual
  @uc3m2022manual: original logos, Reflex Blue and Futura for titles
- *Light backgrounds* with dark text and *blue links*, as recommended for
  UC3M websites @uc3m2018webs
- *Text contrast* of at least 4.5:1, WCAG 2.2 level AA @w3c2023wcag22
- *Data colours* from the Okabe-Ito palette @okabe2008cud, distinguishable
  with the most common types of colour blindness; classes also differ by
  marker shape
- *Slide design* based on multimedia learning principles @mayer2020multimedia
  and figure design rules @rougier2014figures

#v(0.4em)
#tnote[Typst cites with `@key` from `references/mlfbdm.bib` and formats the list in IEEE style.]

== Course roadmap

#grid(
  columns: (1.15fr, 1fr),
  column-gutter: 2em,
  roadmap(
    (
      [Introduction to machine learning],
      ([Basic models for classification and regression], ([KNN], [Decision trees], [Rules])),
      [Methodology: evaluation, tuning, pipelines],
      [Advanced models: SVMs, ensembles],
      [Preprocessing: feature selection and generation],
      [Imbalanced learning],
    ),
    current: 1,
  ),
  [
    #set text(size: size.sm)
    #keyidea[
      To replace the old syllabus slides with this new format.
    ]
    #v(0.5em)
    ```typ
    #roadmap(
      (
        [Introduction],
        ([Basic models], ([KNN], [Trees])),
        [Methodology],
      ),
      current: 1,
    )
    ```
    #v(0.3em)
    #tnote[
      One entry per block. A block with subtopics is written as
      `(title, (subtopic, ...))`. `current` counts from 0.
    ]
  ],
)

// Each "=" heading opens a section and gets its own blue slide. The line
// right under it is the section's short introduction.

= Text and structure
Bullets, emphasis and step-by-step reveals.

== Bullets and emphasis

- A *supervised* learning task maps inputs $bold(x)$ to an output $y$
  - *Classification*: $y$ is categorical (approve / reject a loan)
  - *Regression*: $y$ is numeric (expected sales next month)
- The model must #alert[generalise] to instances it has never seen
- Hyper-parameters such as `n_neighbors` are set *before* training
- Further reading: #link("https://scikit-learn.org/stable/modules/neighbors.html")[scikit-learn user guide, Nearest Neighbors]

#v(0.4em)
#tnote[
  `*bold*` for structure, `#alert[...]` for the one idea that matters most.
  Highlighting works when cues are few (signaling principle @mayer2020multimedia).
]

== Step-by-step reveal

How KNN classifies a new instance:

+ Compute the distance from the new instance to every training instance
#pause
+ Keep the $k$ closest ones: its *neighbourhood*
#pause
+ Predict the majority class among those $k$ neighbours
#pause
// The last #pause reveals the note below as a final step.

#v(1em)
#tnote[
  Each `#pause` adds a step. Showing a process in short steps that the
  audience can follow helps understanding (segmenting principle @mayer2020multimedia).
]

#speaker-note[
  Speaker notes: visible on the presenter screen (for example with pdfpc),
  not on the projected slide.
]

== Two columns: text and figure

#grid(
  columns: (1fr, 1.55fr),
  column-gutter: 1.4em,
  align: horizon,
  [
    - With $k = 1$ the boundary follows *every* training point, noise included
    - With $k = 15$ the boundary is smoother and generalises better
    - $k$ trades *variance* for *bias*
  ],
  fig(
    image("/figures/out/knn_k1_vs_k15.svg", width: 100%),
    caption: [KNN decision boundaries on a noisy two-class dataset.],
    credit: [source: `figures/src/knn_boundaries.py`],
  ),
)

= Callouts
Boxes for definitions, key ideas, examples, pitfalls and questions.

== Definition and key idea

#definition(title: [Lazy learner])[
  An algorithm that does not build an explicit model during training: it
  stores the training data and defers all computation until a prediction is
  requested. KNN is the canonical example.
]

#v(0.5em)

#keyidea[
  In KNN the *model is the data*. Training is instantaneous; prediction is
  where the cost lies, since every query compares against all stored instances.
]

== Example, pitfall and question

#grid(
  columns: (1fr, 1fr, 1fr),
  column-gutter: 0.8em,
  example(title: [Credit scoring])[
    Predict whether a new customer will repay a loan from income, age and
    the outcome of similar past customers.
  ],
  pitfall(title: [Unscaled features])[
    If salary ranges up to 100,000 and age up to 100, the distance is
    driven almost entirely by salary. Scale first.
  ],
  think[
    Why should $k$ be odd in a binary classification problem?
    What happens with three classes?
  ],
)

#v(1em)
#tnote[
  All five boxes accept an optional `title:`. Keep one colour per type of
  content in every deck, so students learn to recognise them.
]

= Mathematics
Equations typeset with Typst.

== Distances between instances

#grid(
  columns: (1fr, 1fr),
  column-gutter: 2em,
  [
    *Euclidean* (the default in KNN)
    $ d(bold(x), bold(x)') = sqrt(sum_(j=1)^d (x_j - x'_j)^2) $

    *Manhattan*
    $ d(bold(x), bold(x)') = sum_(j=1)^d abs(x_j - x'_j) $
  ],
  [
    *Min-max scaling* puts every attribute in $[0, 1]$:
    $ x'_j = (x_j - min(x_j)) / (max(x_j) - min(x_j)) $

    #pitfall[
      Compute $min$ and $max$ on the *training* partition only, then apply
      them to the test partition.
    ]
  ],
)

== Formulas with their notation

#grid(
  columns: (1fr, 1fr),
  column-gutter: 2em,
  align: horizon,
  [
    *Standardisation*
    $ x'_j = (x_j - macron(x)_j) / sigma_j $
  ],
  notation(
    ($x_j$, [value of attribute $j$ in an instance]),
    ($macron(x)_j$, [mean of attribute $j$ in the training data]),
    ($sigma_j$, [its standard deviation]),
  ),
)

#v(0.8em)
#tnote[
  `#notation(...)` lists what each symbol means. Every formula gets one:
  the handout has to make sense without the lecturer.
]

== Annotated formula: entropy

$ H(S) = - sum_(c in "classes") underbrace(p_c, "proportion of class" c) log_2 p_c $

#v(0.3em)

#example(title: [Play tennis dataset: 9 _yes_, 5 _no_])[
  $ H(S) = -9/14 log_2 9/14 - 5/14 log_2 5/14 = #hl[$0.940$] "bits" $
  Splitting on _Sky_ leaves an average entropy of $0.694$ bits, so its
  *information gain* is $0.940 - 0.694 = 0.246$ bits.
]

= Data and code
Datasets and code snippets.

== A dataset, its target and a new instance

#grid(
  columns: (1.5fr, 1fr),
  column-gutter: 1.4em,
  align: horizon,
  data-table(
    ([Sky], [Temperature], [Humidity], [Wind], [Play tennis]),
    (
      ([Sunny], [85], [85], [No], [No]),
      ([Sunny], [80], [90], [Yes], [No]),
      ([Overcast], [83], [86], [No], [Yes]),
      ([Rainy], [70], [96], [No], [Yes]),
      ([Rainy], [68], [80], [No], [Yes]),
      ([Rainy], [65], [70], [Yes], [No]),
      ([Sunny], [75], [70], [Yes], [#unknown]),
    ),
    target: 4,
    highlight-rows: (6,),
  ),
  [
    #set text(size: size.sm)
    - Columns 1 to 4: *attributes* (inputs, features)
    - Last column: *response* (target, class)
    - Highlighted row: a #alert[new instance] whose class we must predict
    #v(0.3em)
    #small[First 6 of the 14 instances. Source: @quinlan1986induction.]
  ],
)

// The output on the right was produced by running the snippet. If you
// change the code, run it again and paste the new output.

== Code with output

#grid(
  columns: (2.2fr, 1fr),
  column-gutter: 1em,
  ```python
  from sklearn.datasets import make_moons
  from sklearn.model_selection import KFold
  from sklearn.model_selection import cross_val_score
  from sklearn.neighbors import KNeighborsClassifier

  X, y = make_moons(160, noise=0.33, random_state=4)
  cv = KFold(5, shuffle=True, random_state=0)

  for k in (1, 15):
      knn = KNeighborsClassifier(n_neighbors=k)
      s = cross_val_score(knn, X, y, cv=cv)
      print(f"k={k:>2}: {s.mean():.3f} +/- {s.std():.3f}")
  ```,
  [
    #code-file("output", ```text
    k= 1: 0.838 +/- 0.031
    k=15: 0.887 +/- 0.042
    ```)
    #v(0.6em)
    #tnote[
      Output copied from running the snippet with scikit-learn
      @pedregosa2011sklearn. Fixed seeds make it reproducible, and the same
      data generates the KNN figure in "Two columns" (rules 6 and 9 in
      @sandve2013reproducible).
    ]
  ],
)

= Diagrams and figures
Vector diagrams and figures generated from code.

== The supervised learning workflow

#align(center, ml-workflow(highlight: "model", algorithm: [KNN]))

#v(0.6em)

#tnote[
  Rework of the supervised learning diagram used throughout the course.
  `#ml-workflow(highlight: "model")` highlights one stage: `"data"`,
  `"algorithm"`, `"model"`, `"new"` or `"prediction"`.
]

== Decision trees, drawn from a nested structure

#grid(
  columns: (1.2fr, 1fr),
  column-gutter: 1em,
  align: horizon,
  align(center, tree-diagram((
    test: [Sky?],
    branches: (
      ([Sunny], (
        test: [Humidity?],
        branches: (([$<= 77.5$], (leaf: [Yes])), ([$> 77.5$], (leaf: [No], positive: false))),
      )),
      ([Overcast], (leaf: [Yes])),
      ([Rainy], (
        test: [Wind?],
        branches: (([Yes], (leaf: [No], positive: false)), ([No], (leaf: [Yes]))),
      )),
    ),
  ))),
  fig(
    image("/figures/out/impurity_measures.svg", width: 100%),
    caption: [Impurity measures for a two-class node.],
  ),
)

#v(0.4em)
#tnote[
  Figures are designed at their final size on the slide, so lines and text
  stay legible when projected (rule 3 in @rougier2014figures).
]

// Fold scores from the same run as the snippet in "Code with output".

== Cross-validation, fold by fold

#kfold(k: 5, scores: ([0.906], [0.906], [0.812], [0.875], [0.938]))

#v(0.8em)

#grid(
  columns: (auto, 1fr),
  column-gutter: 1.5em,
  align: horizon,
  big-number([0.887], [mean accuracy, KNN with $k = 15$]),
  [
    Each instance is used for testing *exactly once*. The final estimate is
    the average over the 5 iterations.
  ],
)

#v(0.6em)
#tnote[`#kfold(k: 5, current: 2)` shows a single iteration, useful to explain the procedure step by step.]

== Pipelines

#align(center, pipeline-diagram((
  ([Imputer], "transformer"),
  ([Scaler], "transformer"),
  ([Feature selection], "transformer"),
  ([KNN], "estimator"),
)))

#v(0.8em)

#keyidea[
  Every transformer is *fitted on the training partition only*. Wrapping the
  whole chain in a `Pipeline` guarantees this, also inside cross-validation,
  so no information from the test folds leaks into preprocessing.
]

= Interaction and emphasis
Demos, key figures, focus and wrap-up.

== Interactive demo card

#demo-card(
  "https://demos.mlfbdm.example/knn",
  title: [KNN: move the new instance, change $k$],
)[
  Drag the grey point and watch its $k$ nearest neighbours vote. Increase $k$
  until the prediction changes: where does it happen, and why?
]

#v(0.6em)
#tnote[
  QR code generated from the URL when compiling the slides. Set the final
  URL of each demo before publishing. The current URL is not valid, only an
  example.
]

== Key figures

#grid(
  columns: (1fr, 1fr, 1fr),
  column-gutter: 1em,
  align: center,
  big-number([30%], [final exam]),
  big-number([70%], [assignments \ (in groups of two)]),
  big-number([50%], [overall mark \ needed to pass], color: accent),
)

#v(1em)
#tnote[
  Keep it to two or three figures per slide. An item that stands out is
  remembered better, but only if few items stand out (isolation effect
  @hunt1995distinctiveness).
]

#focus-slide[
  A model that memorises the training data \
  has learnt nothing about the future.
]

== Summary

#takeaways(
  [KNN predicts from the $k$ closest training instances: the *model is the data*.],
  [Scale attributes before computing distances, fitting the scaler on training data only.],
  [Choose $k$ with *cross-validation*, never on the test partition.],
)

// The list is generated from references/mlfbdm.bib: only entries cited
// with @key somewhere in this deck appear, numbered in order of appearance.

== References

#references(bibliography("/references/mlfbdm.bib", title: none, style: "ieee"))

#closing-slide(
  name: [Lisardo Prieto González],
  email: "lpgonzal@inf.uc3m.es",
  photo: "/assets/people/lpgonzal.jpg",
)[Machine Learning for Business Decision Making]
