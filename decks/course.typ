// SPDX-FileCopyrightText: 2026 Lisardo Prieto González
// SPDX-License-Identifier: CC-BY-NC-SA-4.0
//
// The blocks of the course, shared by every deck so that the "Where we are"
// slide is the same everywhere. A deck shows it with, for example:
//   #course-roadmap(1)
// and the introduction shows every block with its topics:
//   #course-overview()

#import "/template/theme/uc3m-slides.typ": *

// Author on the cover of every deck. Set show-author to false to leave the
// cover anonymous (also in the PDF metadata); the closing slide still says
// who gave the session.
#let show-author = true
#let course-author = [Lisardo Prieto González]
#let cover-author = if show-author { course-author } else { none }

// Second and third lines of the cover. There is no date on purpose: the
// decks are reused year after year, and the version of each one is in the
// changelog and the git history.
#let cover-institution = [Computer Science and Engineering Department \ Universidad Carlos III de Madrid]

// (title, topics) of each block, in teaching order.
#let course-blocks = (
  ([Introduction to machine learning], ([Tasks], [Data], [How the course works])),
  ([Basic models and evaluation], ([KNN], [Model evaluation], [Decision trees])),
  ([Methodology], ([Hyper-parameter tuning], [Preprocessing and pipelines])),
  ([Advanced models], ([SVMs], [Bagging and random forests], [Boosting])),
  ([Better data], ([Feature selection], [PCA], [Imbalanced classes])),
  ([Unsupervised learning], ([Clustering],)),
)

/// - current: block of this deck, counting from 0. Its topics are shown
///   under its title.
#let course-roadmap(current) = roadmap(
  course-blocks.enumerate().map(((i, b)) => if i == current { b } else { b.at(0) }),
  current: current,
)

/// Every block with its topics, for the course introduction.
#let course-overview() = {
  set text(size: 0.9em)
  grid(
    columns: (auto, auto, 1fr),
    column-gutter: 0.9em,
    row-gutter: space.sm,
    align: horizon,
    ..course-blocks.enumerate().map(((i, (title, topics))) => (
      box(width: 1.5em, height: 1.5em, radius: 50%, fill: uc3m-blue-tint,
        align(center + horizon, text(size: 0.8em, weight: "bold", fill: uc3m-blue, str(i + 1)))),
      text(weight: "bold", fill: uc3m-blue, title),
      text(fill: ink-muted, topics.join[#h(0.3em)|#h(0.3em)]),
    )).flatten(),
  )
}

/// The whole machine learning workflow of the course, with the topic where
/// each step is taught. The tuning search wraps the whole pipeline
/// (preprocessing + model), and the outer evaluation wraps the search: the
/// two boxes inside each other are the point of the drawing. Used at the
/// end of 03.2 and, as an image, in its notebook.
#let course-workflow() = {
  let tag(topics) = text(size: 0.78em, weight: "regular", fill: ink-muted, topics)
  let step(body, topics, fill: uc3m-blue-tint, ink: uc3m-blue) = block(
    fill: fill, radius: 4pt, inset: (x: 0.65em, y: 0.45em),
    align(center, text(size: size.sm, weight: "semibold", fill: ink, body) + [\ ] + tag(topics)),
  )
  let frame-label(body) = text(size: size.xs, weight: "semibold", fill: uc3m-blue, body)
  diagram(
    spacing: (0.9em, 0.75em),
    edge-stroke: 1pt + uc3m-blue-mid,
    mark-scale: 80%,
    // First row: from the question to the estimate.
    node((1, 1), step[Question, data \ and exploration][01, 02.1], name: <x>),
    node((2.5, 0.25), frame-label[Hyper-parameter search (03.1): tunes every step], name: <sl>),
    node((2, 1), step(fill: sem.think.tint, ink: sem.think.main)[Preprocess \ #text(weight: "regular")[impute, scale, encode]][03.2], name: <p>),
    node((3, 1), step(fill: sem.think.tint, ink: sem.think.main)[Model][02.1 to 04.3], name: <m>),
    node(enclose: (<sl>, <p>, <m>), stroke: 1pt + uc3m-blue-mid, fill: none, corner-radius: 6pt,
      inset: 0.5em, name: <search>),
    node((2.5, -0.45), frame-label[Outer evaluation (02.2, 03.1): estimates the whole method], name: <ol>),
    node(enclose: (<ol>, <search>), stroke: (paint: uc3m-blue, thickness: 1pt, dash: "dashed"),
      corner-radius: 8pt, inset: 0.6em, name: <outer>),
    node((4.6, 1), step[Expected \ performance][02.2, 03.1], name: <e>),
    // Second row: what is delivered.
    node((2, 2.4), step[Final model: \ search on all the data][03.1], name: <f>),
    node((3.3, 2.4), step(fill: accent, ink: white)[Model file \ (artifact)][#text(fill: white.darken(15%))[03.2]], name: <a>),
    node((4.75, 2.4), step[App for \ the users][03.2 extra], name: <app>),
    edge(<x>, <p>, "-|>"),
    edge(<p>, <m>, "-|>"),
    edge(<outer>, <e>, "-|>"),
    edge(<search>, <f>, "-|>"),
    edge(<f>, <a>, "-|>"),
    edge(<a>, <app>, "-|>"),
  )
}
