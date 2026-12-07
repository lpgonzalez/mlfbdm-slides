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
