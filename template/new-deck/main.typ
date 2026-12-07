// SPDX-FileCopyrightText: 2026 Lisardo Prieto González
// SPDX-License-Identifier: CC-BY-NC-SA-4.0
//
// Starting point for a new deck. Copy this folder to decks/NN-topic/ and
// build it with:  python build.py deck NN-topic
// The template catalogue (template/catalog) shows every component.

#import "/template/theme/uc3m-slides.typ": *
#import "/decks/course.typ": course-roadmap, cover-author, cover-institution

#show: uc3m-theme.with(
  short-title: [Short title for the footer],
  // Topics of the session, for the PDF metadata (the course ones are added
  // automatically).
  keywords: ("topic one", "topic two"),
  config-info(
    title: [Lecture title],
    subtitle: [One-line description of what students will learn],
    author: cover-author,
    institution: cover-institution,
    // No date: the decks are reused year after year. For a one-off talk,
    // add `date: datetime.today()` and `config-common(datetime-format:
    // "[month repr:long] [year]")`.
  ),
)

#title-slide()

// Where this session sits in the course. `current` counts from 0.

== Where we are

#roadmap(
  (
    [Introduction to machine learning],
    ([Basic models for classification and regression], ([KNN], [Decision trees])),
    [Methodology: evaluation, tuning, pipelines],
    [Advanced models: SVMs, ensembles],
    [Preprocessing: feature selection and generation],
    [Imbalanced learning],
  ),
  current: 1,
)

= First section
Optional one-line introduction shown on the section slide.

== First slide

- One idea per slide
- Short bullets, no full paragraphs

// End every session with two or three take-aways.

== Summary

#takeaways(
  [First thing to remember.],
  [Second thing to remember.],
)

// If the deck cites anything (@key), add the references slide here, as in the
// catalogue. Without citations it would be empty, so it is left out.

#closing-slide(
  name: [Lisardo Prieto González],
  email: "lpgonzal@inf.uc3m.es",
  photo: "/assets/people/lpgonzal.jpg",
)[Machine Learning for Business Decision Making]
