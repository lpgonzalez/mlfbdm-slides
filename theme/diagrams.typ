// SPDX-FileCopyrightText: 2026 Lisardo Prieto González
// SPDX-License-Identifier: MIT
//
// Diagrams that come up again and again in the course, drawn as vectors
// with the Fletcher package so they always look the same:
//   ml-workflow       training data, algorithm, model, prediction
//   kfold             cross-validation folds
//   pipeline-diagram  preprocessing steps followed by an estimator
//   tree-diagram      a decision tree from a nested description

#import "@preview/fletcher:0.5.8" as fletcher: diagram, node, edge
#import "tokens.typ": *

// Shared look for boxes: highlighted (solid blue) or normal (outlined).
// The shape is always given explicitly: left to itself, Fletcher turns
// boxes that are nearly square into circles.
#let _box(active, shape: rect) = (
  shape: shape,
  fill: if active { uc3m-blue } else { paper },
  stroke: 1pt + if active { uc3m-blue } else { uc3m-blue-mid.lighten(30%) },
  corner-radius: 5pt,
  inset: 0.55em,
)

#let _label(active, body) = text(
  size: 0.85em,
  weight: if active { "semibold" } else { "regular" },
  fill: if active { white } else { ink },
  body,
)

#let _arrows = (edge-stroke: 1pt + uc3m-blue-mid, mark-scale: 80%)

// A tiny table glyph standing for "a dataset".
#let _table-icon(color) = grid(
  columns: (0.55em,) * 3,
  rows: (0.32em,) * 4,
  gutter: 1.2pt,
  ..range(12).map(i => box(
    width: 100%,
    height: 100%,
    fill: if i < 3 { color } else { color.transparentize(70%) },
  )),
)

// ---------------------------------------------------------------------------
// Supervised learning workflow
// ---------------------------------------------------------------------------

/// - highlight: stage to highlight: "data", "algorithm", "model", "new",
///   "prediction", or none.
/// - algorithm: label for the algorithm box, e.g. [KNN] or [Decision tree].
#let ml-workflow(highlight: none, algorithm: [ML algorithm], model: [Model], prediction: [Prediction]) = {
  let on(stage) = highlight == stage
  diagram(
    spacing: (2.6em, 1.6em),
    .._arrows,
    node(
      (0, 0),
      stack(spacing: 0.4em, _table-icon(if on("data") { white } else { uc3m-blue }), _label(on("data"))[Training data]),
      .._box(on("data")),
      name: <data>,
    ),
    node((1, 0), _label(on("algorithm"), algorithm), .._box(on("algorithm"), shape: fletcher.shapes.pill), name: <algo>),
    node((2, 0), _label(on("model"), model), .._box(on("model"), shape: fletcher.shapes.hexagon), name: <model>),
    node((2, 1), _label(on("new"))[New instance], .._box(on("new")), name: <new>),
    node((3, 0), _label(on("prediction"), prediction), .._box(on("prediction")), name: <pred>),
    edge(<data>, <algo>, "-|>"),
    edge(<algo>, <model>, "-|>", text(size: size.xs, fill: ink-muted)[learns]),
    edge(<new>, <model>, "-|>"),
    edge(<model>, <pred>, "-|>"),
  )
}

// ---------------------------------------------------------------------------
// k-fold cross-validation
// ---------------------------------------------------------------------------

/// - k: number of folds.
/// - current: iteration to show (counting from 1), or none to show them all.
/// - scores: optional score per iteration, shown on the right.
#let kfold(k: 5, current: none, scores: none) = {
  let fold(f, test) = box(
    width: 100%,
    height: 1.6em,
    radius: 2pt,
    fill: if test { accent } else { uc3m-blue-tint },
    stroke: if not test { 0.6pt + uc3m-blue-soft },
    align(center + horizon, text(
      weight: "semibold",
      fill: if test { white } else { uc3m-blue },
      if test [Test] else [Train],
    )),
  )
  let iteration(it) = (
    text(fill: ink-muted)[Iter. #it],
    grid(columns: (1fr,) * k, column-gutter: 2pt, ..range(1, k + 1).map(f => fold(f, f == it))),
    if scores != none { text(weight: "semibold", scores.at(it - 1)) },
  )

  set text(size: size.xs)
  grid(
    columns: (auto, 1fr, auto),
    column-gutter: 0.6em,
    row-gutter: 0.35em,
    align: horizon,
    ..(if current == none { range(1, k + 1) } else { (current,) }).map(iteration).flatten(),
  )
}

// ---------------------------------------------------------------------------
// Preprocessing pipeline
// ---------------------------------------------------------------------------

/// - steps: array of (name, kind), where kind is "transformer" or
///   "estimator". The estimator is drawn solid, like in the workflow diagram.
#let pipeline-diagram(steps) = diagram(
  spacing: (1.6em, 1em),
  .._arrows,
  node((0, 0), _label(false)[Data], .._box(false)),
  ..steps.enumerate().map(((i, (name, kind))) => {
    let est = kind == "estimator"
    node(
      (i + 1, 0),
      _label(est, name),
      fill: if est { uc3m-blue } else { uc3m-blue-tint },
      stroke: 1pt + uc3m-blue,
      corner-radius: 5pt,
      inset: 0.55em,
    )
  }),
  ..range(steps.len()).map(i => edge((i, 0), (i + 1, 0), "-|>")),
)

// ---------------------------------------------------------------------------
// Decision tree
// ---------------------------------------------------------------------------
// Describe the tree as nested dictionaries:
//   internal node:  (test: [Sky?], branches: (([Sunny], subtree), ...))
//   leaf:           (leaf: [Yes])  or  (leaf: [No], positive: false)
// Layout is automatic: every leaf gets its own column and each internal node
// sits centred over its leaves.

#let _leaves(t) = if "leaf" in t { 1 } else { t.branches.map(b => _leaves(b.at(1))).sum() }

#let _tree-nodes(t, x0, depth) = {
  let here = (x0 + (_leaves(t) - 1) / 2, depth)

  if "leaf" in t {
    return (node(
      here,
      text(size: 0.8em, weight: "bold", fill: white, t.leaf),
      fill: if t.at("positive", default: true) { sem.example.main } else { accent },
      corner-radius: 3pt,
      inset: 0.45em,
    ),)
  }

  let out = (node(
    here,
    text(size: 0.8em, weight: "semibold", fill: uc3m-blue, t.test),
    fill: uc3m-blue-tint,
    stroke: 1pt + uc3m-blue,
    shape: fletcher.shapes.pill,
    inset: 0.5em,
  ),)
  let x = x0
  for (label, sub) in t.branches {
    let w = _leaves(sub)
    out.push(edge(
      here,
      (x + (w - 1) / 2, depth + 1),
      "-",
      text(size: size.xs, fill: ink-muted, label),
      label-side: center,
      label-fill: paper,
      label-pos: 0.55,
    ))
    out += _tree-nodes(sub, x, depth + 1)
    x += w
  }
  out
}

/// Draws a decision tree (see the format above).
#let tree-diagram(t, spacing: (1.6em, 3.2em)) = diagram(
  spacing: spacing,
  edge-stroke: 0.9pt + uc3m-blue-mid,
  .._tree-nodes(t, 0, 0),
)
