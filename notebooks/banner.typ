// SPDX-FileCopyrightText: 2026 Lisardo Prieto González
// SPDX-License-Identifier: CC-BY-NC-SA-4.0
//
// Banner at the top of each notebook: the cover of the slides in a strip.
// Built by `python build.py notebooks`, with the topic and title as inputs
// (taken from the first heading of the notebook). By hand, from the root of
// the repository:
//   typst compile --root . --input topic=02.1 --input title="Basic concepts and KNN" notebooks/banner.typ banner.svg

#import "/template/theme/uc3m-slides.typ": *

#let topic = sys.inputs.at("topic", default: "00")
#let title = sys.inputs.at("title", default: [Notebook title])

#set page(width: 24cm, height: 5.2cm, margin: 0pt, fill: uc3m-blue)
#set text(font: font-body, fill: white, size: 13pt)

// The same dotted pattern as the cover of the slides, on the right.
#place(top + left, _dots-pattern(n: 80, seed: 3, x0: 0.6))
#pad(x: 1.1cm, y: 0.8cm, {
  // Logo, course name and then the topic, from small to large.
  image("/template/logos/uc3m-name-1line-white.svg", height: 0.42cm)
  v(0.45cm)
  text(size: 8.5pt, weight: "semibold", tracking: 0.12em, fill: uc3m-blue-soft,
    upper[Machine Learning for Business Decision Making #h(0.6em) · #h(0.6em) Notebook])
  v(0.25cm)
  text(font: font-title, weight: "medium", size: 24pt)[#topic #h(0.35em) #title]
})
