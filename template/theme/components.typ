// SPDX-FileCopyrightText: 2026 Lisardo Prieto González
// SPDX-License-Identifier: MIT
//
// Building blocks for slide content: boxes, code, data tables, demo cards,
// the course roadmap, key figures, references and a few small helpers.
// Every one of them appears in decks/00-template-catalog, so that deck is
// the quickest way to see what each looks like and how it is called.

#import "@preview/tiaoma:0.3.0"
#import "tokens.typ": *

// Uppercase label with letter spacing (box labels, "TRY IT YOURSELF"...).
#let label-text(body, fill: ink-faint, size: size.xs) = text(
  size: size,
  weight: "bold",
  tracking: label-tracking,
  fill: fill,
  upper(body),
)

// ---------------------------------------------------------------------------
// Boxes
// ---------------------------------------------------------------------------
// Five kinds, one colour each (see `sem` in tokens.typ). Use them for what
// their name says and nothing else, or the colours stop meaning anything.

#let _callout(kind, label, title, body) = {
  let c = sem.at(kind)
  block(
    width: 100%,
    fill: c.tint,
    stroke: (left: 3.5pt + c.main),
    inset: (x: 0.85em, top: 0.6em, bottom: 0.7em),
    radius: (right: radius),
    breakable: false,
    {
      block(below: 0.8em, {
        label-text(label, fill: c.main)
        if title != none {
          h(space.sm)
          text(size: 0.9em, weight: "semibold", fill: c.main, title)
        }
      })
      body
    },
  )
}

/// A formal definition.
#let definition(title: none, body) = _callout("definition", "Definition", title, body)
/// The one thing students should take away.
#let keyidea(title: none, body) = _callout("keyidea", "Key idea", title, body)
/// A concrete case.
#let example(title: none, body) = _callout("example", "Example", title, body)
/// A common mistake.
#let pitfall(title: none, body) = _callout("pitfall", "Pitfall", title, body)
/// A question for the class.
#let think(title: none, body) = _callout("think", "Think", title, body)

// ---------------------------------------------------------------------------
// Code
// ---------------------------------------------------------------------------

// Frame for code blocks. The theme applies it to every ```lang ... ``` block
// automatically, so you never call it yourself. The language name goes in
// the top right corner, except for plain text.
#let code-frame(it) = block(
  width: 100%,
  fill: paper-alt,
  stroke: 0.6pt + rule,
  radius: radius,
  inset: (x: 0.8em, y: 0.65em),
  breakable: false,
  {
    if it.lang not in (none, "text") {
      place(top + right, dx: 0.35em, dy: -0.4em, label-text(it.lang))
    }
    set par(leading: 0.5em)
    it
  },
)

/// A code block with a file name tab, e.g. a script or its output.
///   #code-file("output", ```text ... ```)
#let code-file(name, code) = block(width: 100%, breakable: false, {
  block(
    fill: uc3m-blue,
    inset: (x: 0.8em, y: 0.35em),
    radius: (top: radius),
    spacing: 0pt,
    text(font: font-mono, size: size.xs, fill: white, name),
  )
  block(
    width: 100%,
    spacing: 0pt,
    fill: paper-alt,
    stroke: (rest: 0.6pt + rule, top: none),
    radius: (bottom: radius, top-right: radius),
    inset: (x: 0.8em, y: 0.65em),
    {
      set par(leading: 0.5em)
      // The <bare> label tells the theme not to wrap this one in code-frame.
      [#raw(code.text, lang: code.lang, block: true) <bare>]
    },
  )
})

// ---------------------------------------------------------------------------
// Data tables
// ---------------------------------------------------------------------------

/// A small dataset, with the target column in the accent colour.
/// - header: column names.
/// - rows: one array of cells per instance.
/// - target: index of the target (response) column, or none.
/// - highlight-rows: rows to highlight, counting from 0 (e.g. a new instance).
/// True while drawing on a blue background (blue slides, table headers):
/// `#ds` then adds a white outline.
#let on-dark = state("uc3m-on-dark", false)

/// Centred on the slide. `prose: true` left-aligns every column, for
/// tables of words rather than numbers.
#let data-table(header, rows, target: none, highlight-rows: (), prose: false) = align(center, {
  set text(size: size.sm)
  table(
    columns: header.len(),
    align: (x, _) => if prose or x == 0 { left } else { center },
    fill: (x, y) => {
      if y == 0 { if x == target { accent } else { uc3m-blue } }
      else if (y - 1) in highlight-rows { marker-soft }
      else if x == target { sem.pitfall.tint }
      else if calc.even(y) { paper-alt }
      else { paper }
    },
    stroke: (_, y) => (bottom: if y > 0 { 0.5pt + rule }),
    table.header(..header.map(h => {
      on-dark.update(true)
      text(fill: white, weight: "semibold", h)
      on-dark.update(false)
    })),
    ..rows.flatten(),
  )
})

/// The "?" in the cell the model has to predict.
#let unknown = text(fill: accent, weight: "bold", "?")

// ---------------------------------------------------------------------------
// Interactive demos
// ---------------------------------------------------------------------------

/// Card linking a web demo: what to try, a clickable link and a QR code for
/// phones. The QR code is generated from the URL at compile time.
#let demo-card(url, title: [Interactive demo], body) = block(
  width: 100%,
  stroke: 1pt + uc3m-blue,
  radius: 6pt,
  clip: true,
  breakable: false,
  grid(
    columns: (1fr, auto),
    fill: (x, _) => if x == 1 { uc3m-blue-tint },
    inset: (x, _) => if x == 0 { (x: 1em, y: 0.9em) } else { 0.8em },
    align: (x, _) => if x == 1 { center + horizon } else { left + top },
    {
      block(below: 0.45em, label-text([Try it yourself], fill: uc3m-blue))
      block(below: 0.7em, text(font: font-title, weight: "medium", size: 1.1em, fill: uc3m-blue, title))
      text(size: 0.85em, body)
      v(0.6em, weak: true)
      text(size: size.xs, link(url, url))
    },
    tiaoma.qrcode(url, options: (fg-color: uc3m-blue, bg-color: uc3m-blue-tint), width: 3.2cm),
  ),
)

// ---------------------------------------------------------------------------
// Course roadmap
// ---------------------------------------------------------------------------

/// The syllabus with the current block highlighted, past blocks in grey and
/// upcoming ones fainter.
/// - items: one entry per block; either a title, or (title, (subtopics...)).
/// - current: index of the current block, counting from 0.
#let roadmap(items, current: 0) = {
  let row(i, it) = {
    let (title, subs) = if type(it) == array { it } else { (it, ()) }
    let done = i < current
    let now = i == current

    let badge = box(
      width: 1.5em,
      height: 1.5em,
      radius: 50%,
      fill: if now { uc3m-blue } else if done { uc3m-blue-tint },
      stroke: if not (now or done) { 0.8pt + rule },
      align(center + horizon, text(
        size: 0.8em,
        weight: "bold",
        fill: if now { white } else if done { uc3m-blue } else { ink-faint },
        str(i + 1),
      )),
    )

    let label = if now {
      block(fill: uc3m-blue-tint, inset: (x: 0.6em, y: 0.45em), radius: radius, width: 100%, {
        label-text([You are here], fill: accent)
        linebreak()
        text(weight: "bold", fill: uc3m-blue, title)
        if subs.len() > 0 {
          linebreak()
          text(size: 0.85em, fill: ink-muted, subs.join[#h(0.25em)|#h(0.25em)])
        }
      })
    } else {
      text(fill: if done { ink-muted } else { ink-faint }, title)
    }

    (align(horizon, badge), align(horizon, label))
  }

  set text(size: 0.82em)
  grid(
    columns: (auto, 1fr),
    column-gutter: 0.7em,
    row-gutter: space.sm,
    ..items.enumerate().map(((i, it)) => row(i, it)).flatten(),
  )
}

// ---------------------------------------------------------------------------
// Key figures and summaries
// ---------------------------------------------------------------------------

/// A large number with a label underneath. Meant for the two or three
/// figures per deck that students really need to remember.
#let big-number(value, label, color: uc3m-blue) = stack(
  dir: ttb,
  spacing: 0.45em,
  text(
    font: font-title,
    weight: "medium",
    size: size.huge,
    fill: color,
    top-edge: "cap-height",
    bottom-edge: "baseline",
    value,
  ),
  text(size: size.sm, fill: ink-muted, label),
)

/// Numbered take-away cards for the summary slide.
#let takeaways(..items) = stack(
  dir: ttb,
  spacing: 0.55em,
  ..items.pos().enumerate().map(((i, it)) => block(
    width: 100%,
    stroke: (left: 3pt + uc3m-blue),
    fill: uc3m-blue-tint,
    inset: (x: 0.8em, y: 0.55em),
    radius: (right: radius),
    grid(
      columns: (2em, 1fr),
      align: horizon,
      text(font: font-title, weight: "medium", size: 1.2em, fill: uc3m-blue, str(i + 1)),
      it,
    ),
  )),
)

// ---------------------------------------------------------------------------
// References
// ---------------------------------------------------------------------------

/// Reference list. Normally you pass it the shared bibliography:
///   #references(bibliography("/references/mlfbdm.bib", title: none, style: "ieee"))
/// Hand-written entries also work: #references([...], [...])
#let references(..entries) = {
  // US English gives the double quotes and "ed." that IEEE style expects.
  set text(size: size.xs, region: "us")
  set par(leading: 0.45em)
  set block(spacing: 0.6em)
  show link: set text(fill: ink-muted)
  // Plain hyphen in page ranges (81-106) instead of an en dash.
  show "\u{2013}": "-"
  entries.pos().join()
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

/// Secondary text: smaller and grey.
#let small(body) = text(size: size.sm, fill: ink-muted, body)

/// What each symbol of a formula means, next to the formula. Every slide
/// with a formula should have one: whoever reads the handout alone does not
/// have the lecturer to explain it.
///   #notation(($bold(x)$, [an instance]), ($x_j$, [its attribute $j$]))
#let notation(..pairs) = block(
  width: 100%,
  fill: paper-alt,
  radius: radius,
  inset: (x: 0.7em, y: 0.55em),
  {
    block(below: 0.45em, label-text([Notation]))
    set text(size: size.sm)
    set par(leading: 0.45em)
    // One row per symbol, with a hairline between rows, so each meaning is
    // clearly tied to its symbol even when it takes several lines.
    let pairs = pairs.pos()
    table(
      columns: (auto, 1fr),
      column-gutter: 0.6em,
      inset: (x: 0pt, y: 0.42em),
      align: (center + horizon, left + horizon),
      stroke: (_, y) => (top: if y > 0 { 0.5pt + rule }),
      ..pairs.map(((sym, meaning)) => (sym, text(fill: ink-muted, meaning))).flatten(),
    )
  },
)

/// A name from one of the course datasets (Overfit Gym, a district of
/// Gradient Falls, a member or flat identifier), in italics and green, so
/// students can tell it apart from a machine-learning term. Not for
/// literal column names, which go in code (`contract`).
/// On the blue slides (cover, sections, closing) it gets a thin white
/// outline, so the green still stands out on the blue.
/// The name is wrapped in an `emph`, restyled by a show rule that only
/// applies inside this function: PDF bookmarks take the plain text of a
/// title, and `emph` keeps it, while a bare `context` would leave a hole
/// ("the members of" with no "Overfit Gym").
#let ds(body) = {
  show emph: it => context {
    if on-dark.get() {
      // On dark backgrounds the course green is too dark to read (2.7:1 on
      // uc3m-blue): a light tint of the same green, with no outline.
      text(fill: ds-on-dark, style: "italic", weight: "bold", it.body)
    } else {
      text(fill: sem.example.main, style: "italic", it.body)
    }
  }
  emph(body)
}

/// Highlighter pen, for a word or a result inside a formula.
#let hl(body, fill: marker) = box(fill: fill, inset: (x: 0.15em), outset: (y: 0.18em), radius: 2pt, body)

/// A note for other lecturers about how the template works. Fine in the
/// catalogue and in drafts; it is not meant for students.
#let tnote(body) = block(
  width: 100%,
  stroke: (left: 1.5pt + rule),
  inset: (left: 0.7em, y: 0.2em),
  {
    set text(size: size.xs, fill: ink-muted)
    show raw: set text(size: 1.15em)
    label-text(size: 1em)[Note]
    h(0.6em)
    body
  },
)

/// A figure with an optional caption and credit line underneath.
#let fig(body, caption: none, credit: none) = {
  set align(center)
  body
  if caption != none or credit != none {
    v(0.2em, weak: true)
    set text(size: size.xs, fill: ink-muted)
    caption
    if caption != none and credit != none { h(0.4em) }
    if credit != none { text(fill: ink-faint)[(#credit)] }
  }
}
