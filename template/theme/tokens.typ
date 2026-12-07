// SPDX-FileCopyrightText: 2026 Lisardo Prieto González
// SPDX-License-Identifier: MIT
//
// Design tokens: every colour, font, size and spacing value the theme uses.
// If you want to change how the slides look, start here. The other theme
// files only refer to these names, never to raw values.

// ---------------------------------------------------------------------------
// Colour
// ---------------------------------------------------------------------------

// The UC3M corporate blue. The graphic standards manual gives it only as
// PANTONE Reflex Blue; the RGB value comes from the official logo file
// (acronimo_nombre1l.pdf, Dec. 2025), which defines that spot colour with
// an RGB alternate of (0, 0.0549, 0.4706).
#let uc3m-blue = rgb("#000E78")

// Lighter and darker blues derived from it. None of these is a brand
// colour; they support the content (secondary text, boxes, inline code).
#let uc3m-blue-dark = rgb("#00094F")
#let uc3m-blue-mid = rgb("#3D4AA8")
#let uc3m-blue-soft = rgb("#C9CDEB") // secondary text on a blue background
#let uc3m-blue-tint = rgb("#EEF0FA") // very light fill for boxes

// Neutrals. Every text colour below reaches at least 4.5:1 against white,
// the WCAG 2.2 AA minimum for normal-size text.
#let ink = rgb("#1B1E33") // body text
#let ink-muted = rgb("#5A5F78") // captions, secondary text
#let ink-faint = rgb("#6E738B") // footer, labels
#let rule = rgb("#DCDFEA") // hairlines and borders (decoration, not text)
#let paper = rgb("#FFFFFF")
#let paper-alt = rgb("#F5F6FA") // code blocks, zebra rows

// Emphasis for #alert and the target column of a dataset: a darkened
// vermilion that stands out against the blue and still passes AA.
#let accent = rgb("#B3470A")

// Highlighter yellow, for #hl and the "new instance" row of a table.
#let marker = rgb("#FFE8A3")
#let marker-soft = rgb("#FFF4D6")
// Dataset names on a blue background (#ds on blue slides and table
// headers): a light tint of the example green. Contrast 10.3:1 on
// uc3m-blue, above the 7:1 of WCAG AAA.
#let ds-on-dark = rgb("#7FE3C4")

// One colour pair per kind of box. Keep them fixed across all decks so
// students learn what each colour means.
#let sem = (
  definition: (main: uc3m-blue, tint: uc3m-blue-tint),
  keyidea: (main: rgb("#6B2C91"), tint: rgb("#F4EEF8")),
  example: (main: rgb("#00735A"), tint: rgb("#E8F4F0")),
  pitfall: (main: accent, tint: rgb("#FBEFE7")),
  think: (main: rgb("#8A5A00"), tint: rgb("#FBF3E2")),
)

// Okabe-Ito palette for data (classes, series). Readable with the common
// types of colour blindness. The first two are the most distinct pair, so
// use them for binary problems. Same values as figures/src/_common.py.
#let data-colors = (
  rgb("#0072B2"), // blue
  rgb("#E69F00"), // orange
  rgb("#009E73"), // bluish green
  rgb("#CC79A7"), // reddish purple
  rgb("#56B4E9"), // sky blue
  rgb("#D55E00"), // vermilion
)

// ---------------------------------------------------------------------------
// Fonts
// ---------------------------------------------------------------------------

// Titles use Futura, the UC3M corporate typeface. It is a commercial font
// and is not in the repository (see fonts/futura/README.txt). build.py
// passes `--input futura=false` when the files are missing, and titles then
// use Source Sans 3; leaving Futura in the list would only add a warning
// per title.
#let font-title = if sys.inputs.at("futura", default: "true") == "true" {
  ("Futura Std", "Source Sans 3")
} else {
  ("Source Sans 3",)
}
#let font-body = ("Source Sans 3",)
#let font-mono = ("JetBrains Mono",)
#let font-math = ("New Computer Modern Math",)

// ---------------------------------------------------------------------------
// Type scale
// ---------------------------------------------------------------------------
// A modular scale with ratio 1.25 (a "major third") around a 20 pt body.
// Picking sizes only from this list keeps the hierarchy consistent: each
// step is visibly different from the next, and nothing ends up at 0.92em
// because it happened to fit once. Values in pt at the default base size.

#let base-size = 20pt

#let size = (
  xs: 0.64em, // 12.8 pt  labels, kickers, footer, notes, references
  sm: 0.8em, // 16 pt     secondary text, tables, captions
  base: 1em, // 20 pt     body text
  lg: 1.25em, // 25 pt    slide titles
  xl: 1.563em, // 31 pt   focus slides
  xxl: 1.953em, // 39 pt  cover and section titles
  huge: 2.441em, // 49 pt closing title, key figures
  display: 3.052em, // 61 pt section numbers
)

// Monospaced glyphs look about a step bigger than sans glyphs at the same
// size, so code sits a little under the body size.
#let code-size = 0.75em

// Kickers and box labels are set in uppercase with a little letter
// spacing, which keeps them readable at the smallest size.
#let label-tracking = 0.08em

// ---------------------------------------------------------------------------
// Spacing
// ---------------------------------------------------------------------------

#let space = (
  xs: 0.25em,
  sm: 0.5em,
  md: 0.75em,
  lg: 1em,
  xl: 1.5em,
)

#let radius = 4pt
