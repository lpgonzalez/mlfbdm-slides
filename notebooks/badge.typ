// SPDX-FileCopyrightText: 2026 Lisardo Prieto González
// SPDX-License-Identifier: CC-BY-NC-SA-4.0
//
// Label of a callout in the notebooks ("GOOD PRACTICE", "CAREFUL", "NOTE"):
// a small SVG with the colours of the slides. Colab removes every colour
// from the text of a notebook, but shows images, so the colour goes in the
// label and the advice itself stays as plain text. Built by
// `python build.py notebooks` with the label and colour as inputs. Typst
// writes the letters as shapes, so the label looks the same on any computer,
// with or without the font installed.

#import "/template/theme/tokens.typ": *

#let label = sys.inputs.at("label", default: "NOTE")
#let fill = rgb(sys.inputs.at("fill", default: "#000E78"))

#set page(width: auto, height: auto, margin: 0pt, fill: none)
#box(fill: fill, radius: 2.5pt, inset: (x: 6pt, y: 4.2pt),
  text(font: font-body, size: 10pt, weight: "bold", tracking: 0.08em, fill: white, upper(label)))
