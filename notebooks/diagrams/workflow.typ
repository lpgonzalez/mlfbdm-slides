// SPDX-FileCopyrightText: 2026 Lisardo Prieto González
// SPDX-License-Identifier: CC-BY-NC-SA-4.0
//
// The workflow map of the end of 03.2, for its notebook. The drawing is the
// same component the slide uses (course-workflow in decks/course.typ), so
// both always match. Built by `python build.py notebooks` as
// images/diagram-workflow.svg.

#import "/decks/course.typ": course-workflow
#import "/template/theme/tokens.typ": *

// White page: the image must read well on dark notebook themes too.
#set page(width: auto, height: auto, margin: 0.6em, fill: white)
#set text(font: font-body, size: 20pt, fill: ink)
#course-workflow()
