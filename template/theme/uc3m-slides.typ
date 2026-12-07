// SPDX-FileCopyrightText: 2026 Lisardo Prieto González
// SPDX-License-Identifier: MIT
//
// uc3m-slides: Touying theme for the MLFBDM course slides (UC3M).
//
// A deck needs only this:
//
//   #import "/template/theme/uc3m-slides.typ": *
//   #show: uc3m-theme.with(
//     config-info(title: [...], subtitle: [...], author: [...], date: ...),
//   )
//   #title-slide()
//   = A section          (level 1 heading: section slide)
//   == A slide           (level 2 heading: content slide)
//
// Compile with `python build.py deck <name>`, which also produces the
// handout version (`--input handout=true`): every slide printed once, in its
// final state, with no animation steps.
//
// Corporate identity follows the UC3M graphic standards manual (2022):
// official logos only, never redrawn, in corporate blue or white, and
// never below their minimum sizes (noted next to each one below).

#import "@preview/touying:0.8.0": *
#import "tokens.typ": *
#import "components.typ": *
#import "diagrams.typ": *

// Paths are absolute from the project root, so compile with --root there.
#let _logo(name, variant) = "/template/logos/uc3m-" + name + "-" + variant + ".svg"

#let _handout = sys.inputs.at("handout", default: "false") == "true"

// Horizontal margin, shared by the page and by header and footer.
#let _margin-x = 2.2em

// ---------------------------------------------------------------------------
// Shared pieces
// ---------------------------------------------------------------------------

// The small grey line above each slide title (the section name).
#let _kicker(body, fill: ink-muted) = text(
  size: size.xs,
  weight: "semibold",
  tracking: label-tracking,
  fill: fill,
  upper(body),
)

// Thin progress bar: the part already covered is drawn in `done`.
#let _progress(height: 2pt, done: uc3m-blue, rest: rule) = utils.touying-progress(ratio => grid(
  columns: (ratio * 100%, 1fr),
  rows: height,
  box(width: 100%, height: height, fill: done),
  box(width: 100%, height: height, fill: rest),
))

// Pseudo-random number in [0, 1). Deterministic on purpose: the same input
// always gives the same output, so the PDF does not change between builds.
#let _rand(i, salt) = {
  let v = calc.sin((i * 12.9898 + salt * 78.233) * 1rad) * 43758.5453
  v - calc.floor(v)
}

// Background decoration for the blue slides: a cloud of points from two
// classes (dots and rings) split by a curved decision boundary. A nod to the
// course content. Points fade out towards the left so text stays readable.
// - x0: where the pattern starts, as a fraction of the page width.
#let _dots-pattern(n: 150, seed: 1, x0: 0.5, color: uc3m-blue-soft) = layout(page => {
  let (w, h) = (page.width, page.height)
  let boundary(u) = 0.52 + 0.2 * calc.sin((u * 5.2 + seed) * 1rad)

  for i in range(n) {
    let u = _rand(i, seed)
    let v = _rand(i, seed + 17)
    let r = 2.2pt + 2.2pt * _rand(i, seed + 3)
    let alpha = 100% - calc.pow(u, 1.4) * 55%
    place(
      dx: (x0 + (1 - x0) * u) * w - r,
      dy: v * h - r,
      if v < boundary(u) {
        circle(radius: r, fill: color.transparentize(alpha))
      } else {
        circle(radius: r, stroke: 1pt + color.transparentize(alpha))
      },
    )
  }

  let pts = range(61).map(j => ((x0 + (1 - x0) * j / 60) * w, boundary(j / 60) * h))
  place(curve(
    stroke: (paint: color.transparentize(60%), thickness: 1.2pt, dash: "dashed"),
    curve.move(pts.first()),
    ..pts.slice(1).map(curve.line),
  ))
})

// Common frame for the full-bleed blue slides (cover, sections, closing):
// blue page with no header or footer, the dots pattern, white text.
#let _blue-slide(self, config: (:), freeze: true, pattern: (:), body) = {
  self = utils.merge-dicts(
    self,
    config-common(freeze-slide-counter: freeze),
    config-page(fill: uc3m-blue, margin: 0pt, header: none, footer: none),
    config,
  )
  touying-slide(self: self, {
    set text(fill: white)
    show link: set text(fill: white)
    place(top + left, _dots-pattern(..pattern))
    on-dark.update(true)
    pad(x: 2.4em, y: 2em, body)
    on-dark.update(false)
  })
}

// ---------------------------------------------------------------------------
// Content slide
// ---------------------------------------------------------------------------

/// Regular slide. Its title comes from the `==` heading.
/// - title: use a different title from the heading.
/// - kicker: use a different label above the title (default: the section).
#let slide(
  title: auto,
  kicker: auto,
  align: auto,
  config: (:),
  repeat: auto,
  setting: body => body,
  composer: auto,
  ..bodies,
) = touying-slide-wrapper(self => {
  if align != auto { self.store.align = align }

  let header(self) = std.align(top, pad(top: 0.95em, x: _margin-x, {
    let k = if kicker == auto { utils.display-current-heading(level: 1, numbered: false) } else { kicker }
    // The hidden X keeps the kicker line's height even on slides outside any
    // section, so every title sits at exactly the same height.
    _kicker[#k#hide[X]]
    v(-0.35em)
    set text(font: font-title, weight: "medium", size: size.lg, fill: uc3m-blue)
    let fit = utils.fit-to-width.with(grow: false, 100%)
    if title == auto { utils.display-current-heading(level: 2, numbered: false, setting: fit) } else { fit(title) }
  }))

  let footer(self) = std.align(bottom, {
    set text(size: size.xs, fill: ink-faint)
    _progress(height: 1.5pt)
    pad(x: _margin-x, top: 0.5em, bottom: 0.55em, grid(
      columns: (auto, 1fr, auto),
      align: (left, center, right).map(a => a + horizon),
      // Acronym at 12 pt; the manual's minimum is 4 mm (11.3 pt).
      image(_logo("acronym", "blue"), height: 12pt),
      utils.call-or-display(self, self.store.footer),
      text(fill: ink-muted, weight: "semibold", context [
        #utils.slide-counter.display() / #utils.last-slide-number
      ]),
    ))
  })

  self = utils.merge-dicts(self, config-page(fill: paper, header: header, footer: footer))
  touying-slide(
    self: self,
    config: config,
    repeat: repeat,
    setting: body => {
      show: std.align.with(self.store.align)
      show: setting
      body
    },
    composer: composer,
    ..bodies,
  )
})

// ---------------------------------------------------------------------------
// Cover
// ---------------------------------------------------------------------------

/// Cover slide. Title, subtitle, author, institution and date come from
/// `config-info`; the course name from the theme's `course` argument.
/// - extra: one more line under the date (a group, a room...).
#let title-slide(config: (:), extra: none, ..args) = touying-slide-wrapper(self => {
  let info = self.info + args.named()
  _blue-slide(self, config: config, grid(
    rows: (auto, 1fr, auto),
    // One-line identifier at 15 pt; the manual's minimum is 5 mm (14.2 pt).
    image(_logo("name-1line", "white"), height: 15pt),

    std.align(horizon, block(width: 68%, {
      if self.store.course != none {
        _kicker(self.store.course, fill: uc3m-blue-soft)
        v(0.2em)
      }
      text(font: font-title, weight: "medium", size: size.xxl, info.title)
      if info.subtitle != none {
        v(0.15em)
        text(size: 1.05em, fill: uc3m-blue-soft, info.subtitle)
      }
    })),

    {
      line(length: 30%, stroke: 1.5pt + white)
      v(0.3em)
      set text(size: size.sm)
      let lines = (
        // Typographic hierarchy: title (39 pt) and subtitle first; the author
        // at about a third of the title (14.4 pt, semibold, to be
        // remembered); institution, date and extra lines one step below
        // (12.8 pt, regular, softer colour): context, read once.
        if info.author != none { text(size: 0.9em, weight: "semibold", info.author) },
        if info.institution != none { text(size: 0.8em, fill: uc3m-blue-soft, info.institution) },
        if info.date != none { text(size: 0.8em, fill: uc3m-blue-soft, utils.display-info-date(self)) },
        if extra != none { text(size: 0.8em, fill: uc3m-blue-soft, extra) },
      )
      lines.filter(l => l != none).join(linebreak())
    },
  ))
})

// ---------------------------------------------------------------------------
// Section slide
// ---------------------------------------------------------------------------

/// Created automatically for every `=` heading. Any text between the heading
/// and the first slide of the section is shown as a short introduction.
#let new-section-slide(config: (:), level: 1, body) = touying-slide-wrapper(self => {
  _blue-slide(self, config: config, freeze: false, pattern: (seed: 7, n: 110, x0: 0.58), grid(
    rows: (auto, 1fr, auto),
    image(_logo("acronym", "white"), height: 13pt),

    std.align(horizon, block(width: 70%, {
      context {
        // Section number = visible level-1 headings up to this one.
        let h = utils.current-heading(level: level)
        let n = if h == none { 0 } else { query(heading.where(level: 1, outlined: true).before(h.location())).len() }
        text(
          font: font-title,
          weight: "medium",
          size: size.display,
          fill: uc3m-blue-soft.transparentize(30%),
          if n < 10 { "0" + str(n) } else { str(n) },
        )
      }
      v(-0.6em)
      text(font: font-title, weight: "medium", size: size.xxl, utils.display-current-heading(level: level, numbered: false))
      if body not in (none, []) {
        v(0.3em)
        text(size: 0.95em, fill: uc3m-blue-soft, body)
      }
    })),

    _progress(height: 2pt, done: white, rest: uc3m-blue-mid),
  ))
})

// ---------------------------------------------------------------------------
// Focus slide
// ---------------------------------------------------------------------------

/// One sentence, full screen. Use it sparingly, for the idea of the session.
/// - style: "light" (blue text on a pale tint) or "dark" (white on blue).
#let focus-slide(config: (:), style: "light", align: horizon + center, body) = touying-slide-wrapper(self => {
  let dark = style == "dark"
  self = utils.merge-dicts(
    self,
    config-common(freeze-slide-counter: true),
    config-page(fill: if dark { uc3m-blue } else { uc3m-blue-tint }, margin: 3em, header: none, footer: none),
    config,
  )
  touying-slide(self: self, std.align(align, {
    set text(font: font-title, weight: "medium", size: size.xl, fill: if dark { white } else { uc3m-blue })
    set par(leading: 0.5em)
    body
  }))
})

// ---------------------------------------------------------------------------
// Closing slide
// ---------------------------------------------------------------------------

/// "Questions?" plus the lecturer's contact details.
/// - name, email: shown next to the photo; the email becomes a mailto link.
/// - photo: path to a square photo, cropped to a circle. Without one, the
///   `initials` are shown instead.
/// - body: one more line, e.g. the course name or office hours.
#let closing-slide(
  config: (:),
  title: [Questions?],
  name: none,
  email: none,
  photo: none,
  initials: none,
  body,
) = touying-slide-wrapper(self => {
  let avatar = if photo != none or initials != none {
    box(
      width: 74pt,
      height: 74pt,
      radius: 50%,
      clip: true,
      stroke: 2pt + white,
      fill: uc3m-blue-mid,
      if photo != none {
        image(photo, width: 100%, height: 100%, fit: "cover")
      } else {
        std.align(center + horizon, text(font: font-title, weight: "medium", size: 1.5em, initials))
      },
    )
  }

  let contact = {
    set par(leading: 0.45em)
    let lines = (
      if name != none { text(size: 1.05em, weight: "semibold", name) },
      if email != none { text(size: 0.9em, link("mailto:" + email, email)) },
      if body not in (none, []) { text(size: size.sm, fill: uc3m-blue-soft, body) },
    )
    lines.filter(l => l != none).join(linebreak())
  }

  _blue-slide(self, config: config, pattern: (seed: 11, n: 90, x0: 0.62), grid(
    columns: (100%,),
    rows: (1fr, auto),
    std.align(horizon, {
      text(font: font-title, weight: "medium", size: size.huge, title)
      v(0.9em)
      grid(
        columns: 2,
        column-gutter: if avatar != none { 1em } else { 0pt },
        align: horizon,
        avatar,
        contact,
      )
    }),
    // Three-line identifier at 42 pt; the manual's minimum is 7 mm (19.8 pt).
    std.align(right, image(_logo("name-3lines", "white"), height: 42pt)),
  ))
})

// ---------------------------------------------------------------------------
// Speaker notes page (used by pdfpc and other presenter views)
// ---------------------------------------------------------------------------

#let notes(self: none, ..args) = touying-notes(
  self: self,
  header: self => pad(x: 32pt, y: 16pt, text(
    fill: white,
    font: font-title,
    utils.display-current-heading(depth: self.slide-level),
  )),
  header-fill: uc3m-blue,
  fill: paper,
  ..args,
)

// ---------------------------------------------------------------------------
// Theme
// ---------------------------------------------------------------------------

// Plain text of a piece of content, for the PDF metadata (which only takes
// strings). Good enough for titles: text, spaces, emphasis and the like.
#let _plain(it) = {
  if it == none { return "" }
  if type(it) == str { return it }
  if it.func() == [ ].func() { return " " }
  if it.has("text") { return it.text }
  if it.has("children") { return it.children.map(_plain).join(default: "") }
  if it.has("body") { return _plain(it.body) }
  ""
}

// Keywords every deck gets in its PDF metadata; each deck adds its own.
#let _base-keywords = (
  "Machine Learning",
  "Business Decision Making",
  "MLFBDM",
  "UC3M",
  "Universidad Carlos III de Madrid",
  "slides",
)

/// - course: course name, shown on the cover.
/// - short-title: deck title for the footer, when the full one is too long.
/// - footer: replaces the whole centre of the footer.
/// - align: vertical alignment of slide content (top by default).
/// - keywords: topics of the deck, added to the course keywords in the PDF
///   metadata, e.g. ("k-NN", "cross-validation").
/// - description: summary for the PDF metadata. By default it is built from
///   the title, the subtitle and the course name.
#let uc3m-theme(
  aspect-ratio: "16-9",
  align: top,
  course: [Machine Learning for Business Decision Making],
  short-title: none,
  footer: auto,
  keywords: (),
  description: auto,
  ..args,
  body,
) = {
  // Text. British spelling and quotes, as in the rest of the course.
  set text(size: base-size, font: font-body, fill: ink, lang: "en", region: "gb", hyphenate: false)
  set par(leading: 0.62em)
  set strong(delta: 200)

  // Lists: blue square bullets, a dash for the second level.
  set list(
    marker: (
      text(fill: uc3m-blue, size: 0.8em, baseline: -0.08em, sym.square.filled),
      text(fill: uc3m-blue-mid, sym.dash.en),
      text(fill: ink-muted, sym.circle.small),
    ),
    indent: 0.2em,
    body-indent: 0.55em,
    spacing: space.md,
  )
  set enum(
    numbering: n => text(fill: uc3m-blue, weight: "bold", str(n) + "."),
    indent: 0.1em,
    body-indent: space.sm,
    spacing: space.md,
  )

  show math.equation: set text(font: font-math)

  // Code: our own highlighting colours, a frame around blocks and a light
  // background behind inline code.
  set raw(theme: "code-theme.tmTheme")
  show raw: set text(font: font-mono, size: code-size)
  show raw.where(block: true): it => if it.at("label", default: none) == <bare> { it } else { code-frame(it) }
  show raw.where(block: false): it => box(
    fill: paper-alt,
    inset: (x: 0.22em),
    outset: (y: 0.22em),
    radius: 2pt,
    text(fill: uc3m-blue-dark, it),
  )

  // Links in blue and underlined. Done with `set` rather than a fixed colour
  // so that a slide can override it (the blue slides turn links white).
  show link: set text(fill: uc3m-blue-mid)
  show link: underline.with(offset: 2pt, stroke: 0.6pt)

  set table(stroke: none, inset: (x: 0.55em, y: 0.38em))

  // Default footer centre: "MLFBDM | <deck title>".
  let footer-content = if footer != auto { footer } else {
    self => (
      text(weight: "semibold")[MLFBDM],
      if short-title != none { short-title } else { self.info.title },
    ).join(h(0.6em) + text(fill: rule)[|] + h(0.6em))
  }

  show: touying-slides.with(
    config-page(
      ..utils.page-args-from-aspect-ratio(aspect-ratio),
      header-ascent: 0%,
      footer-descent: 0%,
      // The top margin holds the kicker and the title, plus some air before
      // the content starts.
      margin: (top: 5.2em, bottom: 2.6em, x: _margin-x),
    ),
    config-common(
      slide-fn: slide,
      notes-fn: notes,
      new-section-slide-fn: new-section-slide,
      receive-body-for-new-section-slide-fn: true,
      handout: _handout,
      show-strong-with-alert: false,
      zero-margin-header: true,
      zero-margin-footer: true,
    ),
    config-methods(alert: (self: none, it) => text(fill: accent, weight: "semibold", it)),
    config-colors(
      primary: uc3m-blue,
      primary-light: uc3m-blue-tint,
      secondary: uc3m-blue-mid,
      neutral-lightest: paper,
      neutral-dark: ink-muted,
      neutral-darkest: ink,
    ),
    config-store(align: align, course: course, footer: footer-content),
    ..args,
  )

  // PDF metadata. Touying already writes the title, the author and the date
  // from `config-info`; here we add a description and keywords (shown by PDF
  // viewers as "Subject" and "Keywords", and used by search engines and
  // repositories), and we label the handout so that both files can be told
  // apart in a viewer's title bar. It goes after `touying-slides` so that it
  // takes precedence over Touying's own rule.
  let info = args.pos().fold((:), (acc, c) => acc + c.at("info", default: (:)))
  let title = _plain(info.at("title", default: none))
  let subtitle = _plain(info.at("subtitle", default: none))
  let summary = if description != auto { description } else {
    (
      (title, subtitle).filter(t => t != "").join(": ", default: ""),
      "Slides for " + _plain(course) + " (MLFBDM), Universidad Carlos III de Madrid.",
    ).filter(t => t != "").join(". ")
  }
  set document(
    ..if title != "" and _handout { (title: title + " (handout)") },
    description: summary,
    keywords: _base-keywords + keywords + if _handout { ("handout",) } else { () },
  )

  body
}
