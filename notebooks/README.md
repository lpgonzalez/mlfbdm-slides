<!--
SPDX-FileCopyrightText: 2026 Lisardo Prieto González
SPDX-License-Identifier: CC-BY-NC-SA-4.0
-->

# Notebooks

Support notebooks for the course, one per topic, with the same number and
title as its slides. They are reference code and good practices for the
exercises and assignments: run them cell by cell and read the comments.
They are not assignments, and they carry no solutions.

Each one opens in Google Colab with the button at its top, and reads the
course datasets (`datasets/`) from this repository.

Some topics also have an **extra** notebook, named after the topic
(`03.2-extra-model-interfaces`): optional material that goes beyond the
slides, such as putting the model of 03.2 behind a small app.

## For teachers

The source of each notebook is the `.py` file, in the
[jupytext](https://jupytext.readthedocs.io) percent format: plain text,
easy to review in git. The `.ipynb` is generated from it, never edited by
hand:

```
python build.py notebooks            # every notebook
python build.py notebooks 02.1-knn   # one notebook
python build.py notebooks --run      # ...and run them, failing on any error
```

The build adds what Colab needs to show everything without outside links:

- a banner on top, drawn by `banner.typ` with the colours of the slides;
- the images of `images/`, embedded in the notebook (write
  `<img src="image:NAME" alt="..." width="200">` in a text cell);
- a coloured label on top of each quote that starts with
  `**Good practice.**`, `**Careful.**` or `**Note.**` (`badge.typ`).
- the drawings of `diagrams/`, as `images/diagram-NAME.svg`. Each one
  imports the same Typst component as its slide (the workflow map of 03.2
  is `course-workflow` in `decks/course.typ`), so both always match.

Cells that cannot run unattended (installing packages, starting a web
server, asking for a password) carry the tag `skip-execution`, which
`--run` skips. In the `.py` source: `# %% tags=["skip-execution"]`.

Why it is done this way, after testing in Colab, VS Code and JupyterLab:
Colab ignores cell attachments and strips the colours of text, but shows
an HTML `<img>` with the image inside it (a data URI). So images go in that
form, and colour goes in images while the text stays plain text, which can
be selected, copied, searched and read aloud.
