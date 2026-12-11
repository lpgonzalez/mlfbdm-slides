# SPDX-FileCopyrightText: 2026 Lisardo Prieto González
# SPDX-License-Identifier: MIT
"""Turn the notebook sources (notebooks/*.py, jupytext percent format) into
the .ipynb files students open in Colab, with every image embedded.

Used by build.py:
    python build.py notebooks [NAME]   build one notebook, or all of them
    python build.py notebooks --run    ...and run them, failing on any error

What the build adds to the plain jupytext conversion:
- a banner on top, drawn by banner.typ with the colours of the slides;
- every `<img src="image:NAME" ...>` in a text cell, embedded from
  images/NAME as a data URI, so no image depends on an outside link that
  may break. Tested in Colab, VS Code and JupyterLab: Colab ignores cell
  attachments and Markdown images of SVG, but shows an HTML <img> with a
  data URI, PNG, JPEG or SVG alike;
- callouts: a quote that starts with **Good practice.**, **Careful.** or
  **Note.** gets a coloured badge on top (an SVG, since Colab strips the
  colour of text), and the advice stays as plain text.
"""

import base64
import html
import mimetypes
import re
import subprocess
from pathlib import Path

import jupytext
import nbformat

HERE = Path(__file__).resolve().parent
IMAGES = HERE / "images"

# Callouts: label, file of its badge and colour (from template/theme/tokens.typ,
# sem). White on each colour passes WCAG AA (5.3:1 or more).
CALLOUTS = {
    "Good practice.": ("good-practice", "#00735A"),
    "Careful.": ("careful", "#B3470A"),
    "Note.": ("note", "#000E78"),
}
# A Markdown line like "> **Careful.** Do not ...": the label in group 1,
# the rest of the line in group 2.
QUOTE = re.compile(r"^> \*\*(" + "|".join(re.escape(k) for k in CALLOUTS) + r")\*\*\s*(.*)$")


def title_of(nb) -> tuple[str, str]:
    """Topic and title from the first heading: '# 02.1 · Basic concepts and KNN'."""
    first = nb.cells[0].source.splitlines()[0]
    topic, _, title = first.lstrip("# ").partition(" · ")
    return topic.strip(), title.strip()


# Format of the banner: SVG, sharp at any size (shown as an HTML <img>,
# which Colab and VS Code both display). "png" also works, should some
# platform ever refuse the SVG.
BANNER_FORMAT = "svg"


def banner(name: str, topic: str, title: str, typst: list[str], fmt: str = BANNER_FORMAT) -> Path:
    """Draw the banner of one notebook with banner.typ, as images/banner-NAME.

    `typst` is the command that build.py prepares (the compiler, the root
    of the repository and the fonts); here we only add the inputs and the
    files. The banner is drawn again on every build, so a new title in the
    notebook shows up without doing anything else.
    """
    out = IMAGES / f"banner-{name}.{fmt}"
    size = ["--ppi", "144"] if fmt == "png" else []
    cmd = [
        *typst,
        "--input",
        f"topic={topic}",
        "--input",
        f"title={title}",
        "--format",
        fmt,
        *size,
        str(HERE / "banner.typ"),
        str(out),
    ]
    subprocess.run(cmd, check=True)
    return out


def badges(typst: list[str]) -> None:
    """The coloured label of each callout, as images/badge-*.svg."""
    # Typst writes the letters as shapes in the SVG, so the badge looks the
    # same everywhere, whatever fonts the computer of the student has.
    for label, (slug, colour) in CALLOUTS.items():
        out = IMAGES / f"badge-{slug}.svg"
        cmd = [
            *typst,
            "--input",
            f"label={label.rstrip('.')}",
            "--input",
            f"fill={colour}",
            "--format",
            "svg",
            str(HERE / "badge.typ"),
            str(out),
        ]
        subprocess.run(cmd, check=True)


def diagrams(typst: list[str]) -> None:
    """Every diagrams/NAME.typ, as images/diagram-NAME.svg.

    For drawings that the slides also use: the .typ file imports the same
    component as the slide, so the notebook and the slide never disagree.
    A notebook shows one with <img src="image:diagram-NAME.svg" ...>.
    """
    for source in sorted((HERE / "diagrams").glob("*.typ")):
        out = IMAGES / f"diagram-{source.stem}.svg"
        subprocess.run([*typst, "--format", "svg", str(source), str(out)], check=True)


def callouts(source: str) -> str:
    """A quote that starts with a callout label gets the coloured badge on top.

    The advice stays as plain Markdown text inside the quote: it can be
    selected, copied, searched and read aloud. Only the badge is an image,
    because Colab strips colours from text but shows images.
    """
    out = []
    for line in source.splitlines():  # a callout may be anywhere in the cell
        m = QUOTE.match(line)
        if m:
            label, rest = m.group(1), m.group(2)
            slug = CALLOUTS[label][0]
            alt = html.escape(label.rstrip("."))
            badge = f'<img src="image:badge-{slug}.svg" alt="{alt}" height="20">'
            out.append(f"> {badge}<br>")  # the badge on its own line, inside the quote
            out.append(f"> {rest}")  # and the advice right below it
        else:
            out.append(line)
    return "\n".join(out)


def embed(source: str) -> str:
    """Replace every image:NAME reference with a data URI of images/NAME.

    A data URI is the image itself, written as text inside the notebook
    (data:image/svg+xml;base64,...). The notebook is then self-contained:
    it can be downloaded, uploaded to Colab or sent by email, and no image
    goes missing. A missing file stops the build, so a typo in a name is
    caught here and not by a student.
    """

    def data_uri(m: re.Match) -> str:
        path = IMAGES / m.group(1)
        if not path.exists():
            raise SystemExit(f"Missing image for a notebook: {path.relative_to(HERE.parent)}")
        mime = mimetypes.guess_type(path.name)[0] or "image/png"
        return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")

    return re.sub(r"image:([\w.\-]+)", data_uri, source)


def split_headings(cells: list) -> list:
    """Give every heading its own markdown cell, and a rule before each section.

    A heading in the middle of a cell sits right under the paragraph
    before it, which makes the notebook hard to scan. Each "##" or "###"
    starts a new cell, and each "##" (a numbered section) gets a horizontal
    rule on top, so the sections stand apart.
    """
    out = []
    for cell in cells:
        if cell.cell_type != "markdown":
            out.append(cell)
            continue
        parts, current, fenced = [], [], False
        for line in cell.source.splitlines():
            if line.startswith("```"):
                fenced = not fenced  # a "#" inside a code block is not a heading
            if not fenced and line.startswith(("## ", "### ")) and any(x.strip() for x in current):
                parts.append(current)
                current = []
            current.append(line)
        parts.append(current)
        for part in parts:
            text = "\n".join(part).strip("\n")
            if text.startswith("## ") and out:  # not before the title of the notebook
                text = "---\n\n" + text
            out.append(nbformat.v4.new_markdown_cell(text))
    return out


def build(src: Path, typst: list[str], fmt: str = BANNER_FORMAT, out: Path | None = None) -> Path:
    """Build one notebook: notebooks/NAME.py becomes notebooks/NAME.ipynb.

    The .py is the source we edit and review in git (plain text, readable
    diffs); the .ipynb is what students open, and is never edited by hand.
    """
    nb = jupytext.read(src)
    topic, title = title_of(nb)
    name = src.stem
    img = banner(name, topic, title, typst, fmt)
    badges(typst)
    diagrams(typst)
    # The banner goes on top of the first cell, before the title.
    top = f'<img src="image:{img.name}" alt="{topic} {title}" width="100%">\n\n'
    nb.cells[0].source = top + nb.cells[0].source
    nb.cells = split_headings(nb.cells)
    for number, cell in enumerate(nb.cells, start=1):
        # Fixed identifiers (cell-001, cell-002...): new random ones on every
        # build would show every cell as changed in git.
        cell.id = f"cell-{number:03d}"
        if cell.cell_type == "markdown":
            cell.source = embed(callouts(cell.source))
        else:
            # Delivered without results: students run the cells themselves,
            # and the file stays small and identical on every build.
            cell.outputs, cell.execution_count = [], None
    nb.metadata.pop("jupytext", None)  # jupytext settings mean nothing to a student
    # The name Colab shows on top of the notebook.
    nb.metadata["colab"] = {"name": f"{name}.ipynb", "provenance": []}
    out = out or src.with_suffix(".ipynb")
    # LF line endings on every system, so a notebook built on Windows is
    # byte-identical to one built on Linux.
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        nbformat.write(nb, f)
    return out


def run(path: Path) -> None:
    """Run a notebook from its own folder, as a student would.

    Any cell that fails stops the build with its error. The results are
    not saved: this only checks that every cell runs. The folder matters
    because load() looks for the datasets in ../datasets.
    """
    from nbclient import NotebookClient

    nb = nbformat.read(path, as_version=4)
    NotebookClient(
        nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}
    ).execute()
