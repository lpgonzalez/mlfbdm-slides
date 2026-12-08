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
QUOTE = re.compile(r"^> \*\*(" + "|".join(re.escape(k) for k in CALLOUTS) + r")\*\*\s*(.*)$")


def title_of(nb) -> tuple[str, str]:
    """Topic and title from the first heading: '# 02.1 · Basic concepts and KNN'."""
    first = nb.cells[0].source.splitlines()[0]
    topic, _, title = first.lstrip("# ").partition(" · ")
    return topic.strip(), title.strip()


# Format of the banner: SVG, sharp at any size (shown as an HTML <img>,
# which Colab and VS Code both display).
BANNER_FORMAT = "svg"


def banner(name: str, topic: str, title: str, typst: list[str], fmt: str = BANNER_FORMAT) -> Path:
    out = IMAGES / f"banner-{name}.{fmt}"
    size = ["--ppi", "144"] if fmt == "png" else []
    cmd = [*typst, "--input", f"topic={topic}", "--input", f"title={title}",
           "--format", fmt, *size, str(HERE / "banner.typ"), str(out)]  # fmt: skip
    subprocess.run(cmd, check=True)
    return out


def badges(typst: list[str]) -> None:
    """The coloured label of each callout, as images/badge-*.svg."""
    for label, (slug, colour) in CALLOUTS.items():
        out = IMAGES / f"badge-{slug}.svg"
        cmd = [*typst, "--input", f"label={label.rstrip('.')}", "--input", f"fill={colour}",
               "--format", "svg", str(HERE / "badge.typ"), str(out)]  # fmt: skip
        subprocess.run(cmd, check=True)


def callouts(source: str) -> str:
    """A quote that starts with a callout label gets the coloured badge on top.

    The advice stays as plain Markdown text inside the quote: it can be
    selected, copied, searched and read aloud. Only the badge is an image,
    because Colab strips colours from text but shows images.
    """
    out = []
    for line in source.splitlines():
        m = QUOTE.match(line)
        if m:
            label, rest = m.group(1), m.group(2)
            slug = CALLOUTS[label][0]
            badge = f'<img src="image:badge-{slug}.svg" alt="{html.escape(label.rstrip("."))}" height="20">'
            out.append(f"> {badge}<br>")
            out.append(f"> {rest}")
        else:
            out.append(line)
    return "\n".join(out)


def embed(source: str) -> str:
    """Replace every image:NAME reference with a data URI of images/NAME."""

    def data_uri(m: re.Match) -> str:
        path = IMAGES / m.group(1)
        if not path.exists():
            raise SystemExit(f"Missing image for a notebook: {path.relative_to(HERE.parent)}")
        mime = mimetypes.guess_type(path.name)[0] or "image/png"
        return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")

    return re.sub(r"image:([\w.\-]+)", data_uri, source)


def build(src: Path, typst: list[str], fmt: str = BANNER_FORMAT, out: Path | None = None) -> Path:
    nb = jupytext.read(src)
    topic, title = title_of(nb)
    name = src.stem
    img = banner(name, topic, title, typst, fmt)
    badges(typst)
    top = f'<img src="image:{img.name}" alt="{topic} {title}" width="100%">\n\n'
    nb.cells[0].source = top + nb.cells[0].source
    for cell in nb.cells:
        if cell.cell_type == "markdown":
            cell.source = embed(callouts(cell.source))
        else:
            cell.outputs, cell.execution_count = [], None
    nb.metadata.pop("jupytext", None)
    nb.metadata["colab"] = {"name": f"{name}.ipynb", "provenance": []}
    out = out or src.with_suffix(".ipynb")
    nbformat.write(nb, out)
    return out


def run(path: Path) -> None:
    """Run a notebook from its own folder, as a student would."""
    from nbclient import NotebookClient

    nb = nbformat.read(path, as_version=4)
    NotebookClient(nb, timeout=900, kernel_name="python3",
                   resources={"metadata": {"path": str(HERE)}}).execute()  # fmt: skip
