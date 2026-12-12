# SPDX-FileCopyrightText: 2026 Lisardo Prieto González
# SPDX-License-Identifier: MIT
"""Shared setup for the figure scripts.

Each script in figures/src writes one or more SVG files to figures/out,
which the slides then include. Scripts use fixed random seeds, so running
them again gives exactly the same figure.
"""

import re
from io import StringIO
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt  # noqa: E402  (must come after matplotlib.use)
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"
OUT.mkdir(exist_ok=True)

# Use the fonts in the repository, not whatever the system has: matplotlib
# measures the text to lay out the figure, so another font (or none) would
# give a different file. If the system has its own copy of Source Sans 3
# (another version, with slightly different widths), drop it from the list
# matplotlib picks from, so Windows, macOS and Linux all use ours.
FONTS = ROOT.parent / "fonts" / "source-sans-3"
for font in sorted(FONTS.glob("*.otf")):
    font_manager.fontManager.addfont(font)
font_manager.fontManager.ttflist = [
    f
    for f in font_manager.fontManager.ttflist
    if f.name != "Source Sans 3" or Path(f.fname).resolve().parent == FONTS.resolve()
]
# Start from matplotlib's own defaults, not from a matplotlibrc of the
# machine (in the user's folder or set by the system): otherwise each
# computer lays the figures out slightly differently.
matplotlib.rcdefaults()
plt.style.use(ROOT / "uc3m.mplstyle")

# Okabe-Ito palette, same order as `data-colors` in template/theme/tokens.typ.
C = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00"]
MUTED = "#5A5F78"  # ink-muted in the theme
RULE = "#DCDFEA"  # rule in the theme
DS = "#00735A"  # #ds in the theme: names from the course datasets


def ds_title(ax, name, rest):
    """Title with the dataset name in italics and green, as #ds does in the
    slides: the name on the left, the rest on the right."""
    ax.set_title(name, loc="left", color=DS, style="italic")
    ax.set_title(rest, loc="right")


# Hashed ids that matplotlib gives to clip paths and markers ("p1a2b3c4d5"):
# the hash comes from coordinates, so a difference in the 15th decimal
# changes it. They are renumbered in order of appearance.
_HASHED_ID = re.compile(r'id="([pm][0-9a-f]{10})"')
# Numbers with three or more decimals, rounded only inside tags (<...>),
# where the coordinates are: the text between tags is what the figure
# shows, such as "0.875" on an axis, and stays as it is.
_LONG_NUMBER = re.compile(r"-?\d+\.\d{3,}")
_TAG = re.compile(r"<[^>]*>")


def _short(match: re.Match) -> str:
    """A number rounded to hundredths of a point, without trailing zeros."""
    text = f"{float(match.group()):.2f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def same_everywhere(svg: str) -> str:
    """Make the SVG text identical on every system.

    Each platform does floating-point arithmetic in its own way (its maths
    libraries, its processor), so the same figure can come out with
    coordinates that differ in the sixth decimal. Rounded to hundredths of
    a point (a hundredth of a pixel on screen), they are the same.
    """
    names: dict[str, str] = {}
    for old in _HASHED_ID.findall(svg):
        names.setdefault(old, f"{old[0]}{len(names) + 1}")
    for old, new in names.items():
        svg = svg.replace(old, new)
    return _TAG.sub(lambda tag: _LONG_NUMBER.sub(_short, tag.group()), svg)


_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def nearly_same(old: str, new: str, tolerance: float = 0.05) -> bool:
    """True if two SVGs show the same text and only differ in coordinates,
    by less than `tolerance` points (0.05 pt is less than a hundredth of a
    millimetre).
    Rounding cannot catch every case: 12.344999 and 12.345001 round to
    different hundredths."""
    if _TAG.split(old) != _TAG.split(new):  # the visible text, exactly
        return False
    tags_old, tags_new = _TAG.findall(old), _TAG.findall(new)
    if len(tags_old) != len(tags_new):
        return False
    for a, b in zip(tags_old, tags_new, strict=True):
        if _NUMBER.split(a) != _NUMBER.split(b):
            return False
        pairs = zip(_NUMBER.findall(a), _NUMBER.findall(b), strict=True)
        if any(abs(float(x) - float(y)) >= tolerance for x, y in pairs):
            return False
    return True


def stable_signs(components: np.ndarray) -> np.ndarray:
    """Give each principal component a fixed sign: its last nonzero entry
    positive. A component and its opposite are equally valid, and which one
    the maths libraries return depends on the system."""
    out = components.copy()
    for row in out:
        nonzero = np.flatnonzero(np.abs(row) > 1e-9)
        if nonzero.size and row[nonzero[-1]] < 0:
            row *= -1
    return out


def save(fig: plt.Figure, name: str) -> None:
    """Write `fig` to figures/out/<name>.svg and close it.

    The date is left out of the SVG metadata so that regenerating an
    unchanged figure does not show up as a change in git, and the text goes
    through same_everywhere() and nearly_same() for the same reason across
    systems. The file is
    written by hand with LF line endings: given a path, matplotlib would use
    the system's own (CRLF on Windows) and the file would change there.
    """
    path = OUT / f"{name}.svg"
    svg = StringIO()
    fig.savefig(svg, format="svg", metadata={"Date": None})
    text = same_everywhere(svg.getvalue())
    # A figure that only moved by a rounding error keeps its file, so that
    # regenerating on another system leaves nothing for git to see.
    if not (path.exists() and nearly_same(path.read_text(encoding="utf-8"), text)):
        path.write_text(text, encoding="utf-8", newline="\n")
    plt.close(fig)
    print(f"  {path.relative_to(ROOT.parent)}")
