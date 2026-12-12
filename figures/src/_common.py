# SPDX-FileCopyrightText: 2026 Lisardo Prieto González
# SPDX-License-Identifier: MIT
"""Shared setup for the figure scripts.

Each script in figures/src writes one or more SVG files to figures/out,
which the slides then include. Scripts use fixed random seeds, so running
them again gives exactly the same figure.
"""

from io import StringIO
from pathlib import Path

import matplotlib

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


def save(fig: plt.Figure, name: str) -> None:
    """Write `fig` to figures/out/<name>.svg and close it.

    The date is left out of the SVG metadata so that regenerating an
    unchanged figure does not show up as a change in git. The file is
    written by hand with LF line endings: given a path, matplotlib would use
    the system's own (CRLF on Windows) and the file would change there.
    """
    path = OUT / f"{name}.svg"
    svg = StringIO()
    fig.savefig(svg, format="svg", metadata={"Date": None})
    path.write_text(svg.getvalue(), encoding="utf-8", newline="\n")
    plt.close(fig)
    print(f"  {path.relative_to(ROOT.parent)}")
