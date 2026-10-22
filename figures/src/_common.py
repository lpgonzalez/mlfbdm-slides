# SPDX-FileCopyrightText: 2026 Lisardo Prieto González
# SPDX-License-Identifier: MIT
"""Shared setup for the figure scripts.

Each script in figures/src writes one or more SVG files to figures/out,
which the slides then include. Scripts use fixed random seeds, so running
them again gives exactly the same figure.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt  # noqa: E402  (must come after matplotlib.use)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"
OUT.mkdir(exist_ok=True)
plt.style.use(ROOT / "uc3m.mplstyle")

# Okabe-Ito palette, same order as `data-colors` in theme/tokens.typ.
C = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00"]
MUTED = "#5A5F78"  # ink-muted in the theme
RULE = "#DCDFEA"  # rule in the theme


def save(fig: plt.Figure, name: str) -> None:
    """Write `fig` to figures/out/<name>.svg and close it.

    The date is left out of the SVG metadata so that regenerating an
    unchanged figure does not show up as a change in git.
    """
    path = OUT / f"{name}.svg"
    fig.savefig(path, metadata={"Date": None})
    plt.close(fig)
    print(f"  {path.relative_to(ROOT.parent)}")
