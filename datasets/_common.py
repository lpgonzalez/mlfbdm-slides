# SPDX-FileCopyrightText: 2026 Lisardo Prieto González
# SPDX-License-Identifier: MIT
"""Shared setup for the dataset generators.

Every generator uses the same seed, so running it again gives exactly the
same CSV file. 42, of course.
"""

import csv
from io import StringIO
from pathlib import Path

import numpy as np

SEED = 42


def rng() -> np.random.Generator:
    return np.random.default_rng(SEED)


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    """Write a CSV with LF line endings, whatever the operating system.

    Missing values (None) are written as empty cells, which is what
    pandas.read_csv reads as NaN.
    """
    out = StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(header)
    writer.writerows([["" if v is None else v for v in row] for row in rows])
    path.write_text(out.getvalue(), encoding="utf-8", newline="\n")
    print(f"  {path.relative_to(path.parents[2])} ({len(rows)} rows)")
