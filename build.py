# SPDX-FileCopyrightText: 2026 Lisardo Prieto González
# SPDX-License-Identifier: MIT
"""Build script for the MLFBDM slides.

Usage:
    python build.py deck NAME      build one deck (lecture and handout PDFs)
    python build.py watch NAME     rebuild the lecture PDF on every save
    python build.py figures        regenerate figures/out/*.svg
    python build.py all            figures, then every deck
    python build.py check          look for characters we do not want in sources

NAME is a folder under decks/, e.g. 00-template-catalog. Output goes to
build/NAME/:
    NAME.pdf           for projecting, with step-by-step reveals
    NAME-handout.pdf   for students, each slide once in its final state

Needs Typst 0.15 or newer on the PATH (https://typst.app). The figures
also need Python with matplotlib, numpy and scikit-learn.
"""

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DECKS = ROOT / "decks"
BUILD = ROOT / "build"
FIG_SRC = ROOT / "figures" / "src"

# Characters that should not appear in our sources. Long dashes and arrows
# usually mean pasted text and are not on a normal keyboard; in formulas,
# write them with Typst syntax instead ($->$, $<=$). Written as escapes so
# this file does not trip its own check.
FORBIDDEN = {
    "—": "em dash",
    "–": "en dash",
    "→": "arrow",
    "←": "arrow",
    "⇒": "double arrow",
    "…": "single-character ellipsis",
}


def typst(command: str, *args: str) -> list[str]:
    """Typst command line with the options every build shares."""
    exe = shutil.which("typst")
    if exe is None:
        sys.exit("Typst not found on the PATH. Install it from https://typst.app")
    return [
        exe,
        command,
        "--root", str(ROOT),
        # Only the fonts in the repo, so the PDF is identical on any machine.
        "--font-path", str(ROOT / "fonts"),
        "--ignore-system-fonts",
        # PDF/A-2b requires every font to be embedded: the PDF then looks
        # the same on any device, and Typst refuses to build it otherwise.
        "--pdf-standard", "a-2b",
        *args,
    ]  # fmt: skip


def build_figures() -> None:
    print("Figures:")
    for script in sorted(FIG_SRC.glob("[!_]*.py")):
        subprocess.run([sys.executable, script.name], cwd=FIG_SRC, check=True)


def deck_paths(name: str) -> tuple[Path, Path]:
    src = DECKS / name / "main.typ"
    if not src.exists():
        sys.exit(f"No such deck: {src.relative_to(ROOT)}")
    out = BUILD / name
    out.mkdir(parents=True, exist_ok=True)
    return src, out


def futura_args() -> list[str]:
    # Futura is not in the repository (see fonts/futura/README.txt). Without
    # it the build still works and titles use Source Sans 3; the theme reads
    # this input to avoid a missing-font warning on every title.
    if any((ROOT / "fonts" / "futura").glob("*.otf")):
        return []
    print("Note: Futura Std not found in fonts/futura/; titles will use Source Sans 3.")
    return ["--input", "futura=false"]


def build_deck(name: str) -> None:
    src, out = deck_paths(name)
    fonts = futura_args()
    print(f"Deck {name}:")
    for suffix, extra in (("", []), ("-handout", ["--input", "handout=true"])):
        pdf = out / f"{name}{suffix}.pdf"
        subprocess.run(typst("compile", *fonts, *extra, str(src), str(pdf)), check=True)
        print(f"  {pdf.relative_to(ROOT)}")


def watch_deck(name: str) -> None:
    src, out = deck_paths(name)
    # Runs until you stop it with Ctrl+C, so its exit code means nothing.
    pdf = out / f"{name}.pdf"
    subprocess.run(typst("watch", *futura_args(), str(src), str(pdf)), check=False)


def check() -> None:
    files = [
        *ROOT.glob("decks/**/*.typ"),
        *ROOT.glob("theme/*"),
        *FIG_SRC.glob("*.py"),
        ROOT / "README.md",
    ]
    problems = 0
    for f in files:
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            for ch, what in FORBIDDEN.items():
                if ch in line:
                    problems += 1
                    print(f"{f.relative_to(ROOT)}:{n}: {what}: {line.strip()[:80]}")
    if problems:
        sys.exit(f"{problems} problem(s) found")
    print("No unwanted characters found.")


def main(argv: list[str]) -> None:
    match argv[1:]:
        case ["deck", name]:
            build_deck(name)
        case ["watch", name]:
            watch_deck(name)
        case ["figures"]:
            build_figures()
        case ["all"]:
            build_figures()
            for d in sorted(DECKS.iterdir()):
                if d.is_dir() and not d.name.startswith("_"):
                    build_deck(d.name)
        case ["check"]:
            check()
        case _:
            sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
