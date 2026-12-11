# SPDX-FileCopyrightText: 2026 Lisardo Prieto González
# SPDX-License-Identifier: MIT
"""Build script for the MLFBDM slides.

Usage:
    python build.py deck NAME      build one deck (lecture and handout PDFs)
    python build.py watch NAME     rebuild the lecture PDF on every save
    python build.py datasets       regenerate datasets/*/*.csv
    python build.py figures        regenerate figures/out/*.svg
    python build.py all            datasets, figures, every deck and every notebook
    python build.py notebooks [NAME] [--run]
                                   build the notebooks (notebooks/*.py to .ipynb),
                                   and with --run also execute them
    python build.py clean          delete what the build leaves behind (build/, caches,
                                   files the notebooks write when they run)
    python build.py check          look for characters we do not want in sources
    python build.py lint           check code, typos and licences (needs requirements-dev.txt)
    python build.py numbers [NAME ...]
                                   recalculate the numbers of the slides and check
                                   them against checks/NAME.json and the deck
    python build.py release X.Y.Z  check and build everything, and prepare release vX.Y.Z
    python build.py release X.Y.Z --publish
                                   ...and also tag it and publish it on GitHub

NAME is a folder under decks/, e.g. 05.2-pca, or 00-template-catalog for
the catalogue in template/catalog/. Output goes to build/NAME/:
    NAME.pdf           for projecting, with step-by-step reveals
    NAME-handout.pdf   for students, each slide once in its final state

Needs Typst 0.15 or newer on the PATH (https://typst.app). The figures
and the notebooks also need the libraries of pyproject.toml: run everything
with `uv run build.py ...` and uv installs them, or install
requirements.txt with pip. --publish
needs the GitHub CLI (https://cli.github.com), logged in with `gh auth login`.
"""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DECKS = ROOT / "decks"
TEMPLATE = ROOT / "template"
# The catalogue keeps the name it had when it lived in decks/, so its PDF
# and the link to it in the latest release do not change.
CATALOG = "00-template-catalog"
BUILD = ROOT / "build"
FIG_SRC = ROOT / "figures" / "src"
DATASETS = ROOT / "datasets"
CHANGELOG = ROOT / "CHANGELOG.md"
NOTEBOOKS = ROOT / "notebooks"

# Futura Std cannot be published (see fonts/futura/README.txt). It is looked
# for inside this folder and in fonts/futura/ of the folder that contains it.
FUTURA_DIRS = (ROOT / "fonts" / "futura", ROOT.parent / "fonts" / "futura")

# Text files that `check` reads. Licence texts are verbatim copies and are
# left alone; generated SVGs and PDFs are not ours to fix by hand.
TEXT_SUFFIXES = {".typ", ".py", ".md", ".txt", ".toml", ".bib", ".tmTheme", ".mplstyle"}
TEXT_NAMES = {".gitignore", ".gitattributes"}
SKIP_DIRS = {".git", ".venv", "build", "LICENSES", "__pycache__", ".ruff_cache"}

# Characters that should not appear in our sources. Long dashes and arrows
# usually mean pasted text and are not on a normal keyboard; in formulas,
# write them with Typst syntax instead ($->$, $<=$). Written as escapes so
# this file does not trip its own check.
FORBIDDEN = {
    "\u2014": "em dash",
    "\u2013": "en dash",
    "\u2192": "arrow",
    "\u2190": "arrow",
    "\u21d2": "double arrow",
    "\u2026": "single-character ellipsis",
}

# What `clean` deletes: folders anywhere under ROOT, and files and folders
# by path. Everything here is ignored by git and comes back with a build.
CLEAN_DIRS = {"__pycache__", ".ruff_cache", "catboost_info"}
CLEAN_PATHS = (
    "build",
    "notebooks/app.py",
    "notebooks/churn_fields.json",
    "notebooks/streamlit.log",
)
CLEAN_GLOBS = ("notebooks/*.joblib",)
# Generated files that git does track: `clean` leaves them alone.
GENERATED = ("datasets/*/*.csv", "figures/out", "notebooks/*.ipynb")


def futura_dir() -> Path | None:
    return next((d for d in FUTURA_DIRS if any(d.glob("*.otf"))), None)


def typst(command: str, *args: str) -> list[str]:
    """Typst command line with the options every build shares."""
    exe = shutil.which("typst")
    if exe is None:
        sys.exit("Typst not found on the PATH. Install it from https://typst.app")
    futura = futura_dir()
    outside = futura is not None and not futura.is_relative_to(ROOT / "fonts")
    extra_fonts = ["--font-path", str(futura)] if outside else []
    return [
        exe,
        command,
        "--root", str(ROOT),
        # Only the fonts in the repo, so the PDF is identical on any machine.
        "--font-path", str(ROOT / "fonts"),
        *extra_fonts,
        "--ignore-system-fonts",
        # PDF/A-2b requires every font to be embedded: the PDF then looks
        # the same on any device, and Typst refuses to build it otherwise.
        "--pdf-standard", "a-2b",
        *args,
    ]  # fmt: skip


def build_datasets() -> None:
    print("Datasets:")
    for script in sorted(DATASETS.glob("*/generate.py")):
        subprocess.run([sys.executable, script.name], cwd=script.parent, check=True)


def build_figures() -> None:
    print("Figures:")
    for script in sorted(FIG_SRC.glob("[!_]*.py")):
        subprocess.run([sys.executable, script.name], cwd=FIG_SRC, check=True)


def deck_sources() -> dict[str, Path]:
    """Every deck that gets built, by name: the catalogue, then the sessions."""
    sources = {CATALOG: TEMPLATE / "catalog" / "main.typ"}
    for d in sorted(DECKS.iterdir()):
        if (d / "main.typ").exists() and not d.name.startswith("_"):
            sources[d.name] = d / "main.typ"
    return sources


def deck_paths(name: str) -> tuple[Path, Path]:
    src = TEMPLATE / "catalog" / "main.typ" if name == CATALOG else DECKS / name / "main.typ"
    if not src.exists():
        sys.exit(f"No such deck: {src.relative_to(ROOT)}")
    out = BUILD / name
    out.mkdir(parents=True, exist_ok=True)
    return src, out


def futura_args() -> list[str]:
    # Futura is not in the repository (see fonts/futura/README.txt). Without
    # it the build still works and titles use Source Sans 3; the theme reads
    # this input to avoid a missing-font warning on every title.
    if futura_dir() is not None:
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


def build_notebooks(name: str | None, execute: bool) -> None:
    """Build one notebook (by name, e.g. 02.1-knn) or all of them, and with
    --run also run each one to check that every cell works. The real work
    is in notebooks/_build.py; this only finds the sources and reports."""
    sys.path.insert(0, str(NOTEBOOKS))
    import _build  # noqa: PLC0415  (needs jupytext, only for this command)

    # Only files that start with a digit are notebooks: _build.py is not one.

    sources = [NOTEBOOKS / f"{name}.py"] if name else sorted(NOTEBOOKS.glob("[0-9]*.py"))
    # Banners and badges are SVG: the shared Typst options, minus the PDF standard.
    shell = [a for a in typst("compile") if a not in ("--pdf-standard", "a-2b")] + futura_args()
    print("Notebooks:")
    for src in sources:
        if not src.exists():
            sys.exit(f"No such notebook: {src.relative_to(ROOT)}")
        out = _build.build(src, shell)
        print(f"  {out.relative_to(ROOT)}")
        if execute:
            _build.run(out)
            print("    ran without errors")


def lint() -> None:
    """Every code check, the same ones the git hooks run. Only checks, never rewrites.

    ruff (errors and style), black (format: 100 columns, 88 in the notebooks,
    which are read in a narrow cell), codespell (typos in the English
    material), reuse (every file declares its licence) and check().
    """
    notebooks = sorted(str(p.relative_to(ROOT)) for p in NOTEBOOKS.glob("[0-9]*.py"))
    steps = [
        ["ruff", "check", "."],
        ["black", "--check", "--quiet", "--extend-exclude", "notebooks/0", "."],
        ["black", "--check", "--quiet", "--line-length", "88", *notebooks],
        ["codespell", "--toml", "pyproject.toml", "."],
        ["reuse", "--root", ".", "lint", "--quiet"],
    ]
    failed = []
    for step in steps:
        if shutil.which(step[0]) is None:
            sys.exit(f"{step[0]} not found: pip install -r requirements-dev.txt")
        if subprocess.run(step, cwd=ROOT).returncode:
            notebooks_black = step[0] == "black" and "88" in step
            failed.append("black (notebooks)" if notebooks_black else step[0])
    check()
    if failed:
        sys.exit(f"Failed: {', '.join(failed)}. Black can fix its part: black FILE (88: -l 88).")
    print("Code, typos and licences: all fine.")


def check_numbers(names: list[str]) -> None:
    """Recalculate the numbers of the slides (see checks/README.md)."""
    sys.path.insert(0, str(ROOT / "checks"))
    import run  # noqa: PLC0415  (needs the libraries of requirements.txt)

    run.main(names)


def clean() -> None:
    """Delete build output and caches; tracked files are never touched."""
    doomed = [ROOT / p for p in CLEAN_PATHS] + [f for g in CLEAN_GLOBS for f in ROOT.glob(g)]
    for folder, dirs, _ in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in {".git", ".venv"}]
        doomed += [Path(folder) / d for d in dirs if d in CLEAN_DIRS]
    for path in doomed:
        if path.is_dir():
            shutil.rmtree(path)
            print(f"  {path.relative_to(ROOT)}{os.sep}")
        elif path.exists():
            path.unlink()
            print(f"  {path.relative_to(ROOT)}")
    try:
        changed = git("status", "--porcelain", "--", *GENERATED).splitlines()
    except (OSError, subprocess.CalledProcessError):
        return  # not a git checkout, or no git: nothing to compare with
    if changed:
        print(f"{len(changed)} generated files differ from the last commit; to undo")
        print(f"that, run: git restore {' '.join(GENERATED)}")


def text_files() -> list[Path]:
    return sorted(
        f
        for f in ROOT.rglob("*")
        if f.is_file()
        and not SKIP_DIRS.intersection(f.relative_to(ROOT).parts)
        and (f.suffix in TEXT_SUFFIXES or f.name in TEXT_NAMES)
    )


def check() -> None:
    files = text_files()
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


def git(*args: str) -> str:
    result = subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True)
    return result.stdout.strip()


def release_notes(version: str) -> str:
    """The CHANGELOG.md section for this version, without its heading."""
    text = CHANGELOG.read_text(encoding="utf-8")
    # From "## [X.Y.Z] - date" up to the next version heading or the link
    # list at the bottom ("[X.Y.Z]: https://...").
    heading = rf"^## \[{re.escape(version)}\][^\n]*\n"
    match = re.search(heading + r"(.*?)(?=^## \[|^\[|\Z)", text, re.M | re.S)
    if match is None:
        sys.exit(f"CHANGELOG.md has no section for [{version}]. Write it before releasing.")
    return unwrap(match.group(1).strip()) + "\n"


def unwrap(markdown: str) -> str:
    """Join the lines of each paragraph and list item.

    CHANGELOG.md is wrapped at 76 columns to read well as a file, but GitHub
    turns every line break in release notes into a visible one.
    """
    lines: list[str] = []
    for line in markdown.splitlines():
        text = line.strip()
        starts_block = not text or text.startswith(("#", "- ", "* ", "> ", "|", "```"))
        prev = lines[-1].strip() if lines else ""
        if starts_block or re.match(r"\d+\. ", text) or not prev or prev.startswith("#"):
            lines.append(line)
        else:
            lines[-1] += " " + text
    return "\n".join(lines)


def public_commit() -> tuple[str, str]:
    """The commit a release is attached to, and the remote it lives on.

    Normally that is HEAD and origin. When this folder is a subfolder of a
    larger repository, the history of this folder alone is rebuilt with
    `git subtree split`, which gives the same commits that were pushed to
    GitHub, and the remote is MLFBDM_PUBLIC_REMOTE ("github" by default).
    """
    top = Path(git("rev-parse", "--show-toplevel")).resolve()
    if top == ROOT.resolve():
        return git("rev-parse", "HEAD"), "origin"
    prefix = ROOT.resolve().relative_to(top).as_posix()
    split = subprocess.run(
        ["git", "subtree", "split", f"--prefix={prefix}"],
        cwd=top, check=True, capture_output=True, text=True,
    )  # fmt: skip
    return split.stdout.strip(), os.environ.get("MLFBDM_PUBLIC_REMOTE", "github")


def github_repo(remote: str) -> str:
    url = git("remote", "get-url", remote)
    match = re.search(r"github\.com[:/](.+?/.+?)(?:\.git)?/?$", url)
    if match is None:
        sys.exit(f"Remote {remote!r} does not point to GitHub: {url}")
    return match.group(1)


def release(version: str, publish: bool) -> None:
    """Check everything, build every deck and notebook, and gather them for vX.Y.Z.

    The PDFs are built here and not on GitHub because Futura cannot be in
    the public repository: a release built without it would not have the
    corporate typeface. Asset names carry no version, so the link to the
    latest one never changes: .../releases/latest/download/NAME.pdf
    """
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        sys.exit(f"Version must look like 1.2.3, not {version!r}")
    tag = f"v{version}"
    if futura_dir() is None:
        sys.exit("Futura Std is not in fonts/futura/; releases must use the corporate typeface.")
    if git("status", "--porcelain"):
        sys.exit("There are uncommitted changes. Commit them first: a release must match a commit.")
    notes = release_notes(version)

    lint()  # code, typos and licences: a release passes them even if a commit skipped them
    check_numbers([])  # every number of the slides, recalculated (a few minutes)
    build_datasets()
    build_figures()
    # Compare contents, as `git diff` does, so that line endings alone do
    # not count as a change.
    generated = ["git", "diff", "--quiet", "--", "datasets", "figures/out"]
    if subprocess.run(generated, cwd=ROOT).returncode:
        sys.exit("The datasets or figures changed when rebuilt. Commit them first.")
    # The template catalogue is not course material: it is not released.
    decks = [name for name in deck_sources() if not name.startswith("00-")]
    for name in decks:
        build_deck(name)
    # The notebooks, built and run: every cell must work.
    build_notebooks(None, execute=True)
    if subprocess.run(["git", "diff", "--quiet", "--", "notebooks"], cwd=ROOT).returncode:
        sys.exit("The notebooks changed when rebuilt. Commit them first.")

    out = BUILD / "release" / tag
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    assets = []
    for name in decks:
        for pdf in sorted((BUILD / name).glob("*.pdf")):
            assets.append(Path(shutil.copy2(pdf, out / pdf.name)))
    for notebook in sorted(NOTEBOOKS.glob("[0-9]*.ipynb")):
        assets.append(Path(shutil.copy2(notebook, out / notebook.name)))
    notes_file = out / "notes.md"
    notes_file.write_text(notes, encoding="utf-8")
    print(f"Release {tag} ready in {out.relative_to(ROOT)}:")
    for a in assets:
        print(f"  {a.name}")

    if not publish:
        print("Check the PDFs, then run the same command with --publish.")
        return
    gh = shutil.which("gh")
    if gh is None:
        sys.exit("GitHub CLI not found. Install it (winget install GitHub.cli) or upload by hand.")
    commit, remote = public_commit()
    # The release must point to something people can see: check that the
    # commit is already on the public main branch.
    subprocess.run(["git", "fetch", "--quiet", remote, "main"], cwd=ROOT, check=True)
    published = ["git", "merge-base", "--is-ancestor", commit, "FETCH_HEAD"]
    if subprocess.run(published, cwd=ROOT).returncode:
        sys.exit(f"Commit {commit[:7]} is not on {remote}/main yet. Push it first.")
    if git("tag", "--list", tag):
        if git("rev-list", "-n", "1", tag) != commit:
            sys.exit(f"Tag {tag} already exists and points to another commit.")
    else:
        git("tag", "-a", tag, commit, "-m", f"Version {version}")
    subprocess.run(["git", "push", remote, tag], cwd=ROOT, check=True)
    subprocess.run(
        [gh, "release", "create", tag, *map(str, assets), "--repo", github_repo(remote),
         "--title", tag, "--notes-file", str(notes_file), "--verify-tag"],
        cwd=ROOT,
        check=True,
    )  # fmt: skip


def main(argv: list[str]) -> None:
    match argv[1:]:
        case ["deck", name]:
            build_deck(name)
        case ["watch", name]:
            watch_deck(name)
        case ["datasets"]:
            build_datasets()
        case ["figures"]:
            build_figures()
        case ["all"]:
            build_datasets()
            build_figures()
            for name in deck_sources():
                build_deck(name)
            build_notebooks(None, execute=False)
        case ["notebooks", *rest] if len(rest) <= 2:
            names = [r for r in rest if r != "--run"]
            build_notebooks(names[0] if names else None, "--run" in rest)
        case ["clean"]:
            clean()
        case ["check"]:
            check()
        case ["lint"]:
            lint()
        case ["numbers", *names]:
            check_numbers(names)
        case ["release", version]:
            release(version, publish=False)
        case ["release", version, "--publish"]:
            release(version, publish=True)
        case _:
            sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
