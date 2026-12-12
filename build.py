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
    python build.py notebooks --check
                                   rebuild them and fail if any changed (git hook)
    python build.py pdfs [NAME ...]
                                   check the built PDFs: fonts, bookmarks, properties,
                                   PDF/A declaration, and that two builds are identical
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
import time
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

# Written into every PDF as custom properties (Adobe Reader shows them in
# the "Custom" tab of the document properties). The authors, as in the
# README and CITATION.cff.
REPO_URL = "https://github.com/lpgonzalez/mlfbdm-slides"
PDF_INFO = {
    "Course.URL": REPO_URL,
    "Course.Author": "Lisardo Prieto González",
    "Course.OriginalMaterial": "Ricardo Aler Mur (original course slides this work derives from)",
    "Course.License": "CC BY-NC-SA 4.0, https://creativecommons.org/licenses/by-nc-sa/4.0/",
}
# The only font families a deck may use. Anything else means a fallback
# slipped in (a missing font, a missing glyph) and the PDF would not look
# as designed. Futura must be there: releases use the corporate typeface.
PDF_FONTS = ("FuturaStd-", "SourceSans3-", "JetBrainsMono-", "NewCMMath-")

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


def commit_time() -> int | None:
    """Date of the last commit, as a Unix timestamp, or None outside git."""
    try:
        return int(git("log", "-1", "--format=%ct"))
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None


def build_env() -> dict[str, str]:
    """Environment for Typst: the date of the PDFs is the date of the last
    commit (SOURCE_DATE_EPOCH), not the moment of the build, so building the
    same commit twice gives the same PDF, byte for byte."""
    env = dict(os.environ)
    if "SOURCE_DATE_EPOCH" not in env and (stamp := commit_time()) is not None:
        env["SOURCE_DATE_EPOCH"] = str(stamp)
    return env


def polish(pdf: Path, handout: bool, version: str | None) -> None:
    """Touch up a PDF that Typst has just written, as an incremental update.

    The changes are appended at the end of the file and nothing before is
    rewritten, so the PDF/A-2b that Typst produced stays valid (custom
    properties are allowed in PDF/A-2). It adds the Course.* properties
    and, in the handout, opens the document with the bookmarks panel, which
    works as a table of contents. The lecture version is for projecting:
    there the panel would only get in the way.
    """
    from pypdf import PdfWriter  # only needed here; see pyproject.toml

    stamp = int(build_env().get("SOURCE_DATE_EPOCH", 0)) or None
    info = dict(PDF_INFO)
    info["Course.Version"] = version or "development version"
    if stamp is not None:
        info["Course.Date"] = time.strftime("%Y-%m-%d", time.gmtime(stamp))
    writer = PdfWriter(pdf, incremental=True)
    if handout:
        writer.page_mode = "/UseOutlines"
    writer.add_metadata({f"/{key}": value for key, value in info.items()})
    tmp = pdf.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        writer.write(f)
    os.replace(tmp, pdf)


def build_deck(name: str, version: str | None = None) -> None:
    src, out = deck_paths(name)
    fonts = futura_args()
    print(f"Deck {name}:")
    for suffix, extra in (("", []), ("-handout", ["--input", "handout=true"])):
        pdf = out / f"{name}{suffix}.pdf"
        command = typst("compile", *fonts, *extra, str(src), str(pdf))
        subprocess.run(command, check=True, env=build_env())
        polish(pdf, handout=bool(suffix), version=version)
        print(f"  {pdf.relative_to(ROOT)}")


def pdf_fonts(reader) -> dict[str, bool]:
    """Every font used in a PDF, without the subset prefix (ABCDEF+), and
    whether it is embedded. Looks inside forms too: figures are forms."""
    fonts: dict[str, bool] = {}
    seen: set[int] = set()

    def walk(resources) -> None:
        resources = resources.get_object() if resources is not None else {}
        for ref in (resources.get("/Font") or {}).values():
            font = ref.get_object()
            for part in [font, *[d.get_object() for d in font.get("/DescendantFonts", [])]]:
                desc = part.get("/FontDescriptor")
                if desc is not None:
                    desc = desc.get_object()
                    name = str(desc.get("/FontName", part.get("/BaseFont", "?")))
                    name = re.sub(r"^/?([A-Z]{6}\+)?", "", name)
                    fonts[name] = any(k in desc for k in ("/FontFile", "/FontFile2", "/FontFile3"))
        for ref in (resources.get("/XObject") or {}).values():
            if hasattr(ref, "idnum"):
                if ref.idnum in seen:
                    continue
                seen.add(ref.idnum)
            xobject = ref.get_object()
            if xobject.get("/Subtype") == "/Form":
                walk(xobject.get("/Resources"))

    for page in reader.pages:
        walk(page.get("/Resources"))
    return fonts


def check_pdf(pdf: Path, handout: bool, version: str | None) -> list[str]:
    """What the compiler does not tell: problems found in a built PDF."""
    from pypdf import PdfReader

    reader = PdfReader(pdf)
    problems = []
    fonts = pdf_fonts(reader)
    if strange := sorted(f for f in fonts if not f.startswith(PDF_FONTS)):
        problems.append(f"fonts that should not be there: {', '.join(strange)}")
    if missing := sorted(f for f, embedded in fonts.items() if not embedded):
        problems.append(f"fonts not embedded: {', '.join(missing)}")
    if not any(f.startswith("FuturaStd-") for f in fonts):
        problems.append("no Futura Std: the titles are not in the corporate typeface")

    def titles(outline):
        for entry in outline:
            yield from titles(entry) if isinstance(entry, list) else [entry.title]

    bookmarks = list(titles(reader.outline))
    if not bookmarks:
        problems.append("no bookmarks")
    if holes := [t for t in bookmarks if not t.strip() or t != t.strip() or "  " in t]:
        problems.append(f"bookmarks with a hole (a title part with no text): {holes}")
    info = reader.metadata or {}
    expected = dict(PDF_INFO, **{"Course.Version": version or "development version"})
    for key, value in expected.items():
        if str(info.get(f"/{key}", "")) != value:
            problems.append(f"{key} is {info.get(f'/{key}')!r}, not {value!r}")
    root = reader.trailer["/Root"].get_object()
    page_mode = str(root.get("/PageMode", "/UseNone"))
    if handout and page_mode != "/UseOutlines":
        problems.append(f"the handout does not open with the bookmarks panel ({page_mode})")
    xmp = root["/Metadata"].get_object().get_data().decode() if "/Metadata" in root else ""
    if not re.search(r'pdfaid:part(="|>)2', xmp) or not re.search(
        r'pdfaid:conformance(="|>)B', xmp
    ):
        problems.append("does not declare PDF/A-2b")
    return problems


def check_pdfs(names: list[str], version: str | None) -> None:
    """Check the built PDFs of these decks, and that a build is reproducible.

    The PDF/A check is only that the declaration is there; for real
    conformance, run veraPDF (https://verapdf.org) on the PDFs.
    """
    print("Checking the PDFs:")
    failed = False
    for name in names:
        for suffix in ("", "-handout"):
            pdf = BUILD / name / f"{name}{suffix}.pdf"
            for problem in check_pdf(pdf, bool(suffix), version):
                print(f"  {pdf.name}: {problem}")
                failed = True
    # Two builds of the same commit must give the same bytes.
    first = names[0]
    before = {p.name: p.read_bytes() for p in (BUILD / first).glob("*.pdf")}
    build_deck(first, version)
    if any((BUILD / first / n).read_bytes() != b for n, b in before.items()):
        print(f"  {first}: two builds of the same commit give different PDFs")
        failed = True
    if failed:
        sys.exit("Some PDFs have problems (above).")
    print(f"  {len(names)} decks: fonts, bookmarks, properties and PDF/A declaration all fine")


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
            hint = "uv run --group dev build.py lint, or pip install -r requirements-dev.txt"
            sys.exit(f"{step[0]} not found: {hint}")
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
        build_deck(name, version)
    check_pdfs(decks, version)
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
        case ["notebooks", "--check"]:
            # For the pre-push hook: a .py edited and its notebook not rebuilt.
            build_notebooks(None, execute=False)
            stale = ["git", "diff", "--exit-code", "--stat", "--", "notebooks/*.ipynb"]
            if subprocess.run(stale, cwd=ROOT).returncode:
                sys.exit("These notebooks did not match their .py: rebuilt now, commit them.")
        case ["notebooks", *rest] if len(rest) <= 2:
            names = [r for r in rest if r != "--run"]
            build_notebooks(names[0] if names else None, "--run" in rest)
        case ["pdfs", *names]:
            names = names or list(deck_sources())
            check_pdfs(names, None)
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
