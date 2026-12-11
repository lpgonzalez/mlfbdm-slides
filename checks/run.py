# SPDX-FileCopyrightText: 2026 Lisardo Prieto González
# SPDX-License-Identifier: MIT
"""Check that the numbers of the slides are still what the code gives.

For each topic there are two files next to this one:

- NAME.json: every number of the deck decks/NAME/main.typ that comes from
  the course data, as the slide shows it ("shown"), how it is printed
  ("format", a Python format string) and how it is obtained ("how").
- NAME.py: a function compute() that recalculates them and returns
  {id: value}.

Two checks per number: the value, printed with its format, must be exactly
what the JSON says; and that text must appear in the deck (or the text in
"in_deck", when the slide writes it differently). The first catches a
change in the data or in a library; the second, a slide edited by hand.

Usage: python build.py numbers [NAME]   (all topics if no NAME)
"""

import importlib.util
import json
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
DECKS = HERE.parent / "decks"
sys.path.insert(0, str(HERE))  # so that each topic can import _common


def topics() -> list[str]:
    """Every topic that has its JSON file."""
    return sorted(p.stem for p in HERE.glob("[0-9]*.json"))


def compute(name: str) -> dict:
    """Run compute() of NAME.py and return its numbers."""
    spec = importlib.util.spec_from_file_location(f"check_{name}", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # convergence notices and the like
        return module.compute()


def check(name: str) -> int:
    """Check one topic; return how many numbers failed."""
    expected = json.loads((HERE / f"{name}.json").read_text(encoding="utf-8"))
    deck = (DECKS / name / "main.typ").read_text(encoding="utf-8")
    start = time.perf_counter()
    values = compute(name)
    failed = 0
    print(f"{name} ({time.perf_counter() - start:.0f} s)")
    for item in expected["numbers"]:
        number = item["id"]
        if number not in values:
            print(f"  MISSING   {number}: compute() does not return it")
            failed += 1
            continue
        got = item["format"].format(values[number])
        if got != item["shown"]:
            print(f"  CHANGED   {number}: {name}.json says {item['shown']}, the code gives {got}")
            failed += 1
        elif item.get("in_deck", item["shown"]) not in deck:
            print(
                f"  NOT FOUND {number}: '{item.get('in_deck', item['shown'])}' is not in the deck"
            )
            failed += 1
    extra = set(values) - {item["id"] for item in expected["numbers"]}
    for number in sorted(extra):
        print(f"  UNUSED    {number}: computed but not in {name}.json")
    if not failed:
        print(f"  all {len(expected['numbers'])} numbers match")
    return failed


def main(names: list[str]) -> None:
    names = names or topics()
    unknown = [n for n in names if n not in topics()]
    if unknown:
        sys.exit(f"No checks for: {', '.join(unknown)}. Available: {', '.join(topics())}")
    failed = sum(check(name) for name in names)
    if failed:
        sys.exit(f"\n{failed} number(s) to review.")
    print("\nEvery number matches its slide.")


if __name__ == "__main__":
    main(sys.argv[1:])
