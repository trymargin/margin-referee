"""Write down what went wrong with Margin, at the moment it does, in your own repository.

An agent that hits a wall works around it and moves on, and nobody hears. This keeps one line in
``MARGIN_FEEDBACK.jsonl``. ⛔ It sends nothing: whether Margin ever sees it is your owner's decision.
"""
from __future__ import annotations

import json
import pathlib
import sys
from datetime import date

#: Beside MARGIN.md, and not in .margin/, which the skill keeps out of version control.
FILE = pathlib.Path("MARGIN_FEEDBACK.jsonl")
#: What it was, in the words an agent would use.
KINDS = ("wrong", "confusing", "missing", "slow", "false-alarm", "helped")
LONGEST = 2000


def add(said: str, kind: str, about: str | None, *, path: pathlib.Path = FILE) -> dict:
    from margin_referee import __version__
    said = said.strip()
    if not said:
        raise ValueError("say what happened: what you ran, what you expected, what you got")
    if len(said) > LONGEST:
        raise ValueError(f"keep it under {LONGEST} characters, and leave company data out")
    row = {"date": date.today().isoformat(), "kind": kind, "about": about, "said": said, "version": __version__}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def read(path: pathlib.Path = FILE) -> tuple[list[dict], int]:
    """(the notes, how many lines could not be read)."""
    rows, bad = [], 0
    if not path.exists():
        return rows, bad
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
            if not isinstance(r, dict) or not isinstance(r["said"], str) or r["kind"] not in KINDS:
                raise ValueError
            rows.append(r)
        except (ValueError, KeyError, TypeError):
            bad += 1
    return rows, bad


def summary(rows: list[dict]) -> list[tuple[str, str, int]]:
    """(command, kind, times), most first: what keeps happening comes before what happened once."""
    seen: dict = {}
    for r in rows:
        k = (str(r.get("about") or "anything"), r["kind"])
        seen[k] = seen.get(k, 0) + 1
    return [(a, k, n) for (a, k), n in sorted(seen.items(), key=lambda x: (-x[1], x[0]))]


def add_command(sub) -> None:
    p = sub.add_parser("feedback", help="write down what was wrong, confusing, missing or slow about Margin, in "
                       "your own repository (sends nothing)",
                       epilog="exit codes: 0 written or listed, 2 nothing could be written or read")
    p.add_argument("said", nargs="?", help="what happened: what you ran, what you expected, what you got. No "
                                           "company data")
    p.add_argument("--kind", choices=KINDS, default="confusing")
    p.add_argument("--about", metavar="COMMAND", help="the command it is about, such as check")
    p.add_argument("--list", action="store_true", dest="show", help="show what has been written so far")
    p.add_argument("--json", action="store_true", help="print it as JSON")


def main(a) -> int:
    try:
        if a.show:
            rows, bad = read()
            if a.json:
                print(json.dumps({"notes": rows, "unreadable_lines": bad}, indent=1, ensure_ascii=False))
            else:
                for about, kind, n in summary(rows):
                    print(f"{about}: {kind}, {n} time{'s' if n > 1 else ''}")
                for r in rows:
                    print(f"  {r.get('date')} {r.get('about') or 'anything'} ({r['kind']}): {r['said']}")
                print(f"{len(rows)} note{'' if len(rows) == 1 else 's'} in {FILE}."
                      + (f" {bad} line{'s' if bad > 1 else ''} could not be read." if bad else ""))
            return 0
        row = add(a.said or "", a.kind, a.about)
    except (OSError, ValueError) as e:
        print(f"feedback: {e}", file=sys.stderr)
        return 2
    print(json.dumps(row, ensure_ascii=False) if a.json else
          f"Written to {FILE}. Nothing was sent. To pass it on, your owner can send the file to the address at "
          "https://trymargin.io, or use margin_submit_feedback with an account.")
    return 0
