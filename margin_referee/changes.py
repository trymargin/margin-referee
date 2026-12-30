"""``changes``: what is different since the version you run, so an agent can decide about a new one.

The list ships inside the package and nothing is fetched: install the new version beside the old one
(``uvx margin-referee@<new> changes --since <old>``) and it says what it adds, what it breaks, and
which versions can give another answer on the same files. Those are the ones to run beside your
pinned version before you move the pin.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

LIST = pathlib.Path(__file__).with_name("changes.json")


def number(text: str) -> tuple:
    if not re.fullmatch(r"\d+(\.\d+){1,3}", text or ""):
        raise ValueError(f"{text!r} is not a version number like 0.1.23")
    return tuple(int(part) for part in text.split("."))


def since(old: str) -> dict:
    rows = json.loads(LIST.read_text(encoding="utf-8"))
    first, last = rows[-1]["version"], rows[0]["version"]
    if number(old) > number(last):
        raise ValueError(f"this copy is {last}, older than {old}: run the newer one")
    new = [r for r in rows if number(r["version"]) > number(old)]
    return {"since": old, "this_version": last, "versions": new,
            "can_change_an_old_verdict": [r["version"] for r in new if r["old_verdict_can_change"]],
            "breaks": [r["version"] for r in new if r["breaks"]],
            # the list starts somewhere: an older pin has changes that nobody wrote down
            "list_starts_at": first, "older_changes_not_listed": number(old) < _before(first)}


def _before(version: str) -> tuple:
    *head, tail = number(version)
    return (*head, tail - 1)


def plain(r: dict) -> str:
    if not r["versions"]:
        return f"Nothing is newer than {r['since']} in this copy ({r['this_version']})."
    out = [f"{len(r['versions'])} version{'s' * (len(r['versions']) > 1)} since {r['since']}, newest first:"]
    for v in r["versions"]:
        adds = f" Adds {', '.join(v['adds'])}." if v["adds"] else ""
        out.append(f"\n{v['version']}  {v['date']}\n  {v['changes']}{adds}")
        out += [f"  CAN CHANGE AN OLD VERDICT: {v.get('why')}"] * v["old_verdict_can_change"]
        out += [f"  BREAKS: {v['breaks']}"] * bool(v["breaks"])
    out += [f"\nChanges before {r['list_starts_at']} are not in this list."
            ] * r["older_changes_not_listed"]
    if r["can_change_an_old_verdict"]:
        out.append("\nBefore you move the pin: run your own checks on both versions, on the same "
                   "files, and compare the exit codes and the verdicts.")
    return "\n".join(out)


def main(a) -> int:
    try:
        r = since(a.since)
        print(json.dumps(r, indent=2) if a.json else plain(r))
    except (OSError, ValueError, LookupError, TypeError) as exc:   # a broken list is no answer
        print(f"changes: {exc}", file=sys.stderr)
        return 2
    return 1 if r["can_change_an_old_verdict"] or r["breaks"] else 0


def add_command(sub) -> None:
    p = sub.add_parser("changes", help="what is different since the version you run, and which "
                       "versions can change an old verdict (free, no network)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                       epilog="exit codes: 0 nothing that can change an old verdict, 1 something can "
                       "or breaks: compare both versions first, 2 it could not say")
    p.add_argument("--since", required=True, metavar="VERSION", help="the version you run now")
    p.add_argument("--json", action="store_true")
