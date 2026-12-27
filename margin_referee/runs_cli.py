"""``runs`` and ``corrections``: what your agents did, and what people changed. Kept apart from cli.py for its size."""
from __future__ import annotations

import argparse
import json
import sys

from margin_referee import corrections, expect, trajectory


def runs(a) -> int:
    try:
        runs = trajectory.load(sys.stdin.read() if a.file == "-" else
                               open(a.file, encoding="utf-8").read())
        policy = trajectory.policy(json.load(open(a.policy, encoding="utf-8"))) if a.policy else None
        cases = expect.load(open(a.expect, encoding="utf-8").read()) if a.expect else None
    except (OSError, ValueError) as exc:
        print(f"could not read the input: {exc}")
        return 2
    if a.scores and not cases:
        print("--scores writes how each expected conversation ended: give --expect too")
        return 2
    if not runs:
        print("nothing to check: no runs with spans in the input. A log in your own shape needs a small converter: see runs --help")
        return 2
    outward = [n.strip() for n in a.outward.split(",") if n.strip()] if a.outward else None
    r = trajectory.report(runs, policy=policy, outward=outward)
    ended = expect.report(cases, runs) if cases else None
    if a.scores:
        try:
            with open(a.scores, "w", encoding="utf-8") as fh:
                fh.write(expect.scores(ended))
        except OSError as exc:
            print(f"could not write the scores: {exc}")
            return 2
    if a.json:
        doc = trajectory.counts_only(r) if a.counts_only else r
        if ended:
            doc = {**doc, "expected": {k: v for k, v in ended.items() if k not in ("rows", "never_seen") or not a.counts_only}}
        print(json.dumps(doc, indent=2))
    elif a.counts_only:
        for c, v in r["by_check"].items():
            print(f"{c}: {v['findings']} finding(s) in {v['runs']} of {r['runs']} runs")
    else:
        for f in r["findings"]:
            print(f"run {f['run_id']}: {f['check']}: {f['why']}")
        print(f"{r['runs_flagged']} of {r['runs']} runs flagged")
    if outward and (left := trajectory.not_counted(runs, outward)):
        print(f"NOTE: --outward replaces the built-in words, so these were not treated as outward: {', '.join(left)}",
              file=sys.stderr)
    if not a.json:   # both text forms: "0 findings" alone would read as clean
        if r["follow_ups_checked"]:
            print(f"{r['follow_ups_checked']} follow-up(s) checked against replies")
        if r["follow_ups_not_checked"]:
            print(f"{r['follow_ups_not_checked']} follow-up(s) NOT checked: the log has no replies, "
                  "no times to put them in order, no contact, or an answer of yours "
                  "that may not have arrived")
        if ended:
            print(expect.plain({**ended, "rows": [], "never_seen": []} if a.counts_only else ended))
    return 1 if r["findings"] or (ended and ended["right"] < ended["conversations"]) else 0


def corrections_(a) -> int:
    today = corrections.today_utc()
    try:
        with open(a.file, encoding="utf-8") as fh:
            text = fh.read()
        rows = corrections.load(text, a.shop)
        if not 1 <= a.keep_days <= 3650:
            raise ValueError("--keep-days is from 1 to 3650")
        held, removed = corrections.remember(rows, a.out, today, a.keep_days)
        files, r = corrections.build(held, today, a.keep_days)
        r = {**r, "decisions": len(rows), "held": len(held), "removed": removed}
        if others := sum(1 for line in text.splitlines() if line.strip()) - len(rows):
            r["left_out"]["for another shop"] = others   # 80 of 100 once went unread with no word about it
        corrections.write(files, held, a.out, today)
    except (OSError, ValueError, KeyError, OverflowError) as exc:
        print(f"could not make cases: {exc}")
        return 2
    except RecursionError:
        print("could not make cases: a value in the file is nested too deeply to compare")
        return 2
    print(json.dumps(r, indent=2) if a.json else corrections.plain(r))
    return 0


def add_commands(sub) -> None:
    rn = sub.add_parser("runs", help="read whole agent runs and flag claims with no receipt, required checks skipped before an "
                        "outward action, double sends and same-way retries (free, runs nothing, reads structure only)",
                        formatter_class=argparse.RawDescriptionHelpFormatter, description=trajectory.__doc__, epilog="exit codes: 0 "
                        "nothing flagged, 1 at least one finding, or with --expect a conversation that went wrong or cannot be told, "
                        "2 nothing to check or input unreadable\n" + trajectory.CONVERTER)
    rn.add_argument("file", help="the run log (JSON with runs, one run, or JSON lines), or - for stdin")
    rn.add_argument("--policy", help="JSON {outward action name: [required check names]}; a list inside the "
                    "list means one of them is enough")
    rn.add_argument("--outward", help="comma-separated tool span names that act on the outside "
                    "world (default: names containing send, post, publish, outbox, pay, email, submit)")
    rn.add_argument("--expect", metavar="FILE", help="how each test conversation should end, as JSON lines: {\"run_id\", "
                    "\"must\": [steps that have to have worked], \"never\": [steps that must not have happened], \"end\": "
                    "{\"booking.status\": \"confirmed\"}}. Read from what the agent did, never from what it said")
    rn.add_argument("--scores", metavar="FILE", help="with --expect: write one scored line for each conversation; "
                    "`check old.jsonl new.jsonl --scorer ended_right` then compares two versions of the agent")
    rn.add_argument("--counts-only", action="store_true",
                    help="print only how often each check fired: no run ids, no span names")
    rn.add_argument("--json", action="store_true", help="print the whole report as JSON")
    co = sub.add_parser("corrections", help="turn a person's edits and rejections into test cases on your own machine, one shop "
                        "at a time (free, prints counts and field names only)",
                        formatter_class=argparse.RawDescriptionHelpFormatter, description=corrections.__doc__,
                        epilog="exit codes: 0 cases written, 2 input unreadable or more than one shop")
    co.add_argument("file", help="the decisions, as JSON lines")
    co.add_argument("--out", required=True, help="the folder for this shop's cases")
    co.add_argument("--shop", default="", help="the one shop to read, when the file holds several")
    co.add_argument("--keep-days", type=int, default=90, help="days after the decision that a case may be kept (default 90)")
    co.add_argument("--json", action="store_true", help="print the report as JSON")
