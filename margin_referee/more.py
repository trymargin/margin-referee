"""``more``: is the next batch worth paying for? Ask after every batch, whatever runs your cases.

Trying a cheaper model on one job costs calls. Two habits save most of them: keep the results of the
version you run now, so only the new one is ever paid for, and stop as soon as going on is pointless.

    margin-referee more now.jsonl trying.jsonl --scorer pass --cost-per-case 0.004

``now.jsonl`` holds the finished results of the version you run today. ``trying.jsonl`` holds what
the new one has so far; add each batch to it and ask again. It answers one of:

* STOP: worse, beyond what looking often could cause.
* STOP: a clear answer has become unlikely. Not a pass: keep what you have.
* GO ON: the chance of each answer, and what the rest costs.

It never says "good enough" early: that takes every case, and ``check`` says it. Put the cases in a
random order before the first batch. Sorted by date or by difficulty, the first ones mislead.
"""
from __future__ import annotations

import argparse
import json
import sys

from margin_referee import experiments, forecast, stats
from margin_referee.accepted import money
from margin_referee.cases import MIN_EARLY_STOP_CASES, planned_looks, stop_early
from margin_referee.short import count

CARRY_ON, WORSE, CANNOT, POINTLESS, ALL_IN = 0, 1, 2, 3, 4


def look(now: dict, new: dict, *, batch: int, least: float = forecast.DEFAULT, candidates: int = 1,
         max_drop=None, unscored: int = 0) -> dict:
    """Where a half-finished comparison stands. ``now`` and ``new`` map a case to passed or not. ``unscored``
    counts the cases the new one ran that came back with no score: paid for, and not compared."""
    both = [k for k in now if k in new]
    done, total = len(both), len(now)
    lost, won = (sum(now[k] > new[k] for k in both), sum(new[k] > now[k] for k in both))
    left, reach = total - done - unscored, total - unscored   # only this many can ever be compared
    out = {"done": done, "of": total, "unscored": unscored, "can_be_compared": reach, "lost": lost, "won": won, "next_batch": min(batch, left)}
    if not left:
        return {**out, "answer": "finished"}
    if done < MIN_EARLY_STOP_CASES:
        return {**out, "answer": "go on", "chances": None, "next_batch": min(left, MIN_EARLY_STOP_CASES - done)}
    looks, pairs = planned_looks(reach, batch), [(k, now[k], new[k]) for k in both]

    def bound(ps, family):
        return stats.paired_bound([(b, c) for _, b, c in ps], z=stats.family_z(family), max_drop=max_drop)
    if stop_early(pairs, reach, looks, bound, candidates):
        return {**out, "answer": "worse"}
    chances = forecast.during(done, int(sum(now[k] for k in both)), lost, won, reach, candidates=candidates,
                              max_drop=max_drop)
    clear = chances["holds"] + chances["worse"]
    return {**out, "answer": "go on" if clear >= least else "pointless", "chances": chances}


def plain(r: dict, cost=None) -> str:
    left = r["of"] - r["done"] - r["unscored"]
    seen = (f"{r['done']} of {r['of']} cases{'' if r['answer'] == 'finished' else ' so far'}: {r['lost']} passed before and fail now, "
            f"{r['won']} the other way.")
    if r["unscored"]:
        seen += f" {r['unscored']} more ran and came back with no score, so nothing is known about them."
    saved = f" That leaves {count(left, 'case')} unpaid" + (f", about {money(left * cost)}." if cost is not None else ".")
    if r["answer"] == "finished":
        return f"ALL IN. {seen}\nAsk `check` for the verdict: this command never gives one."
    if r["answer"] == "worse":
        return f"STOP: it is worse. {seen}\nIf the cases came in a random order, chance and looking often do not explain that many.{saved}"
    if r["answer"] == "pointless":
        return (f"STOP: going on is unlikely to settle it. This is not a pass. {seen}\nA clear answer at "
                f"{r['can_be_compared']} cases has about a {r['chances']['holds'] + r['chances']['worse']:.0%} chance.{saved}")
    first = f"GO ON with the next {r['next_batch']}. {seen}"
    if r["chances"] is None:
        return f"{first}\nUnder {MIN_EARLY_STOP_CASES} cases nothing can be told apart from luck."
    c = r["chances"]
    return (f"{first}\nAt {r['can_be_compared']} cases, going by these: holds up {c['holds']:.0%}, worse {c['worse']:.0%}, too "
            f"close to call {c['too_close']:.0%}. A forecast, not a verdict.")


def main(a) -> int:
    try:
        if a.batch < 1 or (a.cost_per_case is not None and not 0 <= a.cost_per_case < 1e9) or a.candidates < 1:
            raise ValueError("--batch and --candidates are 1 or more, and --cost-per-case is dollars")
        stats.check_max_drop(a.max_drop)
        sides, ran, again = [], set(), False
        for path in (a.now, a.trying):
            events = experiments.load(path)
            if any(experiments.group_of(e) for e in events):
                raise ValueError("these cases declare groups; cases that belong together are fewer chances than they "
                                 "look, so stopping early on them would be too sure. Run them all and use `check`")
            ran = {experiments._key(e) for e in experiments._roots(events)}   # of the one being tried, at the end
            got = experiments.cases(events, a.scorer, a.threshold)[0]
            again = again or any(len(t) > 1 for t in got.tries.values())
            sides.append({k: v[0] for k, v in got.items()})
        if again:
            raise ValueError("some cases here were run more than once, and a forecast from whole cases would miss one that "
                             "passes less often than before. Run them all and use `check`")
        if not sides[0]:
            raise ValueError(f"no scored case in {a.now}")
        if stray := sides[1].keys() - sides[0].keys():
            raise ValueError(f"{len(stray)} cases in {a.trying} have no result in {a.now}, such as {sorted(map(str, stray))[0]}")
        r = look(*sides, batch=a.batch, candidates=a.candidates, max_drop=a.max_drop,
                 unscored=len((ran & sides[0].keys()) - sides[1].keys()))
    except (OSError, ValueError) as exc:
        print(f"more: {exc}", file=sys.stderr)
        return CANNOT
    print(json.dumps(r, indent=1) if a.json else plain(r, a.cost_per_case))
    return {"go on": CARRY_ON, "worse": WORSE, "finished": ALL_IN, "pointless": POINTLESS}[r["answer"]]


def add_command(sub) -> None:
    p = sub.add_parser("more", help="is the next batch of cases worth paying for? Ask after each batch "
                       "(free, no network)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                       epilog="exit codes: 0 go on, 1 stop: it is worse, 2 it could not say, 3 stop: a clear "
                       "answer is unlikely, 4 every case is in: run check")
    p.add_argument("now", help="finished results of the version you run today")
    p.add_argument("trying", help="results so far of the one you are trying")
    p.add_argument("--scorer", default="passed", help="the score that says pass or fail (default passed)")
    p.add_argument("--threshold", type=float, default=1.0)
    p.add_argument("--batch", type=int, default=20, help="cases in a batch, the same all the way (default 20)")
    p.add_argument("--cost-per-case", type=float, metavar="USD", help="what one case costs on the new one")
    p.add_argument("--candidates", type=int, default=1, help="how many models you are trying on these cases")
    p.add_argument("--max-drop", type=float, metavar="POINTS", help="your own bar, as in check")
    p.add_argument("--json", action="store_true")
