"""Which model should do this job, and should a cheaper one try first? From your own pass rates and cost per try.

Arithmetic on what you measured, never a forecast from other people's results: on 88 past switches across 29
jobs, other customers' tests missed a job's change in pass rate by about 10 points, no better than guessing "no change"
(2026-12-27). Costs are in any one unit: dollars, or the share of a plan's weekly limit.

A cheaper model going first saves money over the stronger one alone only when it passes more often than its cost
as a share of the stronger one's: ``cheap + (1 - p) * strong < strong``.
"""
from __future__ import annotations

import itertools
import json
import math
import re
import sys
from typing import NamedTuple, Optional

from margin_referee import checkup

Z = 1.96  # a 95% range on a counted pass rate
FEW = 20  # fewer failed cases than this say little about a rescue rate


class Option(NamedTuple):
    name: str
    rate: float
    cost: float
    low: float
    high: float
    tried: Optional[int]          # None: a bare rate, so how sure it is is not known
    passed: Optional[dict] = None  # case -> bool, when read from a file
    notes: tuple = ()


def span(passed: int, tried: int) -> tuple[float, float]:
    """Wilson's 95% range for a pass rate."""
    p, z2 = passed / tried, Z * Z
    mid, half = p + z2 / (2 * tried), Z * math.sqrt(p * (1 - p) / tried + z2 / (4 * tried * tried))
    return max(0.0, (mid - half) / (1 + z2 / tried)), min(1.0, (mid + half) / (1 + z2 / tried))


def parse(text: str, scorer: str = "passed", threshold: float = 1.0) -> Option:
    """``NAME=41/88@0.59``, ``NAME=0.47@0.59`` or ``NAME=scored-run.jsonl@0.59``."""
    name, eq, rest = text.partition("=")
    what, at, cost_text = rest.rpartition("@")
    if not (name.strip() and eq and what and at):
        raise ValueError(f"{text!r} should read NAME=PASSED/TRIED@COST_PER_TRY, such as small=41/88@0.59")
    try:
        cost = float(cost_text.lstrip("$"))
    except ValueError:
        raise ValueError(f"{cost_text!r} in {text!r} is not a cost") from None
    if not (math.isfinite(cost) and cost >= 0):
        raise ValueError(f"the cost in {text!r} has to be zero or more")
    cases, notes = None, []
    passed, slash, tried = what.partition("/")
    if slash and passed.isdigit() and tried.isdigit():
        k, n = int(passed), int(tried)
    else:
        try:
            rate = float(what)
        except ValueError:
            with open(what, encoding="utf-8") as f:
                text_in = f.read()
            rows = checkup.read_results(text_in, scorer=scorer, threshold=threshold)
            if len(models := {r.model for r in rows}) > 1:
                raise ValueError(f"{what} holds {len(models)} models; give each its own file") from None
            tries = [r for r in rows if r.passed is not None]
            if not tries:
                raise ValueError(f"no case in {what} has a {scorer!r} score (name yours with --scorer)") from None
            cases = {}
            for r in tries:  # a case with several tries passed only if every one did; the rate counts each try
                cases[r.case] = cases.get(r.case, True) and r.passed
            k, n = sum(r.passed for r in tries), len(tries)
            if all(re.fullmatch(r"case-\d+", c) and c not in text_in for c in cases):
                notes.append(f"{name.strip()}: the rows have no id, so cases are matched by their order in the file. Give each "
                             'an "id" unless the order is the same in every file')
            if n < len(rows):
                notes.append(f"{name.strip()}: {len(rows) - n} rows had no score and were left out")
            if n > len(cases):
                notes.append(f"{name.strip()}: {n} tries on {len(cases)} cases. Tries of one case are alike, so the real "
                             "range is wider than the one shown")
        else:
            if not 0 <= rate <= 1:
                raise ValueError(f"the pass rate in {text!r} is a share from 0 to 1")
            return Option(name.strip(), rate, cost, rate, rate, None)
    if not 0 <= k <= n or not n:
        raise ValueError(f"{what} is not a count of passes out of tries")
    return Option(name.strip(), k / n, cost, *span(k, n), n, cases, tuple(notes))


def rescue(first: Option, second: Option, p1: float, p2: float) -> tuple[float, float, int]:
    """How often ``second`` passes a job ``first`` failed: ``(low, high, failed cases it was measured on)``.

    Measured, with its 95% range, when both were scored on the same cases. Otherwise (0 cases) the low end is the least
    the two pass rates allow, and the high end is ``second``'s usual rate: jobs one model fails are mostly the hard
    ones, so it can do better than that but seldom does."""
    if first.passed and second.passed:
        failed = [c for c in first.passed.keys() & second.passed.keys() if not first.passed[c]]
        if failed:
            return *span(sum(second.passed[c] for c in failed), len(failed)), len(failed)
    return (max(0.0, (p2 - p1) / (1 - p1)) if p1 < 1 else 0.0), p2, 0


def outcome(p1: float, c1: float, p2: float = 0.0, c2: float = 0.0, *, caught: float = 1.0) -> dict:
    """One job, on average: what is spent, and the share that ends finished, known failed, or wrong unnoticed."""
    retried = caught * (1 - p1) if c2 or p2 else 0.0
    left = retried * (1 - p2)
    failed = caught * (left if retried else 1 - p1)
    finished = p1 + retried * p2
    return {"spend": c1 + retried * c2, "finished": finished, "failed": failed,
            "unnoticed": max(0.0, 1 - finished - failed)}


def plans(options: list, *, caught: float = 1.0, high: bool = False) -> list[dict]:
    """Every plan, a second try counted at the low end of its rescue rate, or at the high end."""
    out = []
    for o in options:
        out.append({"plan": o.name, "first": o, "then": None, "rescue": None,
                    **outcome(o.rate, o.cost, caught=caught)})
    for a, b in itertools.permutations(options, 2):
        if a.cost < b.cost:
            q = rescue(a, b, a.rate, b.rate)
            ends = [outcome(a.rate, a.cost, x, b.cost, caught=caught) for x in q[:2]]
            out.append({"plan": f"{a.name}, then {b.name}", "first": a, "then": b, "rescue": q, **ends[high],
                        "finished_most": ends[1]["finished"]})
    return out


def total(p: dict, by_hand: float, unnoticed: float) -> float:
    return p["spend"] + p["failed"] * by_hand + p["unnoticed"] * unnoticed


def _best(options, by_hand, unnoticed, caught, high=False) -> str:
    return min(plans(options, caught=caught, high=high), key=lambda p: (total(p, by_hand, unnoticed), p["plan"]))["plan"]


def across(options, by_hand, unnoticed, caught) -> tuple[list[str], str, float]:
    """Tried at five points across the range of each pass rate: ``(the other plans that win somewhere, the plan that
    loses least where it is not the best, how much that is a job)``.

    Two models, 1,500 made-up situations at each size, none of them settled: at 50 cases the best guess cost 9.4% more
    on average than the true best plan and the plan that risks least 1.6% (1 time in 20 above 42% and 11%); at 200 cases
    3.3% and 0.3%. A pass rate outside its 95% range can make it dearer than the figure given (2026-12-28)."""
    points = [sorted({o.low + (o.high - o.low) * i / 4 for i in range(5)} | {o.rate}) if o.tried else [o.rate]
              for o in options]
    won, lose = set(), {}
    for rates in itertools.product(*points):
        at = [o._replace(rate=r) for o, r in zip(options, rates)]
        for high in (False, True):
            costs = {p["plan"]: total(p, by_hand, unnoticed) for p in plans(at, caught=caught, high=high)}
            least = min(costs, key=lambda k: (costs[k], k))
            won.add(least)
            for k, c in costs.items():
                lose[k] = max(lose.get(k, 0.0), c - costs[least])
    safest = min(lose, key=lambda k: (lose[k], k))
    return sorted(won - {_best(options, by_hand, unnoticed, caught)}), safest, lose[safest]


def look(options: list, *, by_hand: Optional[float] = None, unnoticed: float = 0.0, caught: float = 1.0) -> dict:
    rows = sorted(plans(options, caught=caught), key=lambda p: (p["spend"], -p["finished"]))
    r = {"strategy": True, "plans": [], "first_tries": [], "break_even": [], "best": None,
         "steady": None, "could_also_be": None, "safest": None, "safest_loses_at_most": None}
    for p in rows:
        r["plans"].append({
            "plan": p["plan"], "second_try": bool(p["then"]), "spend_per_job": p["spend"], "finished": p["finished"],
            "finished_most": p.get("finished_most", p["finished"]), "unnoticed": p["unnoticed"],
            "spend_per_finished_job": p["spend"] / p["finished"] if p["finished"] else None,
            "total_per_job": None if by_hand is None else total(p, by_hand, unnoticed)})
    for a, b in itertools.permutations(options, 2):
        if a.cost < b.cost and caught:
            need = a.cost / (caught * b.cost) + 1 - 1 / caught  # a miss is not retried, so it saves a try too
            r["first_tries"].append({"first": a.name, "then": b.name, "has_to_pass": max(0.0, need), "passes": a.rate,
                                     "low": a.low, "high": a.high, "saves": a.rate > need})
    if by_hand is None:  # the one number that picks between spending less and finishing more
        singles = sorted((p for p in rows if not p["then"]), key=lambda p: p["spend"])
        for a, b in zip(singles, singles[1:]):
            if b["failed"] < a["failed"]:
                r["break_even"].append({"cheaper": a["plan"], "stronger": b["plan"],
                                        "failure_costs": (b["spend"] - a["spend"]) / (a["failed"] - b["failed"])})
    else:
        r["best"] = _best(options, by_hand, unnoticed, caught)
        r["could_also_be"], r["safest"], r["safest_loses_at_most"] = across(options, by_hand, unnoticed, caught)
        r["steady"] = not r["could_also_be"]
    r["counted"] = all(o.tried for o in options)
    r["notes"] = [n for o in options for n in o.notes]
    for a, b in itertools.combinations([o for o in options if o.passed], 2):
        if apart := len(a.passed.keys() ^ b.passed.keys()):
            r["notes"].append(f"{a.name} and {b.name}: {apart} cases were run by only one of them, so their pass rates are not "
                              "like for like")
    r["rescues"] = [{"first": p["first"].name, "then": p["then"].name, "low": p["rescue"][0], "high": p["rescue"][1],
                     "measured_on": p["rescue"][2]} for p in rows if p["then"]]
    return r


def add_command(sub) -> None:
    p = sub.add_parser("strategy", help="which model should do this job, and should a cheaper one try first? from your "
                       "own pass rates and cost per try (free, no key)",
                       epilog="exit codes: 0 no other plan wins across the range of your pass rates, 1 one could, "
                              "or --by-hand was not given, 2 it could not be worked out. Never a verdict")
    p.add_argument("options", nargs="+", metavar="NAME=PASSED/TRIED@COST",
                   help="one model, or one model at one effort level: how many of your cases it passed and what a try costs, "
                        "such as small=41/88@0.59. In place of the count, a scored run (small=monday.jsonl@0.59) or a bare "
                        "share (0.47)")
    p.add_argument("--by-hand", type=float, metavar="COST", help="what a job costs you when every try failed: a person's "
                   "time, or the sale. Needed to name one best plan")
    p.add_argument("--caught", type=float, default=1.0, metavar="SHARE",
                   help="share of failures your check notices, from 0 to 1 (default 1: all of them)")
    p.add_argument("--unnoticed", type=float, default=0.0, metavar="COST", help="what a failure nobody notices costs")
    p.add_argument("--unit", default="$", help='what the costs are in, such as "%% of the week" (default $)')
    p.add_argument("--scorer", default="passed", help="the score to read in a scored run (default passed)")
    p.add_argument("--threshold", type=float, default=1.0)
    p.add_argument("--json", action="store_true", help="print it all as JSON")


def main(a) -> int:
    def cost(x: float) -> str:
        n = f"{x:,.2f}" if x >= .1 or not x else f"{x:,.3g}"
        return f"${n}" if a.unit == "$" else f"{n}{'' if a.unit.startswith('%') else ' '}{a.unit}"
    try:
        options = [parse(t, a.scorer, a.threshold) for t in a.options]
        if len({o.name for o in options}) < len(options):
            raise ValueError("two options have the same name")
        if len(options) > 5:
            raise ValueError("five options at most")
        if not 0 <= a.caught <= 1:
            raise ValueError("--caught is a share from 0 to 1")
        if any(x is not None and not (math.isfinite(x) and x >= 0) for x in (a.by_hand, a.unnoticed)):
            raise ValueError("--by-hand and --unnoticed are costs, zero or more")
        if a.caught < 1 and not a.unnoticed and a.by_hand is not None:
            raise ValueError("--caught below 1 needs --unnoticed: say what a failure nobody notices costs")
        r = look(options, by_hand=a.by_hand, unnoticed=a.unnoticed, caught=a.caught)
    except (OSError, ValueError) as e:
        print(f"strategy: {e}", file=sys.stderr)
        return 2
    r.update(unit=a.unit, by_hand=a.by_hand, caught=a.caught, unnoticed_cost=a.unnoticed)
    code = 0 if r["best"] and r["steady"] and r["counted"] else 1
    if a.json:
        print(json.dumps(r, indent=1))
        return code
    for p in r["plans"]:
        done = ("at least " if p["second_try"] else "") + f"{p['finished']:.0%}"
        print(f"{p['plan']}: spends {cost(p['spend_per_job'])} a job, finishes {done}"
              + (f", {p['unnoticed']:.0%} wrong and unnoticed" if p["unnoticed"] > .0005 else "")
              + ("" if p["total_per_job"] is None else f"; {cost(p['total_per_job'])} with failures counted"))
    print()
    for q in r["rescues"]:
        if q["measured_on"]:
            print(f"{q['then']} passed between {q['low']:.0%} and {q['high']:.0%} of what {q['first']} failed, measured on "
                  f"{q['measured_on']} case{'s'[:q['measured_on'] != 1]}. The lower figure is used above."
                  + (" That is too few to rely on." if q["measured_on"] < FEW else ""))
        else:
            print(f"How often {q['then']} rescues what {q['first']} fails is not known from counts. The least it can be, "
                  f"{q['low']:.0%}, is used above. Score both on the same cases to measure it.")
    for f in r["first_tries"]:
        close = f["low"] <= f["has_to_pass"] <= f["high"] and f["low"] < f["high"]
        print(f"{f['first']} before {f['then']}: spends less than {f['then']} alone when it passes more than "
              f"{100 * f['has_to_pass']:.3g}% of jobs. It passes {f['passes']:.0%}"
              + (f" (between {f['low']:.0%} and {f['high']:.0%})" if f["low"] < f["high"] else "")
              + (": too close to call." if close else ": it does." if f["saves"] else ": it does not."))
    for b in r["break_even"]:
        print(f"{b['stronger']} is worth its price over {b['cheaper']} once a failed job costs you more than "
              f"{cost(b['failure_costs'])}.")
    if r["best"]:
        others = [repr(x) for x in r["could_also_be"]]
        named = " or ".join(others) if len(others) < 4 else f"{len(others)} other plans"
        print(f"Cheapest with failures counted: {r['best']}." + ("" if r["steady"] else
              f" Your pass rates are not known well enough to rule out {named}: "
              "test more cases before you rely on it."))
        if not r["steady"]:
            print(f"If you have to choose now, {r['safest']!r} risks the least: across the range of your pass rates it costs at "
                  f"most {cost(r['safest_loses_at_most'])} a job more than the best plan.")
    else:
        print("Add --by-hand (what a job costs when every try failed) to name one plan.")
    if not r["counted"]:
        print("A bare share does not say how sure it is: give passes and tries, such as 41/88.")
    for n in r["notes"]:
        print(f"{n}.")
    print("This assumes a try costs the same on hard jobs as on easy ones. Arithmetic on the numbers you gave, never a "
          "verdict on a change.")
    return code
