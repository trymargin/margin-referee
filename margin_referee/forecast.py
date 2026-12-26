"""How likely is a clear answer, before you pay for the run, and while it runs?

A forecast is never a verdict. It can save a run that would end too close to call; it can never stand
in for "holds up", whatever the chance it gives. Stopping a run because a clear answer has become
unlikely cannot turn a bad change into a pass: it only ever ends in "too close to call".

Every simulated run is judged by the same bound the verdict uses (``stats.bound_from_counts``).
"""
from __future__ import annotations

import json
import math
import pathlib
import random
import sys
from functools import lru_cache
from typing import Optional

from margin_referee import cases as cases_mod
from margin_referee import experiments, stats

DRAWS = 2000
#: What the cases left to run are allowed to look like before there is any data: one case's worth
#: of belief, spread as a change that alters nothing much would spread it.
PRIOR = {"lost": 0.05, "won": 0.05, "both_pass": 0.80, "both_fail": 0.10}


@lru_cache(maxsize=64)   # the bound is the slow part, and many simulated runs end on the same counts
def _judge(n: int, *, candidates: int, looks: int, max_drop: Optional[float]):
    z = stats.family_z(max(1, candidates) * max(1, looks))
    floor = stats.gate_floor(max(1, candidates), stats.bar_threshold(max_drop))

    @lru_cache(maxsize=None)
    def judge(base: int, lost: int, won: int) -> str:
        pb = stats.bound_from_counts(n, base, lost, won, z=z, max_drop=max_drop)
        if pb is None:
            return "too_close"
        return "worse" if pb.worse else "holds" if pb.supported and n >= floor else "too_close"
    return judge


def _run(rng: random.Random, m: int, rates: tuple) -> tuple[int, int, int]:
    """(lost, won, both passed) among ``m`` more cases."""
    lost = won = both = 0
    a, b, c = rates[0], rates[0] + rates[1], rates[0] + rates[1] + rates[2]
    for _ in range(m):
        u = rng.random()
        if u < a:
            lost += 1
        elif u < b:
            won += 1
        elif u < c:
            both += 1
    return lost, won, both


def _share(tally: dict, draws: int) -> dict:
    return {k: round(tally.get(k, 0) / draws, 3) for k in ("holds", "worse", "too_close")}


def before(n: int, *, base: float, changed: float, drop: float = 0.0, candidates: int = 1, looks: int = 1,
           max_drop: Optional[float] = None, draws: int = DRAWS) -> dict:
    """The chance of each answer on ``n`` cases if the change is truly ``drop`` worse. ``base`` is the
    pass rate now, ``changed`` the share of cases whose result differs between the two sides."""
    if not 0 <= base <= 1 or drop > base:
        raise ValueError("these rates cannot happen together: more would be lost than passes today")
    # with nearly everything passing little can be won back, and with nearly nothing little lost
    changed = min(max(changed, drop), drop + 2 * (1 - base), 2 * base - drop)
    lost, won = (changed + drop) / 2, (changed - drop) / 2
    judge, rng, tally = _judge(n, candidates=candidates, looks=looks, max_drop=max_drop), random.Random(7), {}
    for _ in range(draws):
        lo, wo, both = _run(rng, n, (lost, won, base - lost))
        a = judge(both + lo, lo, wo)
        tally[a] = tally.get(a, 0) + 1
    return _share(tally, draws)


def during(done: int, base: int, lost: int, won: int, total: int, *, candidates: int = 1, looks: int = 1,
           max_drop: Optional[float] = None, draws: int = DRAWS, seed: int = 7) -> dict:
    """The chance of each answer at ``total`` cases, from the ``done`` cases so far."""
    cells = {"lost": lost, "won": won, "both_pass": base - lost, "both_fail": done - base - won}
    judge = _judge(total, candidates=candidates, looks=looks, max_drop=max_drop)
    rng, tally = random.Random(seed), {}
    for _ in range(draws):
        g = [rng.gammavariate(cells[k] + PRIOR[k], 1) for k in PRIOR]
        s = sum(g)
        lo, wo, both = _run(rng, total - done, tuple(x / s for x in g[:3]))
        a = judge(base + lo + both, lost + lo, won + wo)
        tally[a] = tally.get(a, 0) + 1
    return _share(tally, draws)


def unlikely(pairs: list, total: int, least: float, *, candidates: int = 1, looks: int = 1,
             max_drop: Optional[float] = None) -> str:
    """Why a run should stop now, or "" to go on: the chance of a clear answer fell under ``least``."""
    n = len(pairs)
    if n >= total or not least:
        return ""
    lost = sum(b > c for _, b, c in pairs)
    won = sum(c > b for _, b, c in pairs)
    p = during(n, int(sum(b for _, b, _ in pairs)), lost, won, total, candidates=candidates, looks=looks,
               max_drop=max_drop, draws=400)
    clear = p["holds"] + p["worse"]
    return "" if clear >= least else (
        f"stopped after {n} of {total} cases: running the rest had about a {clear:.0%} chance of a clear "
        "answer. That is a forecast, not a verdict")


def cases_for(chance: float, *, base: float, changed: float, candidates: int = 1,
              max_drop: Optional[float] = None, limit: int = 3000) -> Optional[int]:
    """About how many cases give ``chance`` of "holds up" to a change that is exactly as good. To the
    next 25, because the forecast itself is only good to a few points."""
    lo, hi = 1, limit // 25

    def enough(k):
        return before(25 * k, base=base, changed=changed, candidates=candidates, max_drop=max_drop,
                      draws=400)["holds"] >= chance
    if not enough(hi):
        return None
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if enough(mid) else (mid + 1, hi)
    return 25 * lo


def measured(baseline: str, candidate: str, scorer: str, threshold: float) -> dict:
    """The pass rate and how many results change, from two runs you already have."""
    b, _ = experiments.cases(experiments.load(baseline), scorer, threshold)
    c, _ = experiments.cases(experiments.load(candidate), scorer, threshold)
    both = b.keys() & c.keys()
    if len(both) < 20:
        raise ValueError(f"only {len(both)} cases are in both runs; 20 are needed to say anything from them")
    return {"base": round(sum(b[k][0] for k in both) / len(both), 4), "from_cases": len(both),
            "changed": round(sum(b[k][0] != c[k][0] for k in both) / len(both), 4)}


# --- learning from your own finished runs --------------------------------------------------------------

#: The stop levels tried, lowest first, and the one used until enough runs have been seen.
LEVELS, DEFAULT = (0.02, 0.05, 0.10, 0.15, 0.20), 0.05
#: Finished runs with a clear answer needed before a level is learned, and the most of them, as a
#: share, that a level may have cut short.
ENOUGH, MAY_CUT = 10, 0.05
#: A run we stop never shows whether stopping was right, so with ``auto`` one in this many goes on.
TO_THE_END = 10
#: Runs read back, and the ones of them a level is learned from.
KEPT, LEARN_FROM = 200, 30


def remember(path: pathlib.Path, pairs: list, suite, *, candidates: int, max_drop: Optional[float],
             stop_below: float = 0.0, finished: bool = True) -> None:
    """Keep a run's pattern on this machine: one letter for each case in the order it ran, l
    lost, w won, p both passed, f both failed, and hashes of the cases. No text, no names. A run that was
    cut short is kept as one, so it counts towards the next one that goes to its end. Never
    raises: a full disk must not cost the verdict that was just paid for."""
    row = {"cells": "".join("l" if b > c else "w" if c > b else "p" if b else "f" for _, b, c in pairs),
           "candidates": candidates, "max_drop": max_drop, "suite": sorted(suite),
           "stop_below": stop_below, "finished": finished}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size > 5_000_000:   # only the last runs are ever read
            path.write_text("\n".join(path.read_text(encoding="utf-8").splitlines()[-KEPT:]) + "\n", encoding="utf-8")
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
    except OSError:
        pass


def history(path: pathlib.Path) -> list[dict]:
    out = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()[-KEPT:]
    except (OSError, ValueError):
        return out
    for line in lines:
        try:
            r = json.loads(line)
            drop = r.get("max_drop")
            if isinstance(r["cells"], str) and not r["cells"].strip("lwpf") and isinstance(r["suite"], list) \
                    and type(r.get("candidates", 1)) is int and (drop is None or 0 < float(drop) < 1):
                out.append(r)
        except (ValueError, KeyError, TypeError):
            continue   # a half-written line is one lost lesson, not a reason to stop
    return out


def _counts(cells: str) -> tuple[int, int, int]:
    return cells.count("p") + cells.count("l"), cells.count("l"), cells.count("w")


def learn(runs: list[dict], *, orders: int = 4) -> dict:
    """The stop level that would have saved the most on these finished runs while cutting short at most
    ``MAY_CUT`` of the ones that had a clear answer. Too few of those: the default, and it says so."""
    rng = random.Random(5)
    cut, saved, clear, total = dict.fromkeys(LEVELS, 0), dict.fromkeys(LEVELS, 0.0), 0, 0
    for r in [r for r in runs if r.get("finished", True)][-LEARN_FROM:]:
        cells, k, drop = r["cells"], int(r.get("candidates") or 1), r.get("max_drop")
        n = len(cells)
        if n <= cases_mod.MIN_EARLY_STOP_CASES:
            continue
        total += 1
        ends = _judge(n, candidates=k, looks=1, max_drop=drop)(*_counts(cells)) != "too_close"
        clear += ends
        for o in range(orders):
            row = cells if o == 0 else "".join(rng.sample(cells, n))   # the real order first
            open_ = set(LEVELS)
            for at in range(cases_mod.MIN_EARLY_STOP_CASES, n, max(20, n // 6)):
                p = during(at, *_counts(row[:at]), n, candidates=k, max_drop=drop, draws=200, seed=o)
                for lv in [x for x in open_ if p["holds"] + p["worse"] < x]:
                    open_.discard(lv)
                    cut[lv] += ends
                    saved[lv] += (n - at) / n
    fine = [lv for lv in LEVELS if clear and cut[lv] / (clear * orders) <= MAY_CUT]
    learned = clear >= ENOUGH
    level = (max(fine, key=lambda x: (saved[x], -x)) if fine else 0.0) if learned else DEFAULT
    return {"stop_below": level, "learned": learned, "runs": total, "clear": clear,
            "cut_short": round(cut[level] / (clear * orders), 3) if clear and level else 0.0,
            "saved": round(saved[level] / (total * orders), 3) if total and level else 0.0}


def of_suite(runs: list[dict], suite) -> Optional[dict]:
    """The pass rate and churn of past runs on mostly these cases, or None with fewer than three."""
    suite = set(suite)
    mine = [r["cells"] for r in runs if r.get("finished", True) and len(suite & set(r["suite"])) * 2 >= max(len(suite), len(r["suite"])) > 0]
    mine = [c for c in mine if len(c) >= 20][-20:]
    if len(mine) < 3:
        return None
    n = sum(map(len, mine))
    base, lost, won = (sum(x) for x in zip(*map(_counts, mine)))
    return {"base": round(base / n, 4), "changed": round((lost + won) / n, 4), "from_runs": len(mine)}


def level_now(path: pathlib.Path) -> tuple[float, str]:
    """(the level ``--stop-below auto`` uses for this run, one line saying why)."""
    runs = history(path)
    last = runs[-(TO_THE_END - 1):]   # none of the last nine was free to reach its end
    if len(last) == TO_THE_END - 1 and all(r.get("stop_below", 0) for r in last):
        return 0.0, f"forecast: this run goes to the end, as one in {TO_THE_END} does, to keep checking the forecast"
    got = learn(runs)
    if not got["learned"]:
        return got["stop_below"], (f"forecast: stopping under {got['stop_below']:.0%}, the default. {got['clear']} of "
                                   f"the {ENOUGH} finished runs with a clear answer needed to learn your own")
    return got["stop_below"], (f"forecast: stopping under {got['stop_below']:.0%}, learned from {got['runs']} finished runs. "
                               f"On them it saves {got['saved']:.0%} of the cases and cuts short {got['cut_short']:.0%} "
                               "of the runs that had a clear answer")


def stop_level(text: str):
    """``--stop-below``: a share from 0 to 1, or ``auto``."""
    if text == "auto":
        return text
    if not 0 <= (x := float(text)) < 1:
        raise ValueError
    return x


def look(n: int, *, base: float, changed: float, candidates: int = 1, max_drop: Optional[float] = None) -> dict:
    bar = round(1 - stats.bar_threshold(max_drop), 4)
    out = []
    for name, drop in (("exactly as good", 0.0), ("worse by what the bar allows", bar * base),
                       ("clearly worse", 3 * bar * base)):
        out.append({"if_the_change_is": name, "points_worse": round(100 * drop, 1),
                    **before(n, base=base, changed=changed, drop=drop, candidates=candidates, max_drop=max_drop)})
    return {"forecast": True, "cases": n, "base": base, "changed": changed, "scenarios": out,
            "clear_if_as_good": round(1 - out[0]["too_close"], 3),
            "cases_for_80_percent": cases_for(0.8, base=base, changed=changed, candidates=candidates,
                                              max_drop=max_drop),
            "note": "a forecast, never a verdict: it can save a run, it cannot stand in for one"}


def add_command(sub) -> None:
    p = sub.add_parser("forecast", help="is this run worth paying for? the chance of a clear answer on this "
                       "many cases, before anything runs (free, no key)",
                       epilog="exit codes: 0 a clear answer is likely enough (--at-least), 1 it is not, so add "
                              "cases or skip the run, 2 it could not be worked out. Never a verdict")
    p.add_argument("cases", help="your case file, or just how many cases you have")
    p.add_argument("--from", nargs=2, dest="past", metavar=("BEFORE", "AFTER"),
                   help="two scored runs on cases like these, best of all two runs of the version you have now: measures the pass rate and how many results "
                        "change, instead of assuming them")
    p.add_argument("--test-cost", type=float, metavar="USD", help="what running the test would cost")
    p.add_argument("--saves-monthly", type=float, metavar="USD",
                   help="what the change would save a month if it holds up. With --test-cost: not worth it when the "
                        f"test takes more than {PAY_BACK_MONTHS} months to pay back")
    p.add_argument("--scorer", default="passed", help="the score to read in --from, and in the case file when its rows are scored "
                   "(default passed)")
    p.add_argument("--threshold", type=float, default=1.0)
    p.add_argument("--base", type=float, help="share of cases that pass today (assumed 0.9)")
    p.add_argument("--changed", type=float, help="share of cases whose result differs between the two "
                   "versions (assumed 0.05)")
    p.add_argument("--candidates", type=int, default=1, help="how many changes you will have tried")
    p.add_argument("--max-drop", type=float, metavar="POINTS", help="your own bar, as in check")
    p.add_argument("--at-least", type=float, default=0.5, metavar="CHANCE",
                   help="the chance of a clear answer that makes the run worth it (default 0.5)")
    p.add_argument("--json", action="store_true", help="print it all as JSON")


def pass_rate(text: str, cases: set, scorer: str, threshold: float) -> tuple[Optional[float], str]:
    """``(the share of these cases that pass, "")`` from a case file whose rows are scored, or ``(None,
    why not)``. Only when every case has a usable score: a rate from some of them would be read as the
    rate of all. With several models in the file, the first is the one in use, as ``fit`` reads it; a
    case with several runs passes only when every run did."""
    from margin_referee import checkup
    rows = checkup.read_results(text, scorer=scorer, threshold=threshold)
    seen: dict = {}
    for r in rows:
        if r.model == rows[0].model:
            seen[r.case] = None if r.passed is None or seen.get(r.case, True) is None else \
                seen.get(r.case, True) and r.passed
    got = {c: v for c, v in seen.items() if v is not None and c in cases}
    if len(got) < len(cases):
        return None, (f"{len(got)} of {len(cases)} cases have a usable score, so the pass rate is still "
                      "assumed" if got else "")
    return sum(got.values()) / len(got), ""


#: A test must earn back its price within this many months of what the change could save.
PAY_BACK_MONTHS = 3


def main(a) -> int:
    from margin_referee import checkup
    try:
        if a.cases.isdigit():
            n = int(a.cases)
        else:
            with open(a.cases, encoding="utf-8") as f:
                text = f.read()
            graded = cases_mod.parse(text).cases
            # the reader names a repeated id "c1#2": here that is a second run of c1, not another case
            named = {r.case for r in checkup.read_results(text, scorer=a.scorer, threshold=a.threshold)}
            ids = {c.id for c in graded}
            asks = {c.id: (c.messages, c.check, c.value) for c in graded}   # one id on two questions is two cases
            ids = {i for i in ids if i in named or (first := i.rpartition("#")[0]) not in ids
                   or not named and asks[i] != asks[first]}
            n = len(ids)
        if not 1 <= n <= 100_000:
            raise ValueError("no case here can be graded" if not n else "that is more cases than this can forecast")
        got = measured(*a.past, a.scorer, a.threshold) if a.past else None
        if got is None and not a.cases.isdigit():
            from margin_referee import replay   # it imports this module
            got = of_suite(history(replay.forecast_file()), replay.case_fps(graded))
        scored, note = (None, "") if a.past or a.cases.isdigit() or not n else \
            pass_rate(text, ids, a.scorer, a.threshold)
        if scored == 0 and a.base is None:
            raise ValueError("no case in this file passes today, so a change has nothing to hold on to")
        if scored is not None:  # what the file says beats what is remembered, and the two do not mix
            got = None
        money = (a.test_cost, a.saves_monthly)
        if (money[0] is None) != (money[1] is None) or any(
                x is not None and not (math.isfinite(x) and x >= 0) for x in money):
            raise ValueError("--test-cost and --saves-monthly go together, in dollars, zero or more")
        known = got is not None
        got = got or {"base": 0.9, "changed": 0.05}
        if scored is not None:
            got["base"] = scored
        given = {k: v for k, v in (("base", a.base), ("changed", a.changed)) if v is not None}
        if any(not 0 <= v <= 1 for v in given.values()) or not {**got, **given}["base"] or not 0 < a.at_least <= 1:
            raise ValueError("--base, --changed and --at-least are shares from 0 to 1, and something has to pass today")
        got.update(given)
        r = look(n, base=got["base"], changed=got["changed"], candidates=max(1, a.candidates),
                 max_drop=None if a.max_drop is None else a.max_drop / 100)
    except (OSError, ValueError) as e:
        print(f"forecast: {e}", file=sys.stderr)
        return 2
    r["measured_from_cases"] = got.get("from_cases")
    r["measured_from_runs"] = got.get("from_runs")
    r["assumed"] = [] if known else [k for k in ("base", "changed") if k not in given
                                         and not (k == "base" and scored is not None)]
    r["base_read_from_file"] = scored is not None and "base" not in given
    r["note"] = note
    r["worth_running"] = r["clear_if_as_good"] >= a.at_least
    r["pays_back_months"] = r["test_cost_usd"] = r["saves_monthly_usd"] = None
    if a.test_cost is not None:
        saves = a.saves_monthly
        months = a.test_cost / saves if saves else None if a.test_cost else 0.0
        r.update(test_cost_usd=a.test_cost, saves_monthly_usd=saves, pays_back_months=None if months is None else round(months, 2))
        r["worth_running"] = r["worth_running"] and (months is not None and months <= PAY_BACK_MONTHS)
    if a.json:
        print(json.dumps(r, indent=1))
    else:
        print(f"On {n} cases, {r['base']:.0%} passing today and {r['changed']:.0%} of results changing"
              + (f" (assumed: {', '.join(r['assumed'])})" if r["assumed"] else "")
              + (f" (measured on your last {r['measured_from_runs']} runs)" if r["measured_from_runs"] else "")
              + (" (pass rate read from your file)" if r["base_read_from_file"] else "") + ":")
        if note:
            print(f"  {note}.")
        for s in r["scenarios"]:
            print(f"  if the change is {s['if_the_change_is']}: holds up {s['holds']:.0%}, got worse "
                  f"{s['worse']:.0%}, too close to call {s['too_close']:.0%}")
        need = r["cases_for_80_percent"]
        print("For an 80% chance that a change just as good is shown to hold up: "
              + (f"about {need} cases." if need else "more than 3,000 cases at these rates."))
        if a.test_cost is not None:
            m = r["pays_back_months"]
            print(f"The test costs ${a.test_cost:g} and the change would save ${a.saves_monthly:g} a month: "
                  + ("it never pays back." if m is None else f"it pays back in {m:,g} months")
                  + ("" if m is None else "." if m <= PAY_BACK_MONTHS else
                     f", past the {PAY_BACK_MONTHS} this allows.")
                  + " If the model is being shut down, test anyway: staying is not a choice.")
        print("Worth running." if r["worth_running"] else "Not worth paying for: it saves too little."
              if a.test_cost is not None and r["clear_if_as_good"] >= a.at_least else
              "Probably not worth paying for yet: add cases first, or run it only to look for a clear loss.")
        print("This is a forecast, never a verdict.")
    return 0 if r["worth_running"] else 1
