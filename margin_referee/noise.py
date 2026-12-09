"""The A/A noise report: how often a "the new one is X points better" rule fires between runs of
the SAME system, next to the referee's paired verdict on the same pairs.

Give it two or more runs of one system on one set of cases (repeat runs, Inspect epochs, a file
with a ``run`` field). Every pair of runs is one comparison of identical systems, so any
difference between them is noise. For each pair:

* the naive rule compares the two pass rates on the cases both runs scored and fires when they
  differ by ``points`` or more (either way: a team reading "3 points better" would also act on
  "3 points worse");
* the referee judges the same pair (the earlier run as baseline) with :func:`decide.decide`.
  Its ``ship`` means "not worse at the bar" and never claims better, so on identical systems
  ``ship`` and ``not_enough_evidence`` are both right. Its one false alarm is ``do_not_ship``:
  a claim that the second run is worse. A bound whose worst case clears zero is reported on the
  pair as it is, never counted as a claim the referee did not make.

The naive rule's firings that go negative are also counted apart: those are the times it would
have blocked a change that did nothing.

``bar`` adds the other common gate: a FIXED pass bar ("fail the pull request when the run falls
below 90%"). On identical systems the bar's verdict should never change between runs; each pair
where one run clears it and the other does not is a flip, and a flip where the later run falls
below is a pull request it would have failed for nothing.

Nothing is invented. One run with no repeats cannot be compared with itself: the report says a
second run is needed. ``split`` is the one exception, and it is labelled: it cuts one run's cases
into two random halves (seeded) and compares their pass rates. Halves share no case, so it
measures only the noise of which cases were drawn, and the referee has nothing to pair.
"""
from __future__ import annotations

import random
from collections import Counter
from itertools import combinations

from margin_referee import experiments, scoring


class NeedsSecondRun(ValueError):
    """Fewer than two runs: nothing to compare."""


_SAY = {"ship": "holds up", "do_not_ship": "got worse", "not_enough_evidence": "too close to call",
        "ship_if_worth_the_cost": "holds up, at a higher cost per case"}


def _rate(run: dict, keys) -> float:
    return sum(run[k] for k in keys) / len(keys)


def report(runs: dict, points: float = 3.0, scored_by: str = scoring.CODE_CHECK,
           bar: float | None = None) -> dict:
    """``runs`` is ``{label: {case: 1.0, 0.0, or why it is unanswered}}``, in run order.

    ``scored_by`` says what produced the scores: a replay's own code checks
    (``~/.margin-referee`` results files) or an eval export whose grader is not recorded. It
    only reaches each pair's ``scoring`` block, never a decision."""
    labels = list(runs)
    if len(labels) < 2:
        raise NeedsSecondRun("a second run is needed: one run cannot be compared with itself. "
                             "Run the same system on the same cases again (or pass "
                             "--split-seed for a labelled split of this run)")
    pairs, fired, blocked, above, loss, decisions, skipped = [], 0, 0, 0, 0, Counter(), 0
    flips = failed = 0
    for a, b in combinations(labels, 2):
        ra, rb = runs[a], runs[b]
        both = sorted(k for k in ra.keys() & rb.keys()
                      if not isinstance(ra[k], str) and not isinstance(rb[k], str))
        if not both:
            skipped += 1
            continue
        diff = round(100 * (_rate(rb, both) - _rate(ra, both)), 6)  # 84%-80% is 4, not 3.99
        fires, blocks = abs(diff) >= points, diff <= -points
        reasons = {s: {k: r[k] for k in r if isinstance(r[k], str)}
                   for s, r in (("baseline", ra), ("candidate", rb))}
        v = experiments.judge(
            {k: (ra[k], None) for k in ra if not isinstance(ra[k], str)},
            {k: (rb[k], None) for k in rb if not isinstance(rb[k], str)}, reasons=reasons,
            cost_missing="not_recorded", cost_missing_why="an A/A comparison has no cost",
            scored_by=scored_by)
        worst = (v.get("quality_gap") or {}).get("worst_case_points")
        g, lo = worst is not None and worst > 0, v["decision"] == "do_not_ship"
        fired, blocked, above, loss = fired + fires, blocked + blocks, above + g, loss + lo
        if bar is not None:
            clear_a, clear_b = _rate(ra, both) >= bar, _rate(rb, both) >= bar
            flips, failed = flips + (clear_a != clear_b), failed + (clear_a and not clear_b)
        decisions[v["decision"]] += 1
        pairs.append({"baseline": a, "candidate": b, "cases": len(both),
                      "difference_points": round(diff, 2), "naive_fires": fires,
                      "naive_blocks": blocks,
                      "decision": v["decision"], "quality": v["quality"],
                      "worst_case_points": worst, "won": v["won"], "lost": v["lost"],
                      "bound_above_zero": g, "referee_false_alarm": lo})
    n = len(pairs)
    out = {"mode": "repeat runs", "points": points,
           "runs": [{"label": k, "scored": sum(not isinstance(x, str) for x in r.values()),
                     "unanswered": sum(isinstance(x, str) for x in r.values()),
                     "pass_rate": round(_rate(r, [k for k in r if not isinstance(r[k], str)]), 4)
                     if any(not isinstance(x, str) for x in r.values()) else None}
                    for k, r in runs.items()],
           "comparisons": n, "skipped_no_shared_case": skipped,
           "naive": {"fired": fired, "rate": round(fired / n, 4) if n else None,
                     "blocked": blocked, "blocked_rate": round(blocked / n, 4) if n else None},
           "referee": {"false_alarms": loss, "rate": round(loss / n, 4) if n else None,
                       "bound_above_zero": above,
                       "decisions": dict(decisions)},
           "pairs": pairs}
    if bar is not None:
        out["bar"] = {"bar": bar, "flipped": flips, "failed_for_nothing": failed,
                      "rate": round(flips / n, 4) if n else None}
    out["summary"] = summary(out)
    return out


def split(run: dict, seed: int, splits: int = 20, points: float = 3.0) -> dict:
    """``splits`` seeded random halvings of ONE run's scored cases, each half's pass rate against
    the other's. Labelled as a split, never as repeat runs."""
    keys = sorted(k for k, v in run.items() if not isinstance(v, str))
    if len(keys) < 2:
        raise NeedsSecondRun("a split needs at least two scored cases")
    diffs = []
    for i in range(splits):
        ks = keys[:]
        random.Random(f"{seed}:{i}").shuffle(ks)
        h = len(ks) // 2
        diffs.append(round(100 * (_rate(run, ks[h:]) - _rate(run, ks[:h])), 6))
    fired = sum(abs(d) >= points for d in diffs)
    out = {"mode": "split", "label": f"SPLIT, NOT REPEAT RUNS: {splits} random halvings of one "
                                     f"run's {len(keys)} scored cases (seed {seed})",
           "points": points, "comparisons": splits,
           "naive": {"fired": fired, "rate": round(fired / splits, 4)},
           "referee": {"applies": False,
                       "why": "the halves share no case, so there is nothing to pair; the "
                              "referee judges the same cases run twice"},
           "difference_points": diffs}
    out["summary"] = (f"{out['label']}. A {points:g}-point rule fired on {fired} of {splits} "
                      "halvings. This is the noise of which cases were drawn only; run the "
                      "system again on the same cases to measure run-to-run noise.")
    return out


def summary(r: dict) -> str:
    n, ref = r["comparisons"], r["referee"]
    if not n:
        return "no two runs share a scored case: nothing was compared"
    return (f"{len(r['runs'])} runs of the same system, {n} comparisons. A {r['points']:g}-point "
            f"rule fired on {r['naive']['fired']} of {n} ({r['naive']['rate']:.0%}); "
            f"{r['naive']['blocked']} of those would have blocked the change. The referee said "
            f"got worse (do_not_ship), the only false alarm it can raise here, on "
            f"{ref['false_alarms']} of {n} ({ref['rate']:.0%}). Its answers: "
            + ", ".join(f"{_SAY.get(k, k)} {v}" for k, v in sorted(ref["decisions"].items()))
            + " (holds up means not worse at the bar; it never claims better)."
            + (f" A fixed {r['bar']['bar']:.0%} pass bar changed its answer on "
               f"{r['bar']['flipped']} of {n} pairs of the same system; pull requests it "
               f"would have failed though nothing changed: {r['bar']['failed_for_nothing']}."
               if r.get("bar") else ""))


def from_results(results: list, label: str) -> dict:
    """``{label or label#run: {case: outcome}}`` from :class:`checkup.Result` rows. A case seen
    twice in one run keeps a fail over a pass and an unanswered over a pass."""
    out: dict = {}
    for r in results:
        name = f"{label}#{r.run}" if r.run else label
        o = 1.0 if r.passed else 0.0 if r.passed is False else (r.error or "no usable score")
        out.setdefault(name, {}).setdefault(r.case, []).append((o, None))
    return {k: _strict(v) for k, v in out.items()}


def _strict(per: dict) -> dict:
    ok, why = experiments.combine(per)
    return {**{k: p for k, (p, _) in ok.items()}, **why}
