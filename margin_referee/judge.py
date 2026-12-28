"""Does changing the grader, and nothing else, move the pass rate?

A team that swaps its judge (a new judge model, a reworded rubric, a new parser) and then compares
this week's pass rate with last week's is comparing two graders, not two setups. Give the same
outputs graded by the old grader and the new one, and this puts the two gradings through the
paired test a replay uses, in both directions, with the judge as the change. Nothing is called.

Three answers: the judge change alone moves scores (proven, stricter or more lenient); no proven
effect; not enough evidence (too few cases, or a case only one grader scored). Moved here from
Margin's product (src/margin/judge_audit.py imports it) so the free tool and the hosted check
give the same answer.
"""
from __future__ import annotations

MOVES = "the judge change alone moves scores"
NO_EFFECT = "no proven effect"
NOT_ENOUGH = "not enough evidence"
#: How many unanswered cases the audit lists by name; ``unanswered`` still counts them all.
UNANSWERED_LISTED = 10


def audit(grades: dict, *, old: str, new: str, kind: str, unanswered=(), stopped: str = "",
          spend_usd: float = 0.0) -> dict:
    """The verdict on ``{case id: (old grader passed, new grader passed)}``. Pure."""
    from margin_referee import scoring
    from margin_referee.decide import Evidence, decide

    def gate(first: int, second: int) -> dict:
        # two looks (stricter, more lenient), so each is judged as one of two candidates
        return decide(Evidence(
            pairs=[(cid, float(grades[cid][first]), float(grades[cid][second]))
                   for cid in sorted(grades)],
            unanswered=list(unanswered), stopped=stopped, candidates_tried=2,
            # the graders audited here are the old and new judge (a model, a rubric or a
            # parser); their own spend is not part of these grades and is not recorded here
            scored_by=scoring.UNKNOWN))

    down, up = gate(0, 1), gate(1, 0)  # is the new grader proven to pass fewer; to pass more
    stricter = sorted(c for c, (o, n) in grades.items() if o and not n)
    lenient = sorted(c for c, (o, n) in grades.items() if n and not o)
    n = len(grades)
    incomplete = bool(unanswered or stopped)
    # An audit with a case one grader never scored says not enough evidence, whatever the gap:
    # the replay's "worse even if every missing case went the candidate's way" rule (R11,
    # 2026-11-27) is for a model change, not for judging a grader (tests/test_judge_audit.py).
    direction = None if incomplete else (
        "stricter" if down["quality"] == "worse" else
        "more lenient" if up["quality"] == "worse" else None)
    same = down["quality"] == "holds" and up["quality"] == "holds"
    if direction:
        verdict = MOVES
        why = (f"with the same outputs, the new grader passes {sum(g[1] for g in grades.values())} "
               f"of {n} and the old one {sum(g[0] for g in grades.values())}; it is {direction} "
               f"on {len(stricter) if direction == 'stricter' else len(lenient)} case(s), past "
               "what the bar allows even on the most favourable reading")
    elif incomplete or n < down["cases_needed"]:
        verdict = NOT_ENOUGH
        why = (f"{len(list(unanswered))} case(s) have no clear grade from one of the graders"
               if unanswered else f"the audit {stopped}" if stopped else
               f"{n} cases are too few to tell: it needs about {down['cases_needed']}")
    else:
        verdict = NO_EFFECT
        why = ("the two gradings are proven within the bar of each other, both ways" if same else
               f"the graders disagree on {len(stricter) + len(lenient)} of {n} cases, which "
               "neither proves a shift past the bar nor proves there is none")
    return {
        "verdict": verdict, "moves": bool(direction), "direction": direction, "why": why,
        #: MAR-2288: runs graded by these two graders may be compared only when this is True.
        "comparable_across_graders": bool(same and not incomplete),
        "grader": {"kind": kind, "old": old, "new": new, "same": old == new},
        "cases": n, "old_passed": int(sum(g[0] for g in grades.values())),
        "new_passed": int(sum(g[1] for g in grades.values())),
        "disagreed": len(stricter) + len(lenient),
        "flip_rate": round((len(stricter) + len(lenient)) / n, 4) if n else None,
        "new_fails_old_passed": stricter[:10], "new_passes_old_failed": lenient[:10],
        "quality_gap": down.get("quality_gap"), "cases_needed": down["cases_needed"],
        "unanswered": len(list(unanswered)),
        "unanswered_examples": sorted({str(u[-1]) for u in unanswered})[:3],
        # Which case, which grader and why, so a team can fix its rubric or its judge
        # (MAR-2372: six "no clear PASS or FAIL" rows that named neither).
        "unanswered_cases": [
            {"case": str(u[0]), "grader": str(u[1]), "reason": str(u[-1])}
            for u in list(unanswered)[:UNANSWERED_LISTED] if len(u) >= 3],
        "stopped": stopped, "spend_usd": round(spend_usd, 6),
        # what grading cost, in the same shape every other verdict carries (build list item 7).
        # Here the graders ARE the change, and the audit does not know whether either is a
        # model, so it reports that rather than claiming a free code check.
        "scoring": down.get("scoring"),
    }


def changed(v: dict) -> str:
    """The cases the two graders disagree on, for a person: how many each way, and the first ones."""
    out = []
    # the report lists at most 10 cases each way, so the counts come from its totals, never the lists
    stricter = (v["disagreed"] + v["old_passed"] - v["new_passed"]) // 2
    for key, label, n in (("new_fails_old_passed", "the old one passes, the new one fails", stricter),
                          ("new_passes_old_failed", "the old one fails, the new one passes",
                           v["disagreed"] - stricter),
                          ("unanswered_cases", "no clear grade from one of them", v.get("unanswered"))):
        ids = [str(x["case"] if isinstance(x, dict) else x) for x in v.get(key) or []]
        n, shown = n or 0, [x if len(x) <= 80 else x[:77] + "..." for x in ids[:20]]
        out.append(f"  {label}: {n}" + (": " + ", ".join(shown) if shown else "")
                   + (f", and {n - len(shown)} more" if n > len(shown) else ""))
    return "\n".join(out)


def from_events(events: list, old_scorer: str, new_scorer: str, threshold: float = 1.0) -> dict:
    """Two scorers on the same events: free, nothing is called. A case only one scorer scored is
    unanswered, so the audit says not enough evidence instead of judging the rest."""
    from margin_referee import experiments
    a, _ = experiments.cases(events, old_scorer, threshold)
    b, _ = experiments.cases(events, new_scorer, threshold)
    grades = {k: (a[k][0], b[k][0]) for k in a.keys() & b.keys()}
    missing = [(k, old_scorer if k not in a else new_scorer, "no score from that scorer")
               for k in sorted(a.keys() ^ b.keys())]
    out = audit(grades, old=old_scorer, new=new_scorer, kind="scorer", unanswered=missing)
    out["threshold"] = threshold
    return out
