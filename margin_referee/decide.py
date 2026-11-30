"""The decision rule: one pure function from :class:`Evidence` to the verdict.

Every source of a verdict (a replay, two scored experiments, a Hurdle store, an NVIDIA gym run, the
hosted product) gathers the same facts into an :class:`Evidence` and calls :func:`decide`. Nothing
edits the verdict afterwards: a fact that can change the answer (cost not known, a read cut
short, an added layer that must show a gain) is a field here, so the rule sees it.

The answer is one of four words. ``quality`` is ``holds`` (the paired bound clears the 0.97 bar on
enough cases, or groups, with every case answered), ``worse`` (even the reading most favourable to
the candidate misses it), else ``unclear``; ``cost`` is ``cheaper``, ``same``, ``dearer`` or
unknown. ``ship`` is quality holding at a cost not higher, ``ship_if_worth_the_cost`` quality
holding at a higher cost, ``do_not_ship`` worse, ``not_enough_evidence`` the rest. A segment
proven worse, a release-critical segment not proven, and an early stop can only move the answer
down. ``promoted`` (the switch the router may make on its own) is a ``ship`` that is also cheaper.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple, Optional

from margin_referee import rules as rules_mod
from margin_referee import stats
from margin_referee.cases import (apply_extras, apply_preflight, reliability_terms,
                                  weighted_terms)


class Veto(NamedTuple):
    """A reason a promotion does not stand. ``source`` is the code a ledger or console reads
    (a face-off's ``policy_bar_source``); ``applies`` whether its condition holds; ``names_a_hold``
    when it is worth naming even with nothing promoted (a policy hold, a proven regression)."""
    source: str
    applies: bool
    names_a_hold: bool = False


def vetoed(promoted: bool, source: Optional[str], vetoes) -> tuple:
    """``(promoted, source)`` after ``vetoes`` in order. A veto only ever takes a promotion away,
    never grants one: the first that applies to a promotion withdraws it and is named; one that
    ``names_a_hold`` is also named when nothing is promoted and nothing is named yet."""
    for v in vetoes:
        if v.applies and (promoted or (v.names_a_hold and source is None)):
            promoted, source = False, v.source
    return promoted, source


class Unanswered(NamedTuple):
    """A case with no gradable answer: never a pass, never a fail."""
    case_id: str
    side: str
    reason: str


@dataclass
class Evidence:
    """Everything the decision depends on. ``pairs`` are ``(case id, baseline, candidate)`` with
    each score already the strict result (1.0 only if every repeat passed). ``cost`` is the mean
    cost per paired case per side, or None when it is not known for every paired case."""
    pairs: list
    unanswered: list = field(default_factory=list)
    cost: Optional[dict] = None
    #: The cost word when ``cost`` is None (``unknown``, or ``not_recorded`` when the source
    #: carries no price at all), and the clause that says why in ``why``.
    cost_missing: str = "unknown"
    cost_missing_why: str = "the cost per case is not known"
    candidates_tried: int = 1
    #: Why the evidence is incomplete beyond unanswered cases (a spend cap, a time limit, a read
    #: cut short); empty when every case was run.
    stopped: str = ""
    stopped_early: Optional[dict] = None
    seg_of: Optional[dict] = None
    critical: tuple = ()
    weight_of: Optional[dict] = None
    group_of: Optional[dict] = None
    runs: dict = field(default_factory=dict)
    spend_usd: float = 0.0
    preflight: Optional[dict] = None
    refused: str = ""
    #: An added layer (an ontology, a retrieval step) that is not shown cheaper must show a
    #: proven gain to ship. The text says what it spends, after "the candidate": "arm costs more
    #: per question", "arm uses 3.6x the tokens per question". None: no such rule.
    added_layer: Optional[str] = None
    #: Release rules declared before the comparison (:mod:`margin_referee.rules`), and what the
    #: source found on each paired case: ``{case id: {side: [names of rules broken]}}``. None
    #: when the source checked no output. No rules: the verdict is exactly as without them.
    rules: Optional[rules_mod.Rules] = None
    rule_fails: Optional[dict] = None
    #: The share of truly failing outputs the grader passes, measured against human labels
    #: (``fit``'s judge agreement line). The bar is then held on true pass rates, not on the
    #: grader's (:func:`margin_referee.stats.bound_from_counts`). 0: a check that cannot pass a
    #: wrong answer, or a judge nobody measured (the verdict says which).
    judge_false_pass_rate: float = 0.0
    #: The model being used today is being retired or removed, so staying on it is not an option.
    #: It only changes the advice in ``next``, never the verdict.
    forced: bool = False
    #: The team's own bar: the largest pass-rate drop it accepts, in pass-rate units (0.05 is 5
    #: points). None is the default bar, 97% of the baseline's pass rate
    #: (:func:`margin_referee.stats.bound_from_counts`).
    max_drop: Optional[float] = None

    def floor(self, k: int) -> int:
        """The gate's case floor for ``k`` candidates at this evidence's bar."""
        return stats.gate_floor(k, stats.bar_threshold(self.max_drop))


def bar_words(max_drop: Optional[float]) -> str:
    """The bar in words, as the plan's assumptions and the CLI print it."""
    if max_drop is None:
        return (f"the candidate keeps at least {stats.PARITY_THRESHOLD:.0%} of the baseline's "
                "pass rate")
    pts = 100 * max_drop
    return (f"the candidate's pass rate falls at most {pts:g} point{'' if pts == 1 else 's'} "
            "below the baseline's (a bar the team set)")


#: A segment is judged on its own only with at least this many paired cases.
MIN_SEGMENT_CASES = 10


def segment_terms(pairs, seg_of: dict, bound, k: int, complete: bool, critical=(),
                  floor=None, unanswered=None) -> list:
    """Each labelled segment's own reading: cases, lost, won, and ``worse`` when even the
    favourable bound misses the bar there. The z is corrected for every segment looked at, so
    slicing finely cannot manufacture a loss. A ``critical`` segment (a release criterion the team
    names) also gets ``holds``: proven not worse on its own, on enough of its own cases
    (``floor(looks)``). Empty when fewer than two segments are labelled and none is critical.

    ``unanswered`` is the ids of the cases with no gradable answer, given only when they are the
    one thing missing (no stop: the rule :func:`filled_bound` uses). Then a segment is ``worse``
    when it misses the bar even with each of ITS OWN unanswered cases given to the candidate, so
    one unanswered case elsewhere cannot hide a segment that is plainly worse (customer zero,
    2026-11-27: 53 of 78 lost in one segment read ``worse: false`` behind 3 cut-off answers).
    ⛔ ``holds`` still needs every case answered: an unanswered case never helps a change ship."""
    groups: dict = {}
    for cid, b, c in pairs:
        groups.setdefault(seg_of.get(cid, ""), []).append((cid, b, c))
    crit = {str(c) for c in critical if str(c)}
    named = sorted({g for g in groups if g} | crit)
    if len(named) < 2 and not crit:
        return []
    looks = max(1, k) * len(named)
    out = []
    for g in named:
        ps = groups.get(g, [])
        pb = bound(ps, looks) if len(ps) >= MIN_SEGMENT_CASES else None
        worse = bool(pb is not None and complete and pb.worse)
        if pb is not None and not complete and unanswered is not None:
            mine = [u for u in unanswered if seg_of.get(u, "") == g]
            fb = bound(ps + [(f"(unanswered {u})", 0.0, 1.0) for u in mine], looks)
            worse = bool(fb is not None and fb.worse)
        row = {"segment": g, "cases": len(ps), "lost": sum(1 for _, b, c in ps if b > c),
               "won": sum(1 for _, b, c in ps if c > b), "worse": worse}
        if g in crit:
            need = floor(looks) if floor else None
            row.update(critical=True, cases_needed=need,
                       holds=bool(pb is not None and complete and pb.upper <= pb.margin
                                  and need is not None and len(ps) >= need))
        out.append(row)
    return out


def apply_segments(v: dict, segs: list) -> dict:
    """A change proven worse in a segment does not ship, whatever the overall reading; a change
    not proven to hold in a release-critical segment is not enough evidence."""
    v["segments"] = segs
    shippable = v["decision"] in ("ship", "ship_if_worth_the_cost")
    worse = [s["segment"] for s in segs if s["worse"]]
    unproven = [s for s in segs if s.get("critical") and not s.get("holds") and not s["worse"]]
    if worse and v["decision"] != "do_not_ship":
        v["decision"], v["quality"], v["promoted"] = "do_not_ship", "worse_in_segment", False
        v["why"] = ((f"it holds overall but is worse than the bar allows in {', '.join(worse)}; "
                     if shippable else
                     f"it is proven worse than the bar allows in {', '.join(worse)}; ")
                    + "ship it only where it holds, or not at all")
    elif unproven and shippable:
        s = unproven[0]
        v["decision"], v["quality"] = "not_enough_evidence", "unproven_in_critical_segment"
        v["promoted"] = False
        v["why"] = (f"it holds overall, but the release-critical segment {s['segment']} has "
                    f"{s['cases']} case(s) and is not proven to hold on its own; it needs about "
                    f"{s['cases_needed']}")
    return v


def decision_terms(pb, complete: bool, cost: dict, n: int, floor: int, pairs: list,
                   filled=None) -> dict:
    """The verdict in the words a person merging the change needs (MAR-2313, 2026-11-26):

    * ``quality``: ``holds`` (the bound clears the bar on enough cases, every case answered),
      ``worse`` (even the most favourable reading misses the bar), else ``unclear``.
    * ``cost``: ``cheaper`` / ``same`` / ``dearer`` per case, or ``unknown`` with no prices.
    * ``decision``: ``ship`` (quality holds, cost not higher), ``ship_if_worth_the_cost``
      (quality holds, costs more), ``do_not_ship`` (worse), else ``not_enough_evidence``.
    * ``quality_gap``: the candidate's pass rate minus the baseline's on the paired cases, in
      points, and its worst case at the gate's confidence. None with no pairs.
    * ``worse_cases``: up to 10 cases the baseline passed and the candidate failed.

    ⛔ ``not_enough_evidence`` is an answer, not an error: it is what the cases say when they
    cannot tell the two apart at the bar. It never reads as ``ship``.

    ``filled`` is the bound recomputed as if every unanswered case had gone the candidate's way
    (:func:`filled_bound`). It can only turn ``unclear`` into ``worse``: a regression that
    survives the most favourable fill is proven whatever the missing answers were (BFCL,
    2026-11-27: 12 lost and 0 won on 199 pairs was hidden behind one HTTP 402). ⛔ It never
    reaches ``holds``: an unanswered case never helps a change ship.
    """
    if pb is not None and complete and pb.supported and n >= floor:
        quality = "holds"
    elif pb is not None and complete and pb.worse:
        quality = "worse"  # the lower bound on the shortfall is already past what the bar allows
    elif filled is not None and filled.worse:
        quality = "worse"  # ... and still is with every unanswered case given to the candidate
    else:
        quality = "unclear"
    b, c = cost.get("baseline"), cost.get("candidate")
    if b is None or c is None or (b == 0 and c == 0):
        cost_word = "unknown"
    else:
        cost_word = "cheaper" if c < b else "dearer" if c > b else "same"
    decision = ("do_not_ship" if quality == "worse" else "not_enough_evidence"
                if quality == "unclear" else "ship_if_worth_the_cost" if cost_word == "dearer"
                else "ship")
    worse = [k for k, bs, cs in pairs if bs > cs][:10]
    gap = None if pb is None else {"estimate_points": round(-100 * pb.shortfall, 2) + 0.0,
                                   "worst_case_points": round(-100 * pb.upper, 2) + 0.0,
                                   "bar_allows_points": round(-100 * pb.margin, 2) + 0.0}
    return {"decision": decision, "quality": quality, "cost": cost_word,
            "quality_gap": gap, "worse_cases": worse}


def filled_bound(pairs: list, unanswered: int, stopped: str, bound):
    """The paired bound as if each unanswered case were one the baseline failed and the candidate
    passed: the reading most favourable to the candidate. None unless unanswered cases are the
    only thing missing: a replay stopped by its cap or time limit never ran the rest of the set,
    and nobody knows how many of those would have gone unanswered."""
    if not unanswered or stopped or not pairs:
        return None
    return bound(list(pairs) + [(f"(unanswered {i})", 0.0, 1.0) for i in range(unanswered)])


def worse_despite_missing(unanswered: list) -> str:
    return ("worse than the bar allows even if every one of the "
            f"{len(unanswered)} unanswered case(s) had gone the candidate's way"
            f"{_top_reason(unanswered)}")


def unanswered_reasons(unanswered: list, top: int = 5) -> list:
    """Why cases got no gradable answer, most common first: ``[{reason, cases}]``. A reader seeing
    "79 cases got no answer" needs to know whether that is a cap, a timeout or a broken check
    (R11, 2026-11-27: 79 IFEval answers were cut off at a 2,048-token cap and the verdict did not
    say so)."""
    from collections import Counter
    c = Counter(str(u[-1])[:120] for u in unanswered)
    return [{"reason": r, "cases": n} for r, n in c.most_common(top)]


def _top_reason(unanswered: list) -> str:
    r = unanswered_reasons(unanswered, 1)
    return f" (most: {r[0]['reason']}, {r[0]['cases']} case(s))" if r else ""


def _why(ev: Evidence, pb, quality: str, cost_word: str, units: int, k: int,
         complete: bool) -> str:
    n = len(ev.pairs)
    if pb is None:
        return "no case ran on both models"
    if quality == "worse":
        return (worse_despite_missing(ev.unanswered) if not complete else
                f"the quality bound is {pb.upper:.1%} behind, the bar allows {pb.margin:.1%}")
    if not complete:
        return (f"{len(ev.unanswered)} case(s) got no gradable answer{_top_reason(ev.unanswered)}"
                if ev.unanswered else ev.stopped) + ", so the comparison is incomplete"
    if quality != "holds":
        need = ev.floor(k)
        noun = "cases" if units == n else "groups of cases"
        if units < need and k == 1:
            return f"{units} {noun} are too few to prove a switch: it needs about {need}"
        if units < need:
            return (f"with {k} models tried on these cases, the best needs about {need} (a "
                    "best-of-N winner looks better than it is); confirm it alone on fresh cases "
                    "none of the candidates ran on, where it is judged as one candidate")
        return f"the quality bound is {pb.upper:.1%} behind, the bar allows {pb.margin:.1%}"
    if cost_word == "cheaper":
        return "the candidate held the pass rate at the bar and costs less per case"
    if cost_word == "dearer":
        return "the candidate costs more per case: an upgrade, not a saving"
    if cost_word == "same":
        return "the candidate held the pass rate at the bar at the same cost per case"
    return f"the candidate held the pass rate at the bar, but {ev.cost_missing_why}, so no " \
           "saving is claimed"


#: The largest suite the evidence planner considers.
PLAN_LIMIT = 2000


def plan_terms(ev: Evidence, v: dict, k: int, units: int) -> dict:
    """How many cases (and, with repeats, runs per case) would settle the observed gap at the
    bar: :func:`margin_referee.stats.reach` on the verdict's own counts, with every assumption
    it rests on written out. ⛔ An estimate, never a promise: it assumes the observed rates hold
    as the suite grows, and a suite of new cases may not behave like these."""
    n, bp, cp = len(ev.pairs), v["baseline_passed"], v["candidate_passed"]
    lost, won = v["lost"], v["won"]
    z, floor = stats.family_z(k), ev.floor(k)
    assume = {
        "bar": bar_words(ev.max_drop),
        "confidence": "95%, one-sided",
        "candidates_tried": k, "z": round(z, 3),
        "family_correction": ("none: one candidate tried" if k == 1 else
                              f"Bonferroni over {k} candidates: z {stats.EVIDENCE_Z} becomes "
                              f"{z:.3f}, and the floor {ev.floor(1)} becomes {floor}"),
        "cases_needed_at_least": floor,
        "rates": "the observed pass and disagreement rates stay the same as the suite grows",
        "independence": ("cases are treated as independent" if units == n else
                         f"cases are treated as independent, but this set declares {units} "
                         "groups and the gate counts groups, so more cases may be needed"),
        "fresh_run": "a new run of the whole suite, every case answered, no early stop",
        "searched_up_to": PLAN_LIMIT,
        "grader": ("the bar is held on true pass rates, for a grader that passes "
                   f"{ev.judge_false_pass_rate:.1%} of failing outputs" if ev.judge_false_pass_rate
                   else "the grader is taken to pass no failing output; a model judge that does "
                        "shrinks the gap, so give its measured false-pass rate"),
    }
    out = {"estimate": True, "cases_now": n, "cases_to_hold": None, "cases_to_show_worse": None,
           "repeats": None, "assumptions": assume}
    if n == 0:
        out["summary"] = (f"estimated under stated assumptions: no case ran on both sides, so "
                          f"there are no observed rates to plan from; the gate needs at least "
                          f"{floor} cases, every one answered, before it can show a change holds")
        return out
    assume.update(cases=n, baseline_pass_rate=round(bp / n, 4),
                  candidate_pass_rate=round(cp / n, 4),
                  discordant_rate=round((lost + won) / n, 4), lost=lost, won=won)
    r = stats.reach(n, bp, lost, won, candidates=k, limit=PLAN_LIMIT, max_drop=ev.max_drop)
    out["cases_to_hold"], out["cases_to_show_worse"] = r.settles_at, r.worse_at
    if r.holds:
        said = (f"at the observed rates the {n} cases are enough to show it holds at the bar"
                + ("" if v["decision"] in ("ship", "ship_if_worth_the_cost") else
                   "; the size is not what is missing (see why)"))
    elif r.worse:
        said = (f"at the observed rates the {n} cases already show it is worse than the bar "
                "allows; more cases like these will not change that")
    elif r.settles_at is not None:
        said = (f"about {r.settles_at} cases at the observed rates would show it holds at the "
                f"bar ({r.settles_at - n} more than the {n} run)")
    elif r.worse_at is not None:
        said = (f"about {r.worse_at} cases at the observed rates would show it is worse than "
                f"the bar allows ({r.worse_at - n} more than the {n} run)")
    else:
        gap = v.get("quality_gap") or {}
        said = (f"no suite up to {PLAN_LIMIT} cases settles it at the observed rates: the "
                f"observed gap ({gap.get('estimate_points')} points) is too close to what the "
                f"bar allows ({gap.get('bar_allows_points')} points) for more cases like "
                "these to resolve it")
    rel = v.get("reliability")
    if rel:
        rn = rel["runs_needed"]
        out["repeats"] = {"needed": rn["repeats"], "for_gap_points": rn["for_gap_points"],
                          "flip_rates": {s: rel[s]["flip_rate"]
                                         for s in ("baseline", "candidate")},
                          "assumption": rn["note"]}
        said += (f"; about {rn['repeats']} run(s) per case would keep run-to-run noise under "
                 f"a {rn['for_gap_points']}-point gap at the measured flip rates")
    else:
        out["repeats_note"] = ("one run per case: run-to-run noise was not measured, so no "
                               "repeat count is estimated")
    out["summary"] = "estimated under stated assumptions: " + said
    return out


#: The unanswered reason ``replay`` writes when a call ended on the output limit.
CAPPED = "cut off by the output limit"


def explain_terms(ev: Evidence, v: dict) -> dict:
    """Fields that explain a verdict and never move it: ``capped_failures`` (the candidate's
    answers cut off by the output limit; the replay leaves them unanswered, never graded as
    fails) and, when the decision is ``not_enough_evidence``, ``settle`` (the plan's case counts
    plus whether the gap is smaller than the measured run-to-run flip rate)."""
    out = {"capped_failures": sorted(str(u[0]) for u in ev.unanswered
                                     if u[1] == "candidate" and CAPPED in str(u[-1]))}
    capped = out["capped_failures"]
    if capped and not ev.refused:
        which = "all" if len(capped) == len(ev.unanswered) else f"{len(capped)} of"
        total = len(capped) if which == "all" else len(ev.unanswered)
        out["why"] = (f"{v['why']}; {which} {total} unanswered case(s) hit the output limit: "
                      "re-run with a higher --max-tokens")
    if v["decision"] == "not_enough_evidence":
        plan = v["plan"]
        settle = {k: plan[k] for k in ("cases_now", "cases_to_hold", "cases_to_show_worse")}
        if plan["cases_to_hold"] is None and plan["cases_to_show_worse"] is None:
            settle["note"] = "no suite size settles it at the observed rates"
        rel, n = v.get("reliability"), len(ev.pairs)
        if rel and n:
            gap = abs(v["candidate_passed"] - v["baseline_passed"]) / n
            flips = {s: rel[s]["flip_rate"] for s in ("baseline", "candidate")}
            settle["gap_vs_noise"] = {
                "gap_points": round(gap * 100, 2), "flip_rates": flips,
                "gap_smaller_than_noise": gap < max(flips.values()),
                "note": "noise here is the share of cases whose result flipped between repeats"}
        out["settle"] = settle
        out["changed_cases"] = {
            "old_pass_new_fail": [str(c) for c, b, k in ev.pairs if b >= 1 > k],
            "old_fail_new_pass": [str(c) for c, b, k in ev.pairs if k >= 1 > b]}
        out["next"] = next_step(ev, {**v, **out})
    return out


FORCED_NEXT = ("You have to move anyway. This result does not show the candidate is worse. "
               "Before the deadline: (1) review the cases that changed, listed in "
               "changed_cases; (2) if you have other replacements, run them too and prefer the "
               "one with the smallest worst-case drop; (3) ship with a way to roll back, and "
               "re-check on live traffic after the switch.")
OPTIONAL_NEXT = (" Nothing here shows the change is better or worse. If the switch is optional, "
                 "keeping what you use today is the safe default.")


def next_step(ev: Evidence, v: dict) -> str:
    """What to do about a too-close-to-call answer, in plain words. The reason is picked in this
    order: cases with no gradable answer, then run-to-run noise, then size."""
    if v["unanswered"]:
        fix = ("raise --max-tokens" if v.get("capped_failures")
               else "rerun the cases that errored or were skipped in your eval run")
        reason = (f"{v['unanswered']} cases got no gradable answer. Fix those ({fix}) and "
                  "re-run before reading the result.")
    elif (v["settle"].get("gap_vs_noise") or {}).get("gap_smaller_than_noise"):
        flaky = sorted({c for s in ("baseline", "candidate")
                        for c in v["reliability"][s]["flipped_cases"]})
        reason = ("Your grader or the model gives different answers on the same case between "
                  "runs. Fix the flaky cases first"
                  + (f" ({', '.join(flaky)})" if flaky else "")
                  + ", or run more repeats; adding cases will not settle it.")
    else:
        st = v["settle"]
        need = next((x for x in (st["cases_to_hold"], st["cases_to_show_worse"]) if x), None)
        reason = (f"Add about {max(need - st['cases_now'], 1)} more cases, then run it again. "
                  "Until then, there is no evidence either way." if need else
                  "More cases like these will not settle it: the gap is too close to what the "
                  "bar allows. Add cases that tell the two models apart, then run it again.")
    return FORCED_NEXT if ev.forced else reason + OPTIONAL_NEXT


def decide(ev: Evidence) -> dict:
    """The verdict on ``ev``. Pure: it reads nothing else and nothing edits its answer."""
    n = len(ev.pairs)
    k = max(1, int(ev.candidates_tried))
    early = ev.stopped_early
    # an early stop looked at the result ``looks`` times, so its bound is held to that family
    looks = max(1, int(early["looks"])) if early else 1

    def bound(ps, family):
        rr = stats.rerun_variance(ev.runs, (c for c, _, _ in ps)) if ev.runs else None
        return stats.bound_over(ps, z=stats.family_z(family), group_of=ev.group_of,
                                judge_false_pass=ev.judge_false_pass_rate,
                                rerun_var=rr["var"] if rr else 0.0, max_drop=ev.max_drop)
    pb = bound(ev.pairs, k * looks) if n else None
    units = pb.groups if pb else 0
    complete = not ev.unanswered and not ev.stopped
    cost = ev.cost if n else None
    filled = filled_bound(ev.pairs, len(ev.unanswered), ev.stopped, lambda ps: bound(ps, k * looks))
    terms = decision_terms(pb, complete, cost or {}, units, ev.floor(k), ev.pairs, filled)
    if cost is None and n:
        terms["cost"] = ev.cost_missing
    v = {**terms, "cases": n,
         "baseline_passed": int(sum(b for _, b, _ in ev.pairs)),
         "candidate_passed": int(sum(c for _, _, c in ev.pairs)),
         "baseline_cost_per_case": cost["baseline"] if cost else None,
         "candidate_cost_per_case": cost["candidate"] if cost else None,
         "candidates_tried": k, "cases_needed": ev.floor(k),
         "lost": pb.baseline_only if pb else 0, "won": pb.candidate_only if pb else 0,
         "why": _why(ev, pb, terms["quality"], terms["cost"], units, k, complete),
         "unanswered": len(ev.unanswered),
         "unanswered_reasons": unanswered_reasons(ev.unanswered),
         "stopped": ev.stopped, "spend_usd": round(ev.spend_usd, 6), "basis": stats.basis(pb),
         "judge_false_pass_rate": ev.judge_false_pass_rate}
    if ev.added_layer is not None and v["quality"] == "holds" \
            and v["cost"] not in ("cheaper", "same"):
        gap = v["quality_gap"] or {}
        low = gap.get("worst_case_points")
        line = (f"the candidate won {v['won']}, lost {v['lost']}; the 95% bound on the gain is "
                f"{low:+.2f} points")
        if low is not None and low > 0:  # complete, since quality holds
            v["decision"] = "ship_if_worth_the_cost"
            v["why"] = (f"a proven gain: {line}. The candidate {ev.added_layer}, so whether the "
                        "gain is worth it is yours to decide")
        else:
            v["decision"] = "not_enough_evidence"
            v["why"] = (f"the pass rate holds but no gain is proven ({line}), and the candidate "
                        f"{ev.added_layer}: an added layer that is not cheaper is worth shipping "
                        "only on a proven gain")
    repeats = max((len(x) for s in ev.runs.values() for x in s.values()), default=1)
    v["repeats"] = repeats
    rr = stats.rerun_variance(ev.runs, (c for c, _, _ in ev.pairs)) if ev.runs else None
    if rr:  # only with repeated runs: a single-run verdict carries no such field
        v["rerun_variance"] = {
            "included": True, "runs_per_side": rr["k"],
            "sd_points": round(100 * rr["var"] ** 0.5, 2),
            "note": "the bound adds the variance between re-runs of each side to the case-to-case "
                    "variance; the rerun part does not shrink as cases are added"}
    v = apply_segments(v, segment_terms(ev.pairs, ev.seg_of or {},
                                        lambda ps, kk: bound(ps, kk * looks), k, complete,
                                        ev.critical, ev.floor,
                                        [str(u[0]) for u in ev.unanswered]
                                        if ev.unanswered and not ev.stopped else None))
    v = apply_extras(v, early, k, reliability_terms(ev.runs, repeats),
                     weighted_terms(ev.pairs, ev.weight_of or {}))
    if ev.rules is not None:
        v = rules_mod.apply(v, rules_mod.terms(ev.rules, ev.pairs, ev.rule_fails,
                                               ev.group_of))
    v = apply_preflight(v, ev.preflight, ev.refused)
    v["promoted"] = v["decision"] == "ship" and v["cost"] == "cheaper"
    v["plan"] = plan_terms(ev, v, k, units)
    v.update(explain_terms(ev, v))
    return v
