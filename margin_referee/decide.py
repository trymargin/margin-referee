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

from dataclasses import dataclass, field, replace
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
    #: Case ids the team marked critical (MAR-1778, a case row's ``"critical": true``): any one
    #: the candidate fails where the baseline passed is ``do_not_ship`` whatever the pass rate.
    #: Not ``critical`` above, which names release-critical segments. Empty: no such rule.
    critical_cases: tuple = ()
    #: Case ids the change was tuned on (a case row's ``"tuned": true``). See :func:`_fresh_decides`.
    tuned_on: tuple = ()
    #: Ids answered on both sides and left out of ``pairs`` on purpose, so a rule that names one
    #: does not read it as missing. Set only by :func:`_fresh_decides`.
    set_aside: tuple = ()
    weight_of: Optional[dict] = None
    #: What the weights cover, in words, when that is not all of the team's traffic.
    weight_covers: str = "your traffic"
    group_of: Optional[dict] = None
    runs: dict = field(default_factory=dict)
    #: ``{case id: {side: [1.0, 0.0 or why it has no answer, for each try]}}`` where a source ran a
    #: case more than once and ``runs`` does not carry it. See :func:`rates_of`.
    tries: dict = field(default_factory=dict)
    #: ``pairs`` hold each side's pass rate over its tries. Set only by :func:`decide`.
    by_rate: bool = False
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
    #: ``{case id: {side: {metric: number}}}``, what a ``max_increase`` rule reads.
    measures: Optional[dict] = None
    #: The share of truly failing outputs the grader passes, measured against human labels
    #: (``fit``'s judge agreement line). The bar is then held on true pass rates, not on the
    #: grader's (:func:`margin_referee.stats.bound_from_counts`). 0: a check that cannot pass a
    #: wrong answer, or a judge nobody measured (the verdict says which).
    judge_false_pass_rate: float = 0.0
    #: The model judge's measured agreement with human labels on a held-out half (MAR-2383):
    #: TPR, the share of human-failed outputs it fails, and TNR, the share of human-passed
    #: outputs it passes. None: not measured. See :func:`judge_terms`.
    judge_tpr: Optional[float] = None
    judge_tnr: Optional[float] = None
    #: The model ids of the judge and of each side, when known (MAR-2393): a judge from the
    #: candidate's own family cannot carry a ship. Empty: not known, no lean is assumed.
    judge_model: str = ""
    baseline_model: str = ""
    candidate_model: str = ""
    #: What produced each score: ``code_check`` (the case's own check, which is what a replay
    #: does), ``model_judge`` (an LLM scored them) or ``unknown`` (the source does not record
    #: which). Only affects ``scoring`` in the verdict, never the decision (build list item 7).
    scored_by: str = "code_check"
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
                  floor=None, unanswered=None, by_rate=False) -> list:
    """Each labelled segment's own reading: cases, lost, won, and ``worse`` when even the
    favourable bound misses the bar there. The z is corrected for every segment looked at, so
    slicing finely cannot manufacture a loss. A ``critical`` segment (a release criterion the team
    names) also gets ``cases_needed``. Every segment gets ``holds``: proven not worse on its own,
    on enough of its own cases (``floor(looks)``), the rule :func:`split_terms` routes by. Empty when fewer than two segments are labelled and none is critical.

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
        need = floor(looks) if floor else None
        row = {"segment": g, "cases": len(ps), "lost": sum(1 for _, b, c in ps if b > c),
               "won": sum(1 for _, b, c in ps if c > b), "worse": worse,
               "holds": bool(pb is not None and complete and pb.upper <= pb.margin
                             and need is not None and len(ps) >= need)}
        if by_rate:
            row["by_rate"] = True
        if g in crit:
            row.update(critical=True, cases_needed=need)
        if gone := sum(seg_of.get(u, "") == g for u in unanswered or ()):
            row["unanswered"] = gone
        out.append(row)
    return out


def moved(s: dict) -> str:
    """What went down and up, in the words of the reading: whole cases, or how often each passes."""
    return (f"{s['lost']} pass less often, {s['won']} more often" if s.get("by_rate") else
            f"{s['lost']} lost, {s['won']} fixed")


def apply_segments(v: dict, segs: list) -> dict:
    """A change proven worse in a segment does not ship, whatever the overall reading; a change
    not proven to hold in a release-critical segment is not enough evidence."""
    v["segments"] = segs
    shippable = v["decision"] in ("ship", "ship_if_worth_the_cost")
    # the counts, because the total next to this can have gone up
    worse = [f"{s['segment']} ({moved(s)} of {s['cases']})" for s in segs if s["worse"]]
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
                    f"{s['cases']} case(s) and is not proven to hold on its own"
                    + (f"; it needs about {s['cases_needed']}" if s["cases"] < s["cases_needed"]
                       else ": its pass rate may have fallen by more than the bar allows"))
    return v


def critical_terms(pairs: list, critical_cases, fell=frozenset()) -> Optional[dict]:
    """The team's critical cases on the paired results (MAR-1778): which ones the candidate
    failed where the baseline passed, or that are in ``fell`` (:func:`fallen`). None when no case is marked critical."""
    crit = {str(c) for c in critical_cases if str(c)}
    if not crit:
        return None
    paired = [(cid, b, c) for cid, b, c in pairs if cid in crit]
    newly = sorted(cid for cid, b, c in paired if (b >= 1 and c < 1) or cid in fell)
    n = len(newly)
    said = (f"{n} critical case{' newly fails' if n == 1 else 's newly fail'}: "
            + ", ".join(newly[:rules_mod.SHOWN]) + (", ..." if n > rules_mod.SHOWN else "")
            if n else f"no critical case newly fails ({len(paired)} of {len(crit)} paired)")
    return {"declared": len(crit), "paired": len(paired), "newly_failed": n,
            "newly_failed_cases": newly[:rules_mod.SHOWN], "summary": said}


def apply_critical(v: dict, block: Optional[dict]) -> dict:
    """A critical case the candidate newly fails makes the verdict ``do_not_ship`` whatever the
    score, and the reason names it. Nothing else moves; no block, no change."""
    if block is None:
        return v
    v["critical_cases"] = block
    if block["newly_failed"]:
        v["why"] = (f"{v['why']}; also, {block['summary']}" if v["decision"] == "do_not_ship"
                    else f"{block['summary']}: a critical case that newly fails blocks the ship "
                         "whatever the pass rate")
        v["decision"], v["promoted"] = "do_not_ship", False
    return v


def margin_terms(v: dict, price: Optional[float]) -> Optional[dict]:
    """Gross margin per resolved outcome on each side, for a team that charges ``price`` per
    outcome (a ticket, a task) and pays for every attempt (MAR-2394). Advice only: the decision
    does not move. None with no price; a side with no cost or no passes reads None."""
    if price is None:
        return None
    if price <= 0:
        raise ValueError(f"--price is what one outcome sells for, above 0; got {price}")
    n = v.get("cases") or 0
    sides = {}
    for side in ("baseline", "candidate"):
        cpc, passed = v.get(f"{side}_cost_per_case"), v.get(f"{side}_passed") or 0
        if cpc is None or not n or not passed:
            sides[side] = None
            continue
        per_outcome = cpc * n / passed  # attempts that fail are paid for too
        sides[side] = {"pass_rate": round(passed / n, 4),
                       "cost_per_outcome": round(per_outcome, 6),
                       "gross_margin": round((price - per_outcome) / price, 4),
                       "break_even_cost_per_case": round(price * passed / n, 6)}
    b, c = sides["baseline"], sides["candidate"]
    if b and c:
        why = (f"at ${price:g} an outcome: gross margin {b['gross_margin']:.0%} today, "
               f"{c['gross_margin']:.0%} with the change")
    elif b or c:
        why = f"at ${price:g} an outcome: only one side has a cost and a pass to compute it"
    else:
        why = "no cost per case or no passes, so no margin can be computed"
    note = "from your eval cases; a production mix of harder cases moves it"
    if (v.get("repeats") or 1) > 1:
        note += (f"; each case ran {v['repeats']} times and passes only if every run passed, "
                 "so a single production attempt may cost and pass differently")
    if (v.get("judge") or {}).get("trusted") is False:
        note += "; the passes come from a judge this verdict does not trust"
    return {"price_per_outcome": price, **sides, "why": why, "note": note}


def split_terms(v: dict) -> Optional[dict]:
    """MAR-2392, route by difficulty: when a change is proven worse in some segments, which
    segments it is proven to hold in on their own, so the person merging can send those to the
    candidate and keep the rest on the baseline. Advice only, never a ship: the decision on the
    whole change stays ``do_not_ship``. None unless a segment is proven worse and the answer is
    still a quality reading (``worse_in_segment`` or ``worse``) at the end: a refusal, a failed
    rule or a judge that is not trusted wins, since a ``holds`` read through an untrusted judge
    is no proof. A broken release rule withdraws it (the broken case may sit in a segment it
    would route), and so does a dearer candidate: routing work to a model that holds but costs
    more buys nothing. With the cost unknown, the advice says so. Cases with no segment label
    are never routed."""
    segs = v.get("segments") or []
    if (v.get("quality") not in ("worse_in_segment", "worse") or not any(s["worse"] for s in segs)
            or not (v.get("judge") or {}).get("trusted", True)
            or (v.get("rules") or {}).get("vetoed_by") or v.get("cost") == "dearer"):
        return None
    ship = [s["segment"] for s in segs if s.get("holds") and not s["worse"]]
    keep = [s["segment"] for s in segs if s["segment"] not in ship]
    if ship:
        why = (f"proven to hold in {', '.join(ship)} on their own cases: route those to the "
               f"candidate and keep {', '.join(keep)} on the baseline; cases with no segment "
               "label stay on the baseline"
               + ("; the cost per case is not known, so check it is lower before routing"
                  if v.get("cost") not in ("cheaper", "same") else ""))
    else:
        why = "no segment is proven to hold on its own cases, so nothing can be routed to it"
    return {"ship_in": ship, "keep_baseline_in": keep, "why": why}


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


def rates_of(ev: Evidence) -> tuple:
    """Each side's pass RATE over its tries, as three sets of pairs, and how many tries had no
    answer: with those left out, with each counted for the candidate (passed there, failed for the
    baseline), and with each counted against it. No pairs when no case was tried twice."""
    tries, many, skipped = ev.tries or ev.runs, False, 0
    known, best, worst = [], [], []
    for case, b, c in ev.pairs:
        row = []
        for strict, side, good in ((b, "baseline", 0.0), (c, "candidate", 1.0)):
            every = (tries.get(case) or {}).get(side) or [strict]
            got = [x for x in every if not isinstance(x, str)]
            blank, passed = len(every) - len(got), sum(got)
            skipped, many = skipped + blank, many or len(every) > 1
            row.append((passed / len(got) if got else strict, (passed + good * blank) / len(every),
                        (passed + (1.0 - good) * blank) / len(every)))
        for pairs, x, y in zip((known, best, worst), *row):
            pairs.append((case, x, y))
    if not many:
        return [], [], [], 0
    # the largest fall first: the cases a person should read
    return sorted(known, key=lambda r: r[2] - r[1]), best, worst, skipped


def fallen(pairs: list) -> frozenset:
    """The cases that passed at least half of their tries before and fail most of them now, which a
    critical or must-pass case may not do."""
    return frozenset(c for c, b, x in pairs if b >= 0.5 > x)


def _by_rate(ev: Evidence, known: list, best: list, worst: list, skipped: int) -> dict:
    """The reading by pass rates. An answer must survive the tries that had none: "got worse" if
    they had all gone the candidate's way (an outage leaves only the tries that failed), "holds"
    if they had all gone against it (an agent that goes silent on hard cases looks better)."""
    def read(pairs, fell):
        return _decide(replace(ev, pairs=pairs, by_rate=True), fell)

    from margin_referee.flags import SHIPS, can_say
    v = read(known, fallen(best))
    if not skipped:
        return v
    high, low = read(best, fallen(best)), read(worst, fallen(worst))
    for s, h, w in zip(v["segments"], high["segments"], low["segments"]):  # the same ones, in order
        s.update(worse=s["worse"] and h["worse"], holds=s["holds"] and w["holds"])
    if v["decision"] == "do_not_ship":
        why = ("" if high["decision"] == "do_not_ship" else
               "only without them does the pass rate fall by more than the bar allows")
    else:
        why = ("" if can_say(v) not in SHIPS or can_say(low) in SHIPS else
               "it holds only if they are left out: had they failed, it would not")
    if why:
        v.update(decision="not_enough_evidence", quality="unclear", promoted=False,
                 why=f"{skipped} tries had no answer, and {why}",
                 next="Run the tries that had no answer again, then compare."
                      + (" " + FORCED_NEXT if ev.forced else OPTIONAL_NEXT))
        v.pop("split_route", None)
        if v.get("judge"):  # nothing here for a judge's measured numbers to lift
            v["judge"].pop("on_scores_alone", None)
    return v


def _stricter(strict: dict, each: dict, rates: list, skipped: int) -> dict:
    """One verdict from the two readings of cases tried more than once: whole cases (a case passes
    only if every try did) and each case's pass rate. The stricter one stands with all its own
    reasons, so nothing beside the answer speaks for the other reading.

    Whole cases alone hid a fall: a case that already failed one try cannot fail again, so 240
    cases of ten tries, half going from 9 of 10 passed to 1 of 10, read "holds up" with 0 lost
    (found in review, 2026-12-31)."""
    from margin_referee.flags import can_say

    def rank(v):  # what a judge's measured numbers may still lift it to counts first
        return tuple(_STRICT.index(d) if d in _STRICT else -1
                     for d in (can_say(v), v["decision"])) + (v["promoted"],)

    def over(v):
        gap = v["quality_gap"] or {}
        return gap.get("bar_allows_points", 0) - gap.get("worst_case_points", 0)
    by = rank(each) < rank(strict) or (  # the same answer: the one further from the bar speaks
        rank(each) == rank(strict) and over(each) > max(over(strict), 0))
    v, other = (each, strict) if by else (strict, each)
    if by:
        v["why"] = "counting every try and not only the cases that passed every time, " + v["why"]
        v.update({k: strict[k] for k in ("baseline_passed", "candidate_passed")})
    for s, o in zip(v["segments"], other["segments"]):  # the same ones, in order
        holds = s["holds"] and o["holds"]  # work is routed only to a segment that holds both ways
        if o["worse"] and not s["worse"]:  # another veto decided: the fall is named all the same
            s.pop("by_rate", None)
            s.update(o)
        s["holds"] = holds
    for where, key in ((v, "split_route"), (v.get("judge") or {}, "split_route_withheld")):
        if where.get(key):
            where[key] = split_terms({**v, "judge": {"trusted": True}})
    n = len(rates)
    v["every_try"] = {
        "baseline_pass_rate": round(sum(b for _, b, _ in rates) / n, 4),
        "candidate_pass_rate": round(sum(c for _, _, c in rates) / n, 4),
        "fell": sum(c < b for _, b, c in rates), "rose": sum(c > b for _, b, c in rates),
        "without_an_answer": skipped, "decided": by}
    return v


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
        return "no case has an answer on both sides" if ev.unanswered else "no case ran on both models"
    if quality == "worse":
        return (worse_despite_missing(ev.unanswered) if not complete else
                f"the quality bound is {min(pb.upper, 1.0):.1%} behind, the bar allows {pb.margin:.1%}")
    if not complete:
        return (f"{len(ev.unanswered)} case(s) got no gradable answer{_top_reason(ev.unanswered)}"
                if ev.unanswered else ev.stopped) + ", so the comparison is incomplete" + (
            # both reasons: filling the gaps is not the only thing in the way
            f"; on the cases with an answer on both sides, the quality bound is {min(pb.upper, 1.0):.1%} behind "
            f"and the bar allows {pb.margin:.1%}" if ev.unanswered and pb.upper > pb.margin else "")
    if quality != "holds":
        need = ev.floor(k)
        noun = "cases" if units == n else "groups of cases"
        if units < need and k == 1:
            return f"{units} {noun} are too few to prove a switch: it needs about {need}"
        if units < need:
            return (f"with {k} tries on these cases (each model tried, and each time one was run "
                    f"again), it needs about {need}: the best of several looks better than it is. "
                    "Confirm it alone on fresh cases none of those runs used, where it is judged "
                    "as one try")
        return f"the quality bound is {min(pb.upper, 1.0):.1%} behind, the bar allows {pb.margin:.1%}"
    if cost_word == "cheaper":
        return "the candidate held the pass rate at the bar and costs less per case"
    if cost_word == "dearer":
        return "the candidate costs more per case: an upgrade, not a saving"
    if cost_word == "same":
        return "the candidate held the pass rate at the bar at the same cost per case"
    return f"the candidate held the pass rate at the bar, but {ev.cost_missing_why}, so no " \
           "saving is claimed"


SEVERAL_TRIES = ("each case was tried more than once, but the source does not say which tries belong "
                 "to one run, so run-to-run noise was not measured and no repeat count is estimated")

#: The largest suite the evidence planner considers.
PLAN_LIMIT = 2000


def _plan_cases(ev: Evidence, v: dict, out: dict, k: int, units: int) -> str:
    """The case counts of :func:`plan_terms`, written into ``out``, and what they say."""
    n, bp, cp, floor = len(ev.pairs), v["baseline_passed"], v["candidate_passed"], ev.floor(k)
    lost, won = v["lost"], v["won"]
    out["assumptions"].update(
        cases=n, baseline_pass_rate=round(bp / n, 4), candidate_pass_rate=round(cp / n, 4),
        discordant_rate=round((lost + won) / n, 4), lost=lost, won=won)
    r = stats.reach(n, bp, lost, won, candidates=k, limit=PLAN_LIMIT, max_drop=ev.max_drop)
    out["cases_to_hold"], out["cases_to_show_worse"] = r.settles_at, r.worse_at
    # the gate counts groups, so more cases in the same groups cannot reach it
    # (only where some size would hold: with none, the plan says so and no number is made up)
    short = units < min(n, floor) and r.settles_at is not None
    if short:
        out["groups_now"], out["groups_needed"] = units, floor
        for key in ("cases_to_hold", "cases_to_show_worse"):
            if out[key] is not None:
                out[key] = max(out[key], -(-floor * n // units))
    if short:
        said = (f"the gate counts groups, and these {n} cases come from {units}: it needs cases from "
                f"at least {floor} groups ({floor - units} more)")
    elif r.holds:
        said = (f"at the observed rates the {n} cases are enough to show it holds at the bar"
                if v["decision"] in ("ship", "ship_if_worth_the_cost") else
                f"at the observed rates the {n} cases taken together are enough to show it holds "
                "at the bar; the answer depends on more than their number, see the "
                "reason")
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
    return said


def plan_terms(ev: Evidence, v: dict, k: int, units: int) -> dict:
    """How many cases (and, with repeats, runs per case) would settle the observed gap at the
    bar: :func:`margin_referee.stats.reach` on the verdict's own counts, with every assumption
    it rests on written out. ⛔ An estimate, never a promise: it assumes the observed rates hold
    as the suite grows, and a suite of new cases may not behave like these."""
    n = len(ev.pairs)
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
    if ev.by_rate:
        said = ("no case count is worked out: the answer rests on how often each case passes over its "
                "tries, and more tries of the same cases settle less than more cases")
    else:
        said = _plan_cases(ev, v, out, k, units)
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
        out["repeats_note"] = SEVERAL_TRIES if v["repeats"] > 1 else (
            "one run per case: run-to-run noise was not measured, so no repeat count is estimated")
    out["summary"] = "estimated under stated assumptions: " + said
    return out


#: The unanswered reason ``replay`` writes when a call ended on the output limit.
CAPPED = "cut off by the output limit"


def explain_terms(ev: Evidence, v: dict) -> dict:
    """Fields that explain a verdict and never move it: ``capped_failures`` (the candidate's
    answers cut off by the output limit; the replay leaves them unanswered, never graded as
    fails), ``scoring`` (what grading the answers cost, next to what the models cost -- build
    list item 7) and, when the decision is ``not_enough_evidence``, ``settle`` (the plan's case
    counts plus whether the gap is smaller than the measured run-to-run flip rate)."""
    from margin_referee import scoring
    # An export that gives each case's cost recorded the models' spend, though this run spent nothing. It was called "not
    # recorded" beside the two costs per case (2026-12-27).
    per_case = (v.get("baseline_cost_per_case"), v.get("candidate_cost_per_case"))
    known = None not in per_case and bool(v.get("cases"))
    # The costs cover the compared cases, so with an unanswered one the sum is not the bill, and a receipt signs it.
    recorded = sum(per_case) * v["cases"] if known and not ev.unanswered else None
    out = {"capped_failures": sorted(str(u[0]) for u in ev.unanswered
                                     if u[1] == "candidate" and CAPPED in str(u[-1])),
           # Both sides of every paired case were graded. A declared judge false-pass rate is
           # how a team says a model judge scored these answers; the referee never calls one
           # itself, so when that is declared the judge's spend and count are the team's to
           # supply and are reported as not recorded until they do.
           "scoring": scoring.report(
               2 * len(ev.pairs),
               # A declared judge false-pass rate is a team saying a model judge graded these
               # answers; otherwise the source itself says what graded them.
               scored_by=(scoring.MODEL_JUDGE if ev.judge_false_pass_rate else ev.scored_by),
               application_spend_usd=ev.spend_usd or recorded or None)}
    if known and ev.unanswered and not ev.spend_usd:
        ours, now = "the models' own spend ", "is known only for the compared cases"
        for was in ("was not recorded either", "was not recorded"):   # the judge's own spend keeps its words
            out["scoring"]["summary"] = out["scoring"]["summary"].replace(ours + was, ours + now)
    capped = out["capped_failures"]
    if capped and not ev.refused:
        which = "all" if len(capped) == len(ev.unanswered) else f"{len(capped)} of"
        total = len(capped) if which == "all" else len(ev.unanswered)
        out["why"] = (f"{v['why']}; {which} {total} unanswered case(s) hit the output limit: "
                      "re-run with a higher --max-tokens")
    if v["decision"] == "not_enough_evidence":
        plan = v["plan"]
        settle = {k: plan[k] for k in ("cases_now", "cases_to_hold", "cases_to_show_worse",
                                       "groups_now", "groups_needed") if k in plan}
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
        if ev.unanswered:  # which ones: a count alone sends the reader searching
            out["changed_cases"]["no_answer"] = [str(u[0]) for u in ev.unanswered]
        out["next"] = next_step(ev, {**v, **out})
    return out


def answered(v: dict, others: dict, baseline: str, candidate: str, own_names: tuple = ()) -> dict:
    """Record which side another model answered. When it was the OTHER side's model, that part compared a model
    with itself: makers point an old name at the new model without an error. It can hold nothing up.
    ``own_names``: the sides whose name the customer chose (an Azure deployment), which say nothing about the
    model behind them."""
    from margin_referee.endpoints import same_model
    v["answered_by_another_model"] = others
    names = {"baseline": baseline, "candidate": candidate}
    if same_model(baseline, candidate):   # one model on both sides is the plan: a prompt or a host changed
        return v
    for side, other in (("baseline", "candidate"), ("candidate", "baseline")):
        same = sum(n for m, n in (others.get(side) or {}).items() if same_model(names[other], m))
        if not same or side in own_names or v["decision"] not in ("ship", "ship_if_worth_the_cost"):
            continue
        for k in ("plan", "quality_gap", "settle", "changed_cases"):   # worked out from pairs that say nothing
            if k in v:
                v[k] = {} if k in ("settle", "changed_cases") else None
        v.update(decision="not_enough_evidence", quality="one_model", cost="unknown", promoted=False,
                 answer="too close to call",
                 why=f"the {other}'s model answered {same} of the {side}'s calls, so this compared it with itself. The "
                     f"{side}'s name may now lead to that model",
                 next=f"Compare with answers saved while the {side}'s name still gave its own model, if you have any. "
                      "Running this again will not help while the name leads elsewhere.")
    return v


def groups_line(v: dict) -> str:
    """Said when no case names its group: the total can rise while one kind of case falls."""
    if v.get("segments") or v.get("decision") == "do_not_ship" or not v.get("cases"):
        return ""
    return ("Kinds: the cases are not split into kinds, so one kind of case could have got worse without showing here. Name each "
            "case's kind as its \"segment\" and run it again: free, on the same results\n")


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
    if v.get("quality") == "judge_not_trusted":
        return ("Measure the judge before reading this result: label outputs it was not tuned on, "
                "work out its TPR and TNR, and pass --judge-tpr and --judge-tnr. Adding cases will "
                "not settle it.")
    if held := (v.get("rules") or {}).get("held_by"):  # the pass rate is not what is open
        return ("The pass rate holds. What is open is " + ", ".join(held) + ": record the figure on "
                "every case of both runs, add cases, or raise the limit if this much more work is "
                "fine with you.")
    if v["unanswered"]:
        fix = ("raise --max-tokens" if v.get("capped_failures")
               else "rerun the cases that errored or were skipped in your eval run")
        reason = (f"{v['unanswered']} cases got no gradable answer. Fix those ({fix}) and "
                  "re-run before reading the result."
                  + ("" if v.get("capped_failures") else
                     " If the model itself never finished, score that case 0 instead: leaving it "
                     "out, or rerunning until it finishes, hides a failure your users would see."))
    elif not ev.pairs:
        reason = ("No case has a result on both sides, so nothing was compared. Check that the score "
                  "you named is in both files and that the case ids match, then run it again.")
    elif (v["settle"].get("gap_vs_noise") or {}).get("gap_smaller_than_noise"):
        flaky = sorted({c for s in ("baseline", "candidate")
                        for c in v["reliability"][s]["flipped_cases"]})
        reason = ("Your grader or the model gives different answers on the same case between "
                  "runs. Fix the flaky cases first"
                  + (f" ({', '.join(flaky)})" if flaky else "")
                  + ", or run more repeats; adding cases will not settle it.")
    elif v.get("quality") == "unproven_in_critical_segment":
        named = [s["segment"] for s in v["segments"] if s.get("critical") and not s["holds"]]
        reason = (f"Add cases to {', '.join(named)}, then run it again. Until then, there is no "
                  "evidence either way on it.")
    elif ev.by_rate:
        reason = ("Read the cases that pass less often now, named in worse_cases. Then add cases and run "
                  "it again; more tries of the same cases settle less.")
    else:
        st = v["settle"]
        need = next((x for x in (st["cases_to_hold"], st["cases_to_show_worse"]) if x), None)
        more = max(need - st["cases_now"], 0 if ev.group_of else 1) if need else 0
        # the size that would show it got worse is not the size that shows it holds (2026-12-31)
        reason = ("There are enough cases by their number, but the ones in a group rise and fall "
                  "together: add cases from new groups, then run it again. Until then, there is no "
                  "evidence either way." if need and not more and "groups_needed" not in st else
                  (f"Add about {more} more case{'s' * (more != 1)}, then run it again. "
                   if st["cases_to_hold"] else
                   f"If the rest go like these, about {more} more case{'s' * (more != 1)} would show it "
                   "got worse. ")
                  + "Until then, there is no evidence either way." if need and "groups_needed" not in st else
                  f"Add cases from at least {st['groups_needed'] - st['groups_now']} more groups, then run it "
                  f"again: these {st['cases_now']} cases come from {st['groups_now']}, and cases from one "
                  "group count once. Until then, there is no evidence either way." if need else
                  "More cases like these will not settle it: the gap is too close to what the "
                  "bar allows. Add cases that tell the two models apart, then run it again.")
        k = max(1, int(ev.candidates_tried))
        units = len({(ev.group_of or {}).get(c, c) for c, _, _ in ev.pairs})
        if units >= ev.floor(k):  # this run could have passed, so it was a try
            again = stats.reach(len(ev.pairs), v["baseline_passed"], v["lost"], v["won"],
                                candidates=k + 1, limit=PLAN_LIMIT, max_drop=ev.max_drop)
            more = again.settles_at or again.worse_at
            reason += (f" Running it again on these cases is another try: replay counts it, and "
                       f"check needs --candidates {k + 1}"
                       + (f", which takes about {more - len(ev.pairs)} more cases" if need and more
                          else "") + ". Fresh cases alone are judged as one try.")
    return FORCED_NEXT if ev.forced else reason + OPTIONAL_NEXT


#: A model judge's TPR and TNR must each reach this on held-out human labels before a verdict
#: graded by it can say ship (MAR-2383). Margin's product holds a judge criterion to the same bar.
JUDGE_BAR = 0.8


#: Model-name prefixes to the family that made them, for names with no ``provider/`` part.
FAMILIES = (("claude", "anthropic"), ("gpt", "openai"), ("gemini", "google"),
            ("gemma", "google"), ("llama", "meta"), ("grok", "xai"), ("deepseek", "deepseek"),
            ("mistral", "mistral"), ("mixtral", "mistral"), ("qwen", "qwen"), ("glm", "z-ai"),
            ("command", "cohere"), ("nova", "amazon"))
#: ``provider/`` parts that name a maker, spelled as gateways spell them.
MAKERS = {"anthropic": "anthropic", "openai": "openai", "google": "google", "meta": "meta",
          "meta-llama": "meta", "x-ai": "xai", "xai": "xai", "deepseek": "deepseek",
          "mistral": "mistral", "mistralai": "mistral", "qwen": "qwen", "z-ai": "z-ai",
          "cohere": "cohere", "amazon": "amazon"}


def family(model: str) -> str:
    """The family a model id belongs to (``openai/gpt-6-luna``, ``azure/gpt-4o`` and
    ``gpt-4.1`` are all ``openai``); empty when the name says nothing we can read, which is
    never taken to mean two models share a family."""
    m = (model or "").strip().lower()
    if "/" in m:  # a part that names no maker (openrouter/, azure/, bedrock/) only says who
        head, rest = m.split("/", 1)  # served it: read what follows
        return MAKERS.get(head) or family(rest)
    if "." in m and m.split(".", 1)[0] in MAKERS:  # bedrock's anthropic.claude-3
        return MAKERS[m.split(".", 1)[0]]
    if len(m) >= 2 and m[0] == "o" and m[1] in "134" and (len(m) == 2 or m[2] == "-"):
        return "openai"  # o1, o3-mini, o4-mini; never o3000
    return next((f for p, f in FAMILIES if m.startswith(p)), "")


def judge_terms(*, model_judge: bool, false_pass_rate: float = 0.0,
                tpr: Optional[float] = None, tnr: Optional[float] = None,
                judge_model: str = "", baseline_model: str = "",
                candidate_model: str = "") -> Optional[dict]:
    """What graded the verdict and whether that judge has earned trust. None for a code check.

    A declared false-pass rate is a measured TPR (1 minus it). A judge is trusted only when BOTH
    rates are measured and each is at or above :data:`JUDGE_BAR`: a judge that passes everything
    has a perfect TNR and finds no failure, and one that fails everything is the reverse.

    MAR-2393: a judge from the CANDIDATE's family (and not the baseline's) is not trusted for a
    ship whatever its TPR and TNR, because models grade their own family's output kindly and an
    agreement rate measured on labels cannot show a lean toward one side. The bias favours the
    candidate, so a loss found through it still stands (apply_judge only withholds a ship). A
    judge from the baseline's family leans the other way: noted, never blocking.
    """
    if not (model_judge or false_pass_rate or tpr is not None or tnr is not None):
        return None
    jf, bf, cf = family(judge_model), family(baseline_model), family(candidate_model)
    named = [(x, f) for x, f in ((judge_model, jf), (baseline_model, bf),
                                  (candidate_model, cf)) if x]
    leans = ("candidate" if jf and jf == cf and jf != bf else
             "baseline" if jf and jf == bf and jf != cf else
             "unknown" if judge_model and any(not f for _, f in named) else "")
    if tpr is None and false_pass_rate:
        tpr = 1.0 - false_pass_rate
    missing = [n for n, x in (("TPR", tpr), ("TNR", tnr)) if x is None]
    low = [f"{n} {x:.0%}" for n, x in (("TPR", tpr), ("TNR", tnr))
           if x is not None and x < JUDGE_BAR]
    why = ("its agreement with human labels was never measured" if len(missing) == 2 else
           f"its {missing[0]} was not measured" if missing else
           f"its {' and '.join(low)} is below {JUDGE_BAR:.0%}" if low else
           f"its TPR {tpr:.0%} and TNR {tnr:.0%} clear {JUDGE_BAR:.0%} on held-out labels")
    out = {"graded_by": "model judge", "tpr": tpr, "tnr": tnr, "bar": JUDGE_BAR,
           "trusted": not missing and not low, "why": why}
    if judge_model:
        out.update(judge_model=judge_model, leans_toward=leans or None)
    if leans == "candidate":
        out.update(trusted=False, why=(
            f"it is from the candidate's own family ({jf}) and the baseline is not, and models "
            "grade their own family's output kindly; grade with a judge from another family"))
    elif leans == "unknown":
        out["note"] = ("a model id here names no family we can read, so whether the judge leans "
                       "toward one side was not checked")
    elif leans == "baseline":
        out["note"] = (f"the judge is from the baseline's family ({jf}), so it leans against the "
                       "candidate: a ship found through it is conservative")
    return out


def apply_judge(v: dict, terms: Optional[dict]) -> dict:
    """A verdict graded by a judge that has not earned trust cannot say ship. Re-applicable: a
    second call first restores what the scores alone said, so new judge numbers can lift it."""
    prior = (v.get("judge") or {}).get("on_scores_alone")
    if prior:
        v.update(prior)
    held = (v.get("judge") or {}).get("split_route_withheld")
    if held:
        v["split_route"] = held
    v.pop("judge", None)
    if terms is None:
        return v
    v["judge"] = dict(terms)
    if not terms["trusted"] and v.get("split_route"):
        # a segment's "holds" through this judge is no proof; kept aside so a re-application
        # with trusted numbers restores it
        v["judge"]["split_route_withheld"] = v.pop("split_route")
    if not terms["trusted"] and v["decision"] in ("ship", "ship_if_worth_the_cost"):
        v["judge"]["on_scores_alone"] = {k: v.get(k) for k in ("decision", "quality", "why",
                                                               "promoted")}
        v["decision"], v["quality"], v["promoted"] = ("not_enough_evidence",
                                                      "judge_not_trusted", False)
        v["why"] = (f"it holds on the judge's scores, but the judge is not trusted yet: "
                    f"{terms['why']}. Label outputs to measure it (TPR and TNR at or above "
                    f"{JUDGE_BAR:.0%} on held-out labels), then give both")
    return v


#: Worst first: the order :func:`_fresh_decides` keeps the stricter answer by.
_STRICT = ("do_not_ship", "not_enough_evidence", "ship_if_worth_the_cost", "ship")


def _score(pairs: list, rate: dict) -> dict:
    """``rate``: each case's pass rates where it was tried more than once, so a fall shows."""
    n, gap = len(pairs), sum(c - b for b, c in (rate.get(k, (b, c)) for k, b, c in pairs))
    b, c = int(sum(x for _, x, _ in pairs)), int(sum(x for _, _, x in pairs))
    return {"cases": n, "baseline_passed": b, "candidate_passed": c,
            "change_points": round(100 * gap / n, 1) if n else None}


def _fresh_decides(ev: Evidence) -> dict:
    """The verdict when some cases are the ones the change was tuned on. A score climbs on those
    whether or not the change is any better, so they cannot say it holds up; a loss on them is
    still a loss. The answer is the stricter of two: the cases it never saw, and every case. So
    marking a case can never turn a no into a yes."""
    tuned = {str(c) for c in ev.tuned_on}
    seen = [p for p in ev.pairs if str(p[0]) in tuned]
    new = [p for p in ev.pairs if str(p[0]) not in tuned]
    whole = decide(replace(ev, tuned_on=()))
    if whole["decision"] not in _STRICT or not (
            seen or any(str(u[0]) in tuned for u in ev.unanswered)):
        return whole  # refused before spend, or the marked cases are not in this comparison
    cost, own = ev.cost, [(ev.measures or {}).get(p[0]) or {} for p in new]
    if cost and new and all("cost" in m.get(s, {}) for m in own for s in cost):
        cost = {s: sum(m[s]["cost"] for m in own) / len(own) for s in cost}
        spent = ""
    else:  # the source gave a total, not a cost per case
        spent = " Cost per case is over every case." if cost else ""
    v = decide(replace(ev, tuned_on=(), pairs=new, cost=cost, set_aside=tuple(p[0] for p in seen),
                       runs={c: r for c, r in ev.runs.items() if str(c) not in tuned},
                       unanswered=[u for u in ev.unanswered if str(u[0]) not in tuned]))
    rate = {c: (x, y) for c, x, y in rates_of(ev)[0]}
    a, b = _score(seen, rate), _score(new, rate)
    line = " ".join(f"{who} {s['cases']} case(s) it {did}: {s['change_points']:+g} points."
                    for who, did, s in (("On the", "was tuned on", a), ("On the", "never saw", b))
                    if s["cases"])
    # ``promoted`` ranks too: it is the one yes that acts without a person
    if (_STRICT.index(whole["decision"]), whole["promoted"]) < (_STRICT.index(v["decision"]), v["promoted"]):
        v, by, spent = whole, "every case", ""
        v["why"] = f"over every case, tuned on or not: {v['why']}"
    else:
        by = "the cases it never saw"
        v["why"] = (f"judged on the {len(new)} case(s) the change was not tuned on: {v['why']}"
                    if new else "every case here is marked as tuned on, so none is left that can "
                    "say the change holds up")
        if v["decision"] == "not_enough_evidence" and v.get("next"):
            v["next"] += " Any case you add must be one the change was not tuned on."
    v["tuned_on"] = {**a, "never_saw": b, "decided_by": by,
                     "line": f"{line} Decided by {by}.{spent}"}
    return v


def decide(ev: Evidence) -> dict:
    """The verdict on ``ev``. Pure: it reads nothing else and nothing edits its answer."""
    if ev.tuned_on:
        return _fresh_decides(ev)
    known, best, worst, skipped = rates_of(ev)
    strict = _decide(ev, fallen(best))
    if not known:
        return strict
    return _stricter(strict, _by_rate(ev, known, best, worst, skipped), known, skipped)


def _decide(ev: Evidence, fell: frozenset) -> dict:
    """One reading of the evidence. ``fell``: see :func:`fallen`."""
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
    repeats = max((sum(not isinstance(x, str) for x in got)
                   for s in (ev.runs or ev.tries).values() for got in s.values()), default=1) or 1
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
                                        if ev.unanswered and not ev.stopped else None,
                                        ev.by_rate))
    v = apply_extras(v, early, k, reliability_terms(ev.runs, repeats),
                     weighted_terms(ev.pairs, ev.weight_of or {}, ev.weight_covers))
    if ev.rules is not None:
        v = rules_mod.apply(v, rules_mod.terms(ev.rules, ev.pairs, ev.rule_fails,
                                               ev.group_of, ev.measures, k, ev.set_aside, fell))
    v = apply_critical(v, critical_terms(ev.pairs, ev.critical_cases, fell))
    v = apply_preflight(v, ev.preflight, ev.refused)
    from margin_referee import scoring
    v = apply_judge(v, judge_terms(model_judge=ev.scored_by == scoring.MODEL_JUDGE,
                                   false_pass_rate=ev.judge_false_pass_rate,
                                   tpr=ev.judge_tpr, tnr=ev.judge_tnr,
                                   judge_model=ev.judge_model, baseline_model=ev.baseline_model,
                                   candidate_model=ev.candidate_model))
    v["promoted"] = v["decision"] == "ship" and v["cost"] == "cheaper"
    split = split_terms(v)
    if split:
        v["split_route"] = split
    v["plan"] = plan_terms(ev, v, k, units)
    v.update(explain_terms(ev, v))
    return v
