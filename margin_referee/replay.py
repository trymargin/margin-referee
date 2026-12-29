"""Run both models on every case, grade each answer with the case's own check, and decide.

A case either side could not answer (an error, or an answer cut off by the output limit) is left
out and counted, never graded as a fail, and a replay with any such case promotes nothing: a
verdict on the survivors would grade the candidate only on what it finished.

Every candidate tried against the same baseline on overlapping cases is remembered in a local
ledger (``~/.margin-referee/ledger.json``), so the bar rises with each one and renaming or
trimming the cases does not reset it. A fresh set no candidate ran on is judged as one candidate:
that is how a winner is confirmed on held-out cases.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Optional

from margin_referee import forecast, stats
from margin_referee import rules as rules_mod
from margin_referee.cases import (MIN_EARLY_STOP_CASES, Case, grade, planned_looks, retries,
                                  stop_early, stop_reason)
# The decision rule lives in ``decide``; these names stay importable from here.
from margin_referee.decide import (  # noqa: F401
    MIN_SEGMENT_CASES, Evidence, _top_reason, apply_segments, decide, decision_terms,
    filled_bound, segment_terms, unanswered_reasons, worse_despite_missing,
)

LEDGER = pathlib.Path(os.environ.get("MARGIN_REFEREE_LEDGER",
                                     pathlib.Path.home() / ".margin-referee" / "ledger.json"))
OVERLAP = 0.1


@dataclass
class Result:
    pairs: list = field(default_factory=list)          # (case id, baseline score, candidate score)
    cost: dict = field(default_factory=lambda: {"baseline": 0.0, "candidate": 0.0})
    unanswered: list = field(default_factory=list)     # (case id, side, why)
    stopped: str = ""
    spend_usd: float = 0.0
    #: With repeats: ``{case id: {side: [each run's score]}}``; ``pairs`` holds the strict result.
    runs: dict = field(default_factory=dict)
    #: Set when the replay stopped because the answer was already ``do_not_ship``: a deliberate
    #: stop, not a failure, so ``stopped`` stays empty.
    stopped_early: Optional[dict] = None
    #: Set by ``cases.checked_run``: what the preflight found, and why it refused the run.
    preflight: Optional[dict] = None
    refused: str = ""
    #: The highest output limit a call was sent with (a cut-off answer is retried at double).
    max_tokens: int = 0
    #: Spend on the cases both sides answered: what the budget estimate is made from.
    answered_usd: float = 0.0
    #: With release rules: ``{case id: {side: [rules broken]}}`` for each paired case (a side
    #: breaks a rule when any of its repeats did).
    rule_fails: dict = field(default_factory=dict)
    #: Every answered run: ``(case id, side, run number, score, cost)``. What ``--cases-out``
    #: writes, so ``noise`` and ``check`` can read a replay without a runner of your own.
    records: list = field(default_factory=list)
    #: Input tokens on the paired cases, per side: ``in`` is all input (fresh, cache reads and
    #: writes), ``cached`` the cache reads, ``split`` False once any call's reply did not say
    #: how much was cached (MAR-2316). What :func:`cache_of` reads.
    tokens: dict = field(default_factory=lambda: {
        s: {"in": 0, "cached": 0, "split": True} for s in ("baseline", "candidate")})


#: A change of this many points in the cache-hit share is named in the verdict (MAR-2316).
CACHE_SHIFT = 0.10


def _tap(chat: Callable, sink: list) -> Callable:
    """``chat``, keeping each reply's ``(input, cache reads, split recorded)`` in ``sink``."""
    def call(*args, **kwargs):
        r = chat(*args, **kwargs)
        read = int(getattr(r, "cache_read_tokens", 0) or 0)
        sink.append((int(getattr(r, "input_tokens", 0) or 0) + read, read,
                     bool(getattr(r, "cache_recorded", False))))
        return r
    return call


def cache_of(tokens: dict) -> dict:
    """Each side's cache-hit share (cache reads over all input), None for a side whose split was
    not recorded or that read no input, and ``line`` when the share moved by ``CACHE_SHIFT`` or
    more between the sides. ``tokens`` is ``{side: {"in", "cached", "split"}}``. A change that
    stops a prompt from hitting the cache can cost more with the same token count, so this is
    shown even when no price is (MAR-2316). Shared by ``replay`` and ``ontology-sql``."""
    out = {s: ({"fresh_in": round(u["in"] - u["cached"], 1), "cached_in": round(u["cached"], 1),
                "share": round(u["cached"] / u["in"], 4)}
               if u["split"] and u["in"] > 0 else None)
           for s, u in tokens.items()}
    out["line"] = None
    if out.get("baseline") and out.get("candidate"):
        was, now = out["baseline"]["share"], out["candidate"]["share"]
        if abs(now - was) >= CACHE_SHIFT:
            out["line"] = (f"the candidate's cache-hit share {'fell' if now < was else 'rose'} "
                           f"from {was:.0%} to {now:.0%}"
                           + (": the candidate broke caching" if now < was else ""))
    return out


def with_system(messages: list, system: Optional[str]) -> list:
    if system is None:
        return messages
    rest = messages[1:] if messages and messages[0].get("role") == "system" else messages
    return [{"role": "system", "content": system}, *rest]


def _one(case: Case, side: str, chat: Callable, system: Optional[str], max_tokens: int,
         tools: Optional[list] = None, rules=None, kept: Optional[list] = None):
    """One call for one side: ``(score, cost, error, release rules broken)``. ``tools``
    replaces the case's own tool list when given (``[]`` offers none); ``run`` gives it to the
    candidate only. ``tool_choice`` is sent only together with tools."""
    msgs = with_system(case.messages, system) if side == "candidate" else case.messages
    tools = case.tools if tools is None else tools
    extra = {"tools": tools} if tools else {}
    if tools and case.tool_choice is not None:
        extra["tool_choice"] = case.tool_choice
    try:
        r = chat(msgs, max_tokens=case.max_tokens or max_tokens,
                 response_format=case.response_format, **extra)
    except Exception as exc:  # noqa: BLE001 - an unanswered call is a missing pair, named
        return None, 0.0, f"{type(exc).__name__}: {exc}"[:200], []
    if r.finish_reason == "length":
        return None, r.cost_usd, "cut off by the output limit", []
    calls = getattr(r, "tool_calls", None)
    if kept is not None:
        kept.append({"answer": r.text, **({"tool_calls": calls} if calls else {})})
    try:
        passed = grade(r.text, case, calls)
    except Exception as exc:  # noqa: BLE001 - a check that cannot run grades nothing
        return None, r.cost_usd, f"check failed: {type(exc).__name__}: {exc}"[:200], []
    if kept is not None:
        kept[-1].update(passed=passed, cost=r.cost_usd)
    broke = rules_mod.failures(rules, r.text, calls, offered_names(tools)) if rules else []
    return (1.0 if passed else 0.0), r.cost_usd, None, broke


def offered_names(tools: Optional[list]) -> Optional[list]:
    """The function names a call was offered, or None when it was offered no tools (then a
    tool call is judged on its own shape only)."""
    if not tools:
        return None
    return [(t.get("function") or {}).get("name") for t in tools if isinstance(t, dict)]


def _side(case: Case, side: str, chat: Callable, system: Optional[str], max_tokens: int,
          repeats: int, tools: Optional[list] = None, rules=None,
          answers: Optional[dict] = None):
    """``(strict score, mean cost of one run, total cost, error, each run's score, rules
    broken)``: the side passes only when all ``repeats`` runs passed (pass^k), and breaks a
    rule when any run broke it. One run with no answer drops it."""
    scores, costs, total, broke = [], [], 0.0, []
    kept = None if answers is None else []
    for _ in range(max(1, repeats)):
        score, cost, err, b = _one(case, side, chat, system, max_tokens,
                                   case.tools if tools is None else tools, rules, kept)
        total += cost
        if err:
            if kept:   # part of a side is not a grade, and never replaces a side kept whole
                answers.setdefault((case.id, side), [
                    {k: v for k, v in x.items() if k not in ("passed", "cost")} for x in kept])
            return None, 0.0, total, err, [], [], []
        scores.append(score)
        costs.append(cost)
        broke += [x for x in b if x not in broke]
    if kept is not None:
        answers[case.id, side] = kept
    return min(scores), total / len(scores), total, None, scores, broke, costs


def run(cases: list, baseline_chat: Callable, candidate_chat: Callable, *, cap_usd: float,
        candidate_system: Optional[str] = None, max_tokens: int = 8192,
        workers: int = 8, repeats: int = 1, early_stop: bool = True, stop_below: float = 0.0,
        candidates: int = 1, candidate_tools: Optional[list] = None,
        seed: Optional[Result] = None, floor: Optional[int] = None,
        rules: Optional[rules_mod.Rules] = None,
        max_drop: Optional[float] = None, answers: Optional[dict] = None) -> Result:
    """Both sides on every case until the next batch could cross ``cap_usd``.

    ``repeats`` runs each case that many times per side (spend scales with it; the cap prices a
    whole case, every repeat included). With ``early_stop``, once ``MIN_EARLY_STOP_CASES`` cases
    have both sides the replay stops as soon as the answer is already ``do_not_ship``, at a z
    corrected for the planned looks and the ``candidates`` tried; it never stops early for
    ship. ``stop_below`` also stops it when the forecast chance of any clear answer is under that
    share: the run is then incomplete, so it can only end too close to call. ``candidate_tools`` is a tool change: the candidate is offered that tool list in
    place of each case's own, and the baseline keeps the case's tools.

    The run guards its own spend (2026-11-27). A 402 stops it at once: every later call would
    fail the same way. With ``floor`` (the gate's ``cases_needed``, from ``cases.checked_run``)
    it stops as soon as the cases that can still be answered no longer reach it. When it ends,
    each case left unanswered by a transient error, or by the output limit, is tried once more
    (``cases.retries``). ``seed`` is a result to continue from: the smoke cases, already run.
    With ``rules``, each answer is also checked against the release rules (``rule_fails``).
    ``max_drop`` is the team's own bar: the early stop reads a loss against it. ``answers``, when
    given, is filled with ``{(case id, side): [each run's answer, tool calls, passed, cost]}``."""
    out = seed or Result()
    out.max_tokens = max(out.max_tokens, max_tokens)
    i = start = len(out.pairs) + len(out.unanswered)
    worst = out.spend_usd / i if i else 0.0
    looks, looked = planned_looks(len(cases), workers), 0
    group_of = {c.id: c.group for c in cases if c.group}

    def bound(ps, family):
        return stats.bound_over(ps, z=stats.family_z(family), group_of=group_of,
                                max_drop=max_drop)

    def pair(case, limit=max_tokens):
        tb, tc = [], []
        b = _side(case, "baseline", _tap(baseline_chat, tb), None, limit, repeats, rules=rules,
                  answers=answers)
        c = _side(case, "candidate", _tap(candidate_chat, tc), candidate_system, limit, repeats,
                  candidate_tools, rules, answers)
        return case, b, c, {"baseline": tb, "candidate": tc}

    def take(case, b, c, used):
        """Fold one case in: its unanswered entry, or None when both sides answered."""
        nonlocal worst
        (bs, bc, bt, be, br, bx, bk), (cs, cc, ct, cerr, cr, cx, ck) = b, c
        out.spend_usd += bt + ct
        worst = max(worst, bt + ct)
        if be or cerr:
            return (case.id, "baseline" if be else "candidate", be or cerr)
        for side, calls in used.items():  # paired cases only, as for the cost
            t = out.tokens[side]
            for tin, read, recorded in calls:
                t["in"] += tin
                t["cached"] += read
                t["split"] = t["split"] and recorded
        out.answered_usd += bt + ct
        out.cost["baseline"] += bc
        out.cost["candidate"] += cc
        out.pairs.append((case.id, bs, cs))
        out.records += [(case.id, side, i, sc, co) for side, scs, cos in (
            ("baseline", br, bk), ("candidate", cr, ck)) for i, (sc, co) in enumerate(
                zip(scs, cos), 1)]
        if rules is not None:
            # same_shape and shorter_output compare the two sides, so they are decided here
            bx, cx = rules_mod.pair(rules, bx, cx)
            out.rule_fails[case.id] = {"baseline": bx, "candidate": cx}
        if repeats > 1:
            out.runs[case.id] = {"baseline": br, "candidate": cr}
        return None
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        while i < len(cases):
            room = cap_usd - out.spend_usd
            size = workers if worst == 0 else min(workers, int(room // worst))
            if size < 1 or room <= 0:
                out.stopped = f"stopped at the ${cap_usd:.2f} cap after {i} cases"
                break
            if seed is not None and i == start:  # end where an unseeded run's batch would
                size = min(size, (1 - i) % workers or workers)
            batch = cases[i:i + (1 if worst == 0 else size)]
            for case, b, c, used in pool.map(pair, batch):
                if (u := take(case, b, c, used)) is not None:
                    out.unanswered.append(u)
            i += len(batch)
            out.stopped = stop_reason(out.unanswered, i, len(cases), floor, max_tokens,
                                      cases)
            if out.stopped:
                break
            # never more looks than the test was corrected for (a tight cap shrinks batches)
            if (early_stop or stop_below) and looked < looks and len(out.pairs) >= MIN_EARLY_STOP_CASES:
                looked += 1
                out.stopped_early = stop_early(out.pairs, len(cases), looks, bound, candidates,
                                               len(out.unanswered)) if early_stop else None
                if out.stopped_early:
                    break
                out.stopped = forecast.unlikely(out.pairs, len(cases), stop_below, max_drop=max_drop,
                                                candidates=candidates)
                if out.stopped:
                    break
        again = [] if out.stopped or out.stopped_early else retries(out.unanswered, max_tokens)
        if worst:  # only the retries the cap still has room for
            again = again[:max(0, int((cap_usd - out.spend_usd) // worst))]
        by_id = {c.id: c for c in cases}
        for (u, limit), (case, b, c, used) in zip(again, pool.map(
                lambda a: pair(by_id[a[0][0]], a[1]), again)):
            out.max_tokens = max(out.max_tokens, limit)
            if take(case, b, c, used) is None:  # a second failure keeps the first one's reason
                out.unanswered.remove(u)
    return out


def forecast_file() -> pathlib.Path:
    """Where finished runs are kept for ``forecast`` to learn from, beside the ledger."""
    return LEDGER.with_name("forecast.jsonl")


def remember(res: Result, cases: list, candidates: int, max_drop: Optional[float],
             stop_below: float = 0.0) -> None:
    """A run that went to its end teaches the forecast. One that was cut short is only counted: how it
    would have ended is not known."""
    if res.refused or not res.pairs:
        return
    done = len(res.pairs) == len(cases) and not (res.stopped or res.stopped_early)
    forecast.remember(forecast_file(), res.pairs, case_fps(cases), candidates=candidates, max_drop=max_drop,
                      stop_below=stop_below, finished=done)


def case_fps(cases: list) -> set:
    return {hashlib.sha256(json.dumps([c.messages, c.check, c.value], sort_keys=True)
                           .encode()).hexdigest()[:12] for c in cases}


def tries(prior: list, candidate: str) -> int:
    """How many tries this run is part of, itself included, from the earlier runs on these cases:
    ``(candidate, whether it had enough cases to pass)``. Every other candidate is a try. So is
    every earlier run of the SAME candidate that could have passed: run a change again until it
    holds and one of the runs will, by luck. A run too small to pass gave luck no chance, so growing
    a small set costs nothing."""
    chances = [c for c, could_pass in prior if could_pass]
    return 1 + len(chances) + len({c for c, _ in prior} - {*chances, candidate})


def forget_last(cases: list, baseline: str, candidate: str,
                ledger: Optional[pathlib.Path] = None) -> None:
    """Take back the try just recorded: the run judged nothing (a bad key, a refused payment)."""
    ledger = ledger or record_and_count.__defaults__[0] or LEDGER
    try:
        rows, mine = json.loads(ledger.read_text()), sorted(case_fps(cases))
    except (OSError, ValueError):
        return
    at = next((i for i in range(len(rows) - 1, -1, -1) if (baseline, candidate, mine) == tuple(
        rows[i].get(k) for k in ("baseline", "candidate", "cases"))), None)
    if at is not None:
        del rows[at]
        ledger.write_text(json.dumps(rows))


def record_and_count(cases: list, baseline: str, candidate: str,
                     ledger: Optional[pathlib.Path] = None, *, record: bool = True,
                     could_pass: Optional[bool] = None) -> int:
    """Remember this run and return how many :func:`tries` were made against ``baseline`` on
    these cases or a set sharing ``OVERLAP`` of them (this one included). ``record=False`` only
    counts: a run refused for its size never ran, so it is not a try. ``could_pass`` is whether this
    run has enough independent cases for the bar and the tries it is held to; not given (and in a
    ledger from before 0.1.38), it is read off the default bar for one try."""
    mine, ledger = case_fps(cases), ledger or LEDGER
    try:
        rows = json.loads(ledger.read_text())
    except (OSError, ValueError):
        rows = []
    need = max(1, int(OVERLAP * len(mine)))
    prior = [(r["candidate"], r.get("could_pass", len(r["cases"]) >= stats.gate_floor(1)))
             for r in rows if r.get("baseline") == baseline
             and len(mine & set(r.get("cases", []))) >= need]
    if record:
        rows.append({"baseline": baseline, "candidate": candidate, "cases": sorted(mine),
                     **({} if could_pass is None else {"could_pass": could_pass})})
        ledger.parent.mkdir(parents=True, exist_ok=True)
        ledger.write_text(json.dumps(rows))
    return tries(prior, candidate)


def verdict(res: Result, candidates: int = 1, seg_of: Optional[dict] = None,
            critical: tuple = (), weight_of: Optional[dict] = None,
            group_of: Optional[dict] = None,
            rules: Optional[rules_mod.Rules] = None, forced: bool = False,
            max_drop: Optional[float] = None, critical_cases: tuple = (),
            tuned_on: tuple = ()) -> dict:
    """The verdict on a replay: :func:`margin_referee.decide.decide` on what the run gathered.
    ``rules`` are the release rules the run checked its answers against; ``critical_cases`` the
    case ids the file marked critical (MAR-1778), ``tuned_on`` the ones the change was tuned on."""
    return decide(evidence_of(res, candidates, seg_of=seg_of, critical=critical,
                              critical_cases=critical_cases, tuned_on=tuned_on,
                              weight_of=weight_of, group_of=group_of, rules=rules,
                              rule_fails=dict(res.rule_fails) if rules is not None else None,
                              forced=forced, max_drop=max_drop))


def evidence_of(res: Result, candidates: int = 1, **context) -> Evidence:
    """What a replay gathered, as :class:`Evidence`. Cost is the mean per paired case; a run that
    priced nothing (0 and 0) has no known cost."""
    n = len(res.pairs)
    priced = n > 0 and (res.cost.get("baseline") or res.cost.get("candidate"))
    return Evidence(pairs=list(res.pairs), unanswered=list(res.unanswered),
                    cost={s: v / n for s, v in res.cost.items()} if priced else None,
                    candidates_tried=candidates, stopped=res.stopped,
                    stopped_early=res.stopped_early, runs=res.runs,
                    spend_usd=res.spend_usd, preflight=res.preflight, refused=res.refused,
                    **context)


def case_rows(res: Result, cases: list, baseline: str, candidate: str,
              answers: Optional[dict] = None) -> list:
    """Per-case results as rows ``noise``, ``check`` and ``fit --results`` read as they are: one
    per case, side and run, with the case id, segment, ``passed``, cost and the model's label.
    ``scores`` and ``metrics.estimated_cost`` are the Braintrust shape ``check`` reads (scorer
    ``passed``). With ``answers`` (see ``run``) a row also carries the model's ``answer``, and its
    ``tool_calls`` when it made any, so an old model's answers outlive the model. The key is not
    ``output``: ``check`` applies its release rules to that, and reads a tool call with no text as
    an empty reply. A side that answered a case the other side did not keeps its own result, so an
    old model's grade is there for the next candidate.
    A case a side could not answer is a row with ``passed: null`` and an ``error``."""
    seg = {c.id: c.segment for c in cases}
    crit = {c.id for c in cases if c.critical}  # MAR-1778: carried so ``check`` honours it
    tuned = {c.id for c in cases if c.tuned}
    label = {"baseline": baseline, "candidate": candidate}

    def row(case, side, run, passed, cost, **more):
        return {"id": case, "dataset_record_id": case, "segment": seg.get(case, ""),
                "side": side, "model": label[side], "run": run, "passed": passed, "cost": cost,
                "metadata": {"segment": seg.get(case, ""),
                             **({"critical": True} if case in crit else {}),
                             **({"tuned": True} if case in tuned else {})}, **more}
    def said(case, side, run):
        kept = (answers or {}).get((case, side)) or []
        got = kept[run - 1] if len(kept) >= run else {}
        return {k: v for k, v in got.items() if k not in ("passed", "cost")}
    rows = [row(c, side, run, bool(sc), co, scores={"passed": float(sc)},
                metrics={"estimated_cost": co}, **said(c, side, run))
            for c, side, run, sc, co in res.records]
    for c, failed, why in res.unanswered:
        got = {s: (answers or {}).get((c, s)) or [] for s in ("baseline", "candidate")}
        whole = {s for s, xs in got.items() if xs and all("passed" in x for x in xs)}
        if len(whole) == 2:
            # Whole on different tries, so the replay never paired them. The old model may be
            # gone tomorrow: its grade is the one to keep.
            whole.discard("candidate")
            failed, why = "candidate", "the two sides finished on different tries"
        for s, xs in got.items():
            if s in whole:
                rows += [row(c, s, n, x["passed"], x["cost"], **said(c, s, n),
                             scores={"passed": float(x["passed"])},
                             metrics={"estimated_cost": x["cost"]}) for n, x in enumerate(xs, 1)]
            elif s == failed or failed in whole or xs:
                rows += [row(c, s, n, None, None, **said(c, s, n), error=why if s == failed
                             else "gave no complete answer") for n in range(1, max(1, len(xs)) + 1)]
    return rows


def only_side(text: str, side: Optional[str] = None) -> str:
    """The rows of a ``--cases-out`` file (or any JSONL) for one side. A file whose rows carry no
    ``side`` is returned as it is; one that does is cut to ``side`` (default: the baseline)."""
    try:
        if "side" not in json.loads(text):
            return text  # one JSON document (promptfoo writes its results over many lines)
    except (ValueError, TypeError):
        pass
    rows = [(ln, json.loads(ln)) for ln in text.splitlines() if ln.strip().startswith("{")]
    if not any(isinstance(r, dict) and "side" in r for _, r in rows):
        return text
    return "\n".join(ln for ln, r in rows if r.get("side") == (side or "baseline")) + "\n"


def side_events(events: list, side: str) -> list:
    """``events`` as a ``--cases-out`` file read for one side; events with no ``side`` (any other
    experiment export) come back as they are."""
    if not any("side" in e for e in events):
        return events
    return [e for e in events if e.get("side") == side]
