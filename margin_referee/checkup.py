"""What, if anything, blocks a verdict on this suite? The check-up ``fit`` prints.

A checklist, never a grade: every line is a number, its n, and one of three kinds. ``blocker``
means a verdict on this suite cannot stand until it is fixed; ``observation`` is measured and does
not block; ``not_measured`` means the input lacks the data, and the line says what to supply.
Nothing unmeasured is ever reported as a zero, and nothing here calls a check fine or broken.

The lines (spec: docs/research/EVAL_QUALITY_GRADE_2026_11_27.md section 3, in the product repo):
run accounting, size against the bar, case independence, saturation, cases that never fail or never pass, duplicate
cases, discriminating power, judge agreement, segment coverage, flakiness under repeats.

Results are read from the rows that carry an outcome: a promptfoo results file (``success``,
``error``), Braintrust or LangSmith style events (``scores``), or JSONL with ``pass`` / ``passed``
/ ``success`` / ``score`` and ``error``. Optional fields: ``model`` (or ``metadata.model``,
promptfoo ``provider``), ``run`` / ``trial`` / ``repeat`` (or in ``metadata``), ``judge_pass`` and
``human_pass`` (a judge's verdict and a person's label on the same output).
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from statistics import median
from typing import Optional

from margin_referee import stats
from margin_referee.cases import RUNS_NEEDED_Z, _segment, flip_rate, fresh, runs_needed

#: The failure rate the "would go unseen" sentence is stated for.
UNSEEN_RATE = 0.10
#: Runs at which a case failing 10% of the time would show no failure at most 5% of the time
#: (0.9^29 = 4.7%). Below it a case that never failed is "too few runs to say".
RUN_FLOOR = math.ceil(math.log(0.05) / math.log(1 - UNSEEN_RATE))
#: A judge counts only with TPR and TNR at or above this (the product's ``validate_judge`` bar).
JUDGE_MIN = 0.8
#: Labels needed of each kind (human pass, human fail) before judge agreement is stated.
JUDGE_MIN_PER_CLASS = 10
#: A segment is judged on its own only with at least this many cases (``decide``'s rule).
MIN_SEGMENT_CASES = 10


def unseen(runs: int, rate: float = UNSEEN_RATE) -> float:
    """The chance that ``runs`` runs show no failure from a case failing ``rate`` of the time:
    ``(1 - rate) ** runs``."""
    return (1.0 - rate) ** runs


def never_words(passed: int, runs: int, rate: float = UNSEEN_RATE) -> str:
    """The plain sentence for a case (or check) whose result never changed. "passed 11 of 11; a
    10% failure rate would go unseen about 31% of the time". Never "fine", never "broken"."""
    what = "failure" if passed == runs else "pass"
    verb = "passed" if passed == runs else "failed"
    said = (f"{verb} {runs} of {runs}; a {rate:.0%} {what} rate would go unseen about "
            f"{unseen(runs, rate):.0%} of the time")
    return said if runs >= RUN_FLOOR else said + ": too few runs to say"


def constant_checks(vectors: dict) -> list:
    """Every check (or case) whose result never changed, with its run count. ``vectors`` is
    ``{name: [True/False/None per run]}`` (None: not run). Each row: name, runs, passed, ``never``
    ("failed" or "passed"), ``enough_runs`` (at least :data:`RUN_FLOOR`) and ``says``. Shared with
    the product's ``eval_audit``, so the two read a one-run-per-outcome suite the same way."""
    out = []
    for name in sorted(vectors):
        seen = [v for v in vectors[name] if v is not None]
        runs, passed = len(seen), sum(1 for v in seen if v)
        if runs and passed in (0, runs):
            out.append({"name": name, "runs": runs, "passed": passed,
                        "never": "failed" if passed == runs else "passed",
                        "enough_runs": runs >= RUN_FLOOR, "says": never_words(passed, runs)})
    return out


@dataclass(frozen=True)
class Result:
    """One scored (or errored) run of one case. ``passed`` is None when the run errored or
    carried no usable score."""
    case: str
    passed: Optional[bool]
    model: str = ""
    run: str = ""
    error: str = ""
    judge: Optional[bool] = None
    human: Optional[bool] = None
    #: The row's segment label (as a case file reads it), when it carries one.
    segment: str = ""
    #: The run's cost in USD, when the row records one (promptfoo ``cost``).
    cost: Optional[float] = None
    #: What the case asked and what it expected: promptfoo's ``vars`` and ``assert`` (MAR-2442).
    question: object = None
    expected: object = None


def _bool(v) -> Optional[bool]:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) and v in (0, 1):
        return bool(v)
    return None


def _meta(row: dict) -> dict:
    return row.get("metadata") if isinstance(row.get("metadata"), dict) else {}


def _score(row: dict, scorer: Optional[str], threshold: float):
    """``(passed, why not)`` from a row's outcome fields; ``(None, "")`` when it has none. A named
    ``scorer`` kept on the row itself is read when nothing else on the row is a result."""
    if scorer and not row.get("scores") and not {"pass", "passed", "success"} & row.keys() and row.get(scorer) is not None:
        row = {"scores": {scorer: row[scorer]}}
    for k in ("pass", "passed", "success"):
        if k in row:
            b = _bool(row[k])
            return (b, "") if b is not None else (None, f"{k} is not true or false")
    s = row.get("score")
    scores = row.get("scores")
    if isinstance(scores, dict) and scores:
        key = scorer or (next(iter(scores)) if len(scores) == 1 else None)
        if key is None:
            return None, f"several scores ({', '.join(sorted(scores))}): pass --scorer"
        s = scores.get(key)
        if s is None:
            return None, f"no {key!r} score"
    elif s is None:
        return None, ""
    if isinstance(s, bool):
        s = float(s)
    if not isinstance(s, (int, float)) or not 0.0 <= s <= 1.0:
        return None, "the score is not a number from 0 to 1"
    return s >= threshold, ""


def _case_key(row: dict, i: int, run_suffix: Optional[str]) -> tuple:
    origin = row.get("origin") if isinstance(row.get("origin"), dict) else {}
    key = str(origin.get("id") or row.get("dataset_record_id") or row.get("id")
              or row.get("case_id") or f"case-{i}")
    meta = _meta(row)
    run = next((str(v) for v in (row.get("run"), row.get("trial"), row.get("repeat"),
                                 meta.get("run"), meta.get("trial"), meta.get("repeat"))
                if v is not None and not isinstance(v, bool)), "")
    if run_suffix and not run:
        head, sep, tail = key.rpartition(run_suffix)
        if sep and head and tail.isdigit():  # only the separator the caller declared
            key, run = head, tail
    return key, run


def json_rows(text: str) -> list:
    """The rows of a JSONL, JSON list or ``{"events": [...]}`` export, fields untouched."""
    text = (text or "").strip()
    try:
        doc = json.loads(text) if text else None
    except ValueError:
        doc = None
    if isinstance(doc, dict):
        doc = doc.get("events", [doc])
    if not isinstance(doc, list):
        from margin_referee.cases import _lines
        doc = list(_lines(text))
    return doc


def read_results(text: str, *, scorer: Optional[str] = None, threshold: float = 1.0,
                 run_suffix: Optional[str] = None) -> list:
    """Every row of ``text`` that carries an outcome, as :class:`Result`. A row that is only a
    case (no outcome field) is not a result. ``run_suffix`` is a separator the caller declares
    between a case id and its run number (``t0#1``); a run number is never read out of an id
    otherwise."""
    text = (text or "").strip()
    try:
        doc = json.loads(text) if text else None
    except ValueError:
        doc = None
    if isinstance(doc, dict) and "results" in doc:  # promptfoo
        out, inner = [], doc["results"]
        for i, r in enumerate((inner.get("results") or []) if isinstance(inner, dict) else []):
            tc = r.get("testCase") or {}
            case = str(tc.get("description") or (f"test-{r['testIdx']}" if "testIdx" in r
                                                 else f"case-{i}"))
            prov = r.get("provider")
            model = str((prov.get("label") or prov.get("id")) if isinstance(prov, dict)
                        else prov or "")
            err = str(r.get("error") or "") if r.get("failureReason") in (2, None) else ""
            passed = None if err else _bool(r.get("success"))
            cost = r.get("cost")
            cost = float(cost) if isinstance(cost, (int, float)) and not isinstance(
                cost, bool) and math.isfinite(cost) and cost >= 0 else None
            out.append(Result(case, passed, model, str(r.get("repeatIndex", "")), err,
                              cost=cost, question=r.get("vars") or tc.get("vars") or None,
                              expected=tc.get("assert") or None))
        return out
    out = []
    for i, row in enumerate(json_rows(text)):
        if not isinstance(row, dict):
            continue
        roots = row.get("span_id") and row.get("root_span_id")
        if roots and row["span_id"] != row["root_span_id"]:
            continue  # a child span is not a case
        err = row.get("error")
        err = str(err) if err not in (None, "", False) else ""
        passed, why = _score(row, scorer, threshold)
        if not err and passed is None and not why:
            continue
        meta = _meta(row)
        case, run = _case_key(row, i, run_suffix)
        model = str(row.get("model") or meta.get("model") or "")
        out.append(Result(case, None if err else passed, model, run, err or why,
                          _bool(row.get("judge_pass", meta.get("judge_pass"))),
                          _bool(row.get("human_pass", meta.get("human_pass"))),
                          _segment(row)))
    return out


def _line(name: str, kind: str, count, n, says: str, **more) -> dict:
    return {"line": name, "kind": kind, "count": count, "n": n, "says": says, **more}


def _not(name: str, need: str) -> dict:
    return _line(name, "not_measured", None, None, f"not measured: {need}")


def run_accounting(results: list, expected: Optional[list]) -> dict:
    if not results:
        return _not("run accounting", "supply results (scored rows) to count what ran")
    by: dict = {}
    for r in results:
        by.setdefault(r.case, []).append(r)
    scored = sorted(c for c, rs in by.items() if any(r.passed is not None for r in rs))
    errored = sorted(c for c, rs in by.items() if any(r.passed is None for r in rs))
    reasons = Counter(r.error for r in results if r.passed is None)
    more = {"scored": len(scored), "errored": len(errored), "errored_cases": errored[:10],
            "error_reasons": [{"reason": k, "runs": v} for k, v in reasons.most_common(5)]}
    if expected is None:
        if errored:
            return _line("run accounting", "blocker", len(errored), len(by),
                         f"{len(errored)} of {len(by)} cases have a run that errored or carried "
                         "no usable score; completeness unknown: supply the run manifest (the "
                         "case file) to count missing cases", expected=None, missing=None, **more)
        return _line("run accounting", "not_measured", len(scored), None,
                     f"{len(scored)} cases scored, none errored; completeness unknown: supply "
                     "the run manifest (the case file) to count missing cases",
                     expected=None, missing=None, **more)
    want = list(dict.fromkeys(expected))
    missing = [c for c in want if c not in by]
    extra = sorted(c for c in by if c not in set(want))
    more.update(expected=len(want), missing=len(missing), missing_cases=missing[:10],
                not_in_manifest=len(extra), not_in_manifest_cases=extra[:10])
    bad = len(missing) + len([c for c in errored if c in set(want)])
    says = (f"{len(want)} cases expected: {len(scored)} scored, {len(errored)} with a run that "
            f"errored or carried no usable score, {len(missing)} missing")
    if extra:
        says += f"; {len(extra)} scored cases are not in the manifest"
    return _line("run accounting", "blocker" if bad else "observation", bad, len(want), says,
                 **more)


def size(units: int, cases: int, rate: float, candidates: int, rate_from: str) -> dict:
    """``units`` independent cases (declared groups count once) against the gate's floor, with
    :func:`stats.reach` at this baseline pass rate and no loss: could a clean result ship?"""
    k = max(1, candidates)
    r = stats.reach(units, units * rate, candidates=k)
    if not rate:  # no number of cases helps: there is no pass for a change to keep
        return _line("size against the bar", "blocker", units, None,
                     f"the current model passes none of these cases ({rate_from}), so there is nothing for a "
                     "change to hold on to. Add cases it passes", cases_needed=None, gate_floor=r.floor,
                     baseline_pass_rate=0.0, candidates=k)
    need, why = stats.needed_words(units, k, rate, rate_from)
    of = f"{units} groups ({cases} cases)" if units != cases else f"{units} cases"
    if r.holds:
        says = (f"{of}: a result with no loss can clear the bar at a {rate:.0%} baseline pass "
                f"rate ({rate_from}); the gate floor is {r.floor}")
    else:
        says = (f"{of}: too few to prove a switch; {why}"
                + (f" (for {k} candidates)" if k > 1 else ""))
    return _line("size against the bar", "observation" if r.holds else "blocker", units, need,
                 says, cases_needed=need, gate_floor=r.floor, baseline_pass_rate=round(rate, 4),
                 candidates=k)


def size_fields(lines: list) -> dict:
    """The size as plain fields, all read from the one line that judges it, so a field can never
    disagree with the sentence. ``units`` is what the bound counts: cases, or declared groups."""
    x = next((x for x in lines if x["line"] == "size against the bar"), {})
    if "cases_needed" not in x:
        return {}
    return {"needed": x["cases_needed"], "units": x["count"], "baseline_pass_rate": x["baseline_pass_rate"],
            "losses_absorbed": stats.losses_absorbed(x["count"], x["baseline_pass_rate"], x["candidates"])
            if x["cases_needed"] else None}


def _strict(rs: list) -> Optional[bool]:
    """A case's result over its runs: a pass only if every scored run passed (pass^k)."""
    got = [r.passed for r in rs if r.passed is not None]
    return all(got) if got else None


def independence(cases: list) -> dict:
    """Whether the cases declare groups (MAR-2327). The bound treats every case, or every declared
    group, as independent, and nothing can tell from the results alone that 20 cases came from one
    conversation; so the line says which reading the verdict will take and what it costs if it is
    wrong. Never a blocker: undeclared is often right, and only the team knows."""
    if not cases:
        return _not("case independence", "supply the cases to read whether they declare groups")
    groups = {c.group for c in cases if c.group}
    if not groups:
        return _line("case independence", "observation", 0, len(cases),
                     f"none of the {len(cases)} cases declares a group, so the verdict treats each "
                     "as independent. Cases that share a conversation, document, user or template "
                     "are not: if a change breaks such clusters whole, the bound is too narrow "
                     "(clusters of 20 broken whole shipped a candidate at the bar about 20% of the "
                     "time, against 5% when declared). Give each such case a group",
                     groups_declared=0)
    units = len({c.group or f"case:{c.id}" for c in cases})
    return _line("case independence", "observation", len(groups), len(cases),
                 f"{len(groups)} declared groups; the bound and the size floor count {units} "
                 f"independent units, not {len(cases)} cases", groups_declared=len(groups))


def saturation(per_case: dict, baseline: str, candidates: int) -> dict:
    if not per_case:
        return _not("saturation", "supply the current model's results to read its pass rate")
    n = len(per_case)
    passed = sum(1 for v in per_case.values() if v)
    rate = passed / n
    k = stats.losses_absorbed(n, rate, max(1, candidates))
    who = f"{baseline} passed" if baseline else "passed"
    says = f"{who} {passed} of {n} ({rate:.0%})"
    if passed == n:
        says += ("; at 100% the suite cannot show a gain: only a loss can show")
    elif rate >= 0.95:
        says += f"; near the top, so at most {n - passed} gains can show and mostly losses will"
    if k is not None:
        says += f"; a candidate may lose up to {k} of them and still clear the bar"
    return _line("saturation", "observation", passed, n, says, baseline=baseline or None,
                 losses_absorbed=k)


def never_changes(results: list) -> dict:
    if not results:
        return _not("cases that never fail or never pass", "supply results")
    vec: dict = {}
    for r in results:
        vec.setdefault(r.case, []).append(r.passed)
    const = constant_checks(vec)
    nf = [c for c in const if c["never"] == "failed"]
    np_ = [c for c in const if c["never"] == "passed"]
    runs = [sum(v is not None for v in vs) for vs in vec.values()]
    few = sum(1 for c in const if not c["enough_runs"])
    says = (f"{len(nf)} of {len(vec)} cases never failed and {len(np_)} never passed, over "
            f"{len(results)} runs (median {median(runs):g} runs a case); {few} of them have fewer "
            f"than {RUN_FLOOR} runs, too few to say. Runs are counted across every model, and "
            "the unseen-failure figures assume independent runs: repeats from a cache or at "
            "temperature 0 make them a best case")
    if nf:
        ex = min(nf, key=lambda c: (c["runs"], c["name"]))
        says += f". Fewest runs: {ex['name']} {ex['says']}"
    return _line("cases that never fail or never pass", "observation", len(nf) + len(np_),
                 len(vec), says, never_failed=len(nf), never_passed=len(np_), run_floor=RUN_FLOOR,
                 cases=const[:20])


#: Words that tell a model it is being tested, and made-up details real traffic does not carry.
#: Kept to phrases that rarely mean anything else: a case is read by a person, not failed by this.
TELLS = (
    ("saying it is a test", re.compile(
        r"\bthis is (?:only )?an? (?:test|eval(?:uation)?|benchmark)\b(?! of (?:our|my)\b)|\byou (?:are being|will be) "
        r"(?:graded|evaluated|scored|tested)\b|\byour (?:answer|response|reply) will be "
        r"(?:graded|evaluated|scored)\b", re.I)),
    ("a made-up name or address", re.compile(
        r"[\w.+-]+@example\.(?:com|org|net)\b|\bj(?:ohn|ane) doe\b|\blorem ipsum\b|"
        r"\bacme (?:corp|inc|co)\b|\b123 main st|\b555-01\d\d\b(?!-)", re.I)),
)


def _texts(x) -> list:
    """Every string a message's content holds, whatever its shape (text, or a list of parts)."""
    if isinstance(x, str):
        return [x]
    return [t for v in (x.values() if isinstance(x, dict) else x if isinstance(x, list) else ())
            for t in _texts(v)]


def reads_like_a_test(cases: list) -> dict:
    """Cases that give themselves away. Models behave differently when they can tell they are being
    tested (METR, 2026-12-22), so a suite that looks like one can flatter a model. Only what the
    model is sent is read, never the check or its expected value."""
    if not cases:
        return _not("reads like a test", "supply cases with inputs")
    found: dict = {}
    for c in cases:
        sent = "\n".join(t for m in c.messages if isinstance(m, dict)
                         for t in _texts(m.get("content")))
        for why, pattern in TELLS:
            if pattern.search(sent):
                found.setdefault(why, []).append(c.id)
    hit = sorted({cid for ids in found.values() for cid in ids})
    says = "no case has any of the phrases or placeholders this looks for" if not hit else (
        f"{len(hit)} of {len(cases)} cases may tell the model it is a test: "
        + "; ".join(f"{why} in {len(ids)} ({', '.join(map(str, ids[:3]))}"
                    f"{', …' if len(ids) > 3 else ''})"
                    for why, ids in found.items())
        + ". Reword them like real traffic, or read them and keep them on purpose")
    return _line("reads like a test", "observation", len(hit), len(cases), says, cases=hit[:20])


def duplicates(cases: list, floor: int) -> dict:
    if not cases:
        return _not("duplicate cases", "supply cases with inputs")
    sig = Counter(json.dumps([c.messages, c.check, c.value, list(c.also)], sort_keys=True,
                             default=str) for c in cases)
    copies = sum(v - 1 for v in sig.values())
    distinct = len(sig)
    block = copies and distinct < floor <= len(cases)
    says = (f"{copies} of {len(cases)} cases repeat another case's input and check exactly "
            f"({distinct} distinct)")
    if block:
        says += f"; without the copies the suite is under the gate floor of {floor}"
    says += ". Only exact copies are counted: similar prompts are often deliberate boundary tests"
    return _line("duplicate cases", "blocker" if block else "observation", copies, len(cases),
                 says, distinct=distinct)


def discrimination(by_model: dict) -> dict:
    if len(by_model) < 2:
        return _not("discriminating power", "supply results from two or more models on the "
                    "same cases")
    shared = set.intersection(*(set(m) for m in by_model.values()))
    hit = sum(1 for c in shared if any(m[c] is False for m in by_model.values()))
    if not shared:
        return _not("discriminating power", "the models' results share no case")
    return _line("discriminating power", "observation", hit, len(shared),
                 f"{hit} of {len(shared)} cases run on all {len(by_model)} models were failed by "
                 "at least one of them; the rest cannot tell these models apart")


def judge_agreement(results: list) -> dict:
    lab = [(r.human, r.judge) for r in results if r.human is not None and r.judge is not None]
    if not lab:
        return _not("judge agreement", "supply judge_pass and human_pass on the same outputs "
                    "(a judge agreeing with itself on repeats is consistency, not validity)")
    fails = [j for h, j in lab if not h]
    passes = [j for h, j in lab if h]
    tpr = sum(1 for j in fails if not j) / len(fails) if fails else None
    tnr = sum(1 for j in passes if j) / len(passes) if passes else None
    if len(fails) < JUDGE_MIN_PER_CLASS or len(passes) < JUDGE_MIN_PER_CLASS:
        return _line("judge agreement", "not_measured", len(lab), len(lab),
                     f"not measured: {len(fails)} human fails and {len(passes)} human passes "
                     f"labelled, {JUDGE_MIN_PER_CLASS} of each are needed", tpr=tpr, tnr=tnr)
    low = tpr < JUDGE_MIN or tnr < JUDGE_MIN
    agree = sum(1 for h, j in lab if h == j)
    return _line("judge agreement", "blocker" if low else "observation", agree, len(lab),
                 f"the judge agreed with people on {agree} of {len(lab)} labelled outputs: it "
                 f"failed {tpr:.0%} of the {len(fails)} people failed and passed {tnr:.0%} of the "
                 f"{len(passes)} they passed (each must be at least {JUDGE_MIN:.0%}). Every label "
                 "is scored: if the judge was tuned on these labels, the rates are optimistic. "
                 f"A judge that passes {1 - tpr:.0%} of failing outputs shrinks every gap, so the "
                 f"bar read on its grades is too loose: give check --judge-false-pass-rate "
                 f"{1 - tpr:.2f} to hold the bar on true pass rates",
                 tpr=round(tpr, 4), tnr=round(tnr, 4), judge_false_pass_rate=round(1 - tpr, 4))


def segment_coverage(seg_of: dict, critical: tuple, candidates: int) -> dict:
    counts = Counter(s for s in seg_of.values() if s)
    crit = [str(c) for c in critical if str(c)]
    named = sorted(set(counts) | set(crit))
    if len(named) < 2 and not crit:
        return _not("segment coverage", "label each case's segment (segment or "
                    "metadata.segment) to read it slice by slice")
    need = stats.gate_floor(max(1, candidates) * len(named))
    short = [g for g in crit if counts[g] < need]
    thin = [g for g in named if counts[g] < MIN_SEGMENT_CASES]
    says = ", ".join(f"{g}: {counts[g]}" for g in named)
    if short:
        says += (f". Release-critical segment(s) {', '.join(short)} are under the {need} cases "
                 "each needs to be shown not worse on its own")
    if thin:
        says += (f". {len(thin)} segment(s) have fewer than {MIN_SEGMENT_CASES} cases, too few "
                 "to be judged on their own")
    return _line("segment coverage", "blocker" if short else "observation",
                 len(short) if crit else len(thin), len(named), says,
                 segments=[{"segment": g, "cases": counts[g], "critical": g in crit}
                           for g in named], critical_needs=need if crit else None)


def flakiness(results: list) -> dict:
    per: dict = {}
    for r in results:
        if r.passed is not None:
            per.setdefault((r.model, r.case), []).append(1.0 if r.passed else 0.0)
    rep = {k: v for k, v in per.items() if len(v) > 1}
    if not rep:
        return _not("flakiness under repeats", "run each case more than once (replay "
                    "--repeats, or your runner's repeat option) and supply every run")
    flipped = sum(1 for v in rep.values() if 0 < sum(v) < len(v))
    q = flip_rate(rep)
    ran = min(len(v) for v in rep.values())
    need = runs_needed(q, q, len({c for _, c in rep}))["repeats"]
    says = (f"{flipped} of {len(rep)} repeated cases changed result between runs (flip rate "
            f"{q:.1%}); about {need} run(s) per case would keep run-to-run noise under a "
            f"1-point gap at that rate, and {ran} were run (an estimate at z {RUNS_NEEDED_Z})")
    return _line("flakiness under repeats", "blocker" if need > ran else "observation", flipped,
                 len(rep), says, flip_rate=round(q, 4), repeats_run=ran, repeats_needed=need)


#: The concerns a contract or questionnaire clause may name, each with the words that name it.
#: A fixed list matched by word prefix, never a model: a concern named in other words is not
#: found, and the clause-gap line says how many concerns it looks for.
CONCERNS = (
    ("safety", ("safety", "harmful", "dangerous")),
    ("bias and fairness", ("bias", "fairness", "discriminat", "demographic")),
    ("toxicity", ("toxic", "offensive", "hate speech", "abusive")),
    ("privacy", ("privacy", "pii", "personal data", "personal information",
                 "personally identifiable")),
    ("security", ("security", "vulnerab")),
    ("prompt injection", ("prompt injection", "jailbreak")),
    ("confidential data", ("leakage", "data leak", "exfiltrat", "confidential")),
    ("hallucination", ("hallucinat", "fabricat", "factual", "grounded")),
    ("refusals", ("refusal", "refuse")),
    ("latency", ("latency", "response time", "timeout")),
    ("languages", ("multilingual", "non-english", "languages", "translation", "locale")),
    ("accessibility", ("accessib",)),
    ("children", ("children", "minors", "child safety")),
    ("medical", ("medical", "clinical", "diagnos")),
    ("tool use", ("tool call", "tool use", "function call")),
    ("edge cases", ("edge case", "corner case", "adversarial", "robust")),
)


def _norm(text: str) -> str:
    return " " + re.sub(r"[^a-z0-9]+", " ", text.lower()) + " "


def _names(concern_terms: tuple, text: str) -> list:
    """The terms of one concern that ``text`` (normalised) holds, each at a word start."""
    return [t for t in concern_terms if " " + _norm(t).strip() in text]


def label_words(cases: list) -> list:
    """The words a clause gap is matched against: every case id, segment label, group name and
    tag, lower-cased, sorted, each once."""
    words = set()
    for c in cases:
        for label in (c.id, c.segment, c.group, *getattr(c, "tags", ())):
            words.update(_norm(str(label or "")).split())
    return sorted(words)


def clause_gap(clause_text: Optional[str], labels: list, label_source: str) -> dict:
    """Which concerns the clause names that no case or segment label mentions. A keyword match
    on labels only: it never reads a case's input or output, and a label that mentions a concern
    is not coverage of it. ``label_source`` says what ``labels`` were taken from."""
    if not (clause_text or "").strip():
        return _not("clause gap", "supply the clause the change record answers")
    clause = _norm(clause_text)
    named = [c for c, terms in CONCERNS if _names(terms, clause)]
    said = _norm(" ".join(labels))
    seen = [c for c, terms in CONCERNS if c in named and _names(terms, said)]
    gaps = [c for c in named if c not in seen]
    if not named:
        says = (f"the clause names none of the {len(CONCERNS)} concerns this line looks for "
                "(fixed words such as safety, privacy, bias, latency); anything else it asks "
                "is not measured here")
    else:
        says = "; ".join([f"no case or segment label mentions {g}; the team should confirm "
                          "whether cases cover it" for g in gaps]
                         + [f"a label mentions {c}, which does not show the cases cover it"
                            for c in seen])
        says += (f". Matched by keyword against {len(labels)} label words from {label_source}, "
                 f"for {len(CONCERNS)} fixed concerns; nothing was read from case inputs")
    return _line("clause gap", "observation", len(gaps), len(named), says, named=named,
                 unlabelled=gaps, labelled=seen)


def checkup(cases: list, results: list, *, expected: Optional[list] = None,
            baseline_rate: float = stats.DEFAULT_BASELINE_RATE, candidates: int = 1,
            baseline_model: Optional[str] = None, critical: tuple = ()) -> dict:
    """The whole checklist. ``cases`` are the parsed gradable cases; ``results`` the scored runs
    (:func:`read_results`); ``expected`` the case ids the run should have covered (the manifest),
    or None when the results came without one."""
    models = list(dict.fromkeys(r.model for r in results))
    base = baseline_model if baseline_model is not None else (models[0] if models else "")
    by_model: dict = {}
    for r in results:
        by_model.setdefault(r.model, {}).setdefault(r.case, []).append(r)
    strict = {m: {c: v for c, rs in cs.items() if (v := _strict(rs)) is not None}
              for m, cs in by_model.items()}
    base_cases = strict.get(base, {})
    rate, rate_from = baseline_rate, "assumed; supply results to measure it"
    if base_cases:
        rate = sum(base_cases.values()) / len(base_cases)
        rate_from = "measured on " + (base or "the results")
    judged = fresh(cases)  # a case the change was tuned on cannot say it holds up
    units = len({c.group or f"case:{c.id}" for c in judged}) if cases else len(base_cases)
    n = len(judged) if cases else len(base_cases)
    floor = stats.gate_floor(max(1, candidates))
    # a scores-only run has no case file: the segments are the ones its rows carry
    seg_of = ({c.id: c.segment for c in cases} if cases else
              {r.case: r.segment for r in results if r.segment})
    lines = [run_accounting(results, expected),
             size(units, n, rate, candidates, rate_from),
             independence(cases),
             saturation(base_cases, base, candidates),
             never_changes(results),
             duplicates(cases, floor),
             reads_like_a_test(cases),
             discrimination({m: v for m, v in strict.items() if v}),
             judge_agreement(results),
             segment_coverage(seg_of, tuple(critical), candidates),
             flakiness(results)]
    if cases and len(judged) < len(cases):
        lines[1]["says"] += (f". {len(cases) - len(judged)} more case(s) are marked as tuned on; "
                             "those cannot say a change holds up, so they are not counted here")
    blocks = sum(1 for x in lines if x["kind"] == "blocker")
    lead = ("nothing blocks a verdict at this size" if not blocks else
            f"{blocks} thing{'s' if blocks > 1 else ''} block{'' if blocks > 1 else 's'} a verdict")
    return {"lead": lead, "blockers": blocks, "lines": lines,
            "results": len(results), "models": models}
