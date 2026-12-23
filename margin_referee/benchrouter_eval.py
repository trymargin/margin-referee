"""The verdict on two models a BenchRouter route already measured: the route's model and a
challenger it would switch to.

    benchrouter evals model <route> <current-model>    --json > base.json
    benchrouter evals model <route> <challenger-model> --json > cand.json
    margin-referee check base.json cand.json --source benchrouter --scorer outcome

BenchRouter makes a model a route's best when it "matches or beats the comparison quality" on
one run of the route's eval (1 to 250 cases), passes the critical cases and costs no more. It
reports no repeats and no interval. This reads the per-case results BenchRouter already stored
and applies the referee's bar, so a switch on a few cases reads "too close to call" rather than
"better". Nothing is re-run and no model is called.

A file is the ``--json`` output of ``benchrouter evals model`` (``detail.latest_eval.results``),
the ``latest_eval`` object alone, or a list of result rows. A row has ``case_id``, ``outcome``
(``pass``, or ``assertion_failure`` for an answer its scorer failed), optional ``critical`` and
``result`` with ``pass``, ``score``, ``error`` and ``cost_usd``. ``--scorer outcome`` reads
``result.pass``, or ``outcome`` when there is none; ``--scorer score`` reads ``result.score``
against ``--threshold``. A row that errored, or says neither pass nor fail, is unanswered: it is
left out of the comparison and counted, never read as a fail. ``cost_usd`` is the model's own
cost for that case, without a judge's.
Rows marked ``critical`` on either side are critical cases.
"""
from __future__ import annotations

import json
from typing import Optional

from margin_referee import experiments, scoring

OUTCOME, SCORE = "outcome", "score"
_FAIL = {"assertion_failure", "fail", "failed", "false"}


def parse(text: str) -> dict:
    doc = json.loads(text)
    model = None
    if isinstance(doc, dict) and "detail" in doc:
        model = doc.get("model")
        detail = doc.get("detail") or {}
        latest = detail.get("latest_eval") or {}
        summary = detail.get("result") or {}
    elif isinstance(doc, dict) and "results" in doc:
        latest, summary = doc, {}
    elif isinstance(doc, list):
        latest, summary = {"results": doc}, {}
    else:
        raise ValueError("expected `benchrouter evals model --json` output, a latest_eval object "
                         "or a list of result rows")
    rows = latest.get("results")
    if not isinstance(rows, list) or not rows:
        raise ValueError("no per-case results (detail.latest_eval.results is empty or missing)")
    return {"model": model, "run": latest.get("model_run_id") or latest.get("id"),
            "metric": latest.get("quality_metric"), "rows": rows,
            "cost_usd": summary.get("actual_cost_usd")}


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return parse(f.read())


def _outcome(row: dict, scorer: str, threshold: float):
    res = row.get("result") or {}
    if res.get("error"):
        return f"the case errored: {str(res['error'])[:80]}"
    if scorer == SCORE:
        s = res.get("score")
        if not isinstance(s, (int, float)) or isinstance(s, bool):
            return "the case has no numeric result.score"
        return 1.0 if s >= threshold else 0.0
    if isinstance(res.get("pass"), bool):
        return float(res["pass"])
    o = str(row.get("outcome") or "").lower()
    if o == "pass":
        return 1.0
    if o in _FAIL:
        return 0.0
    return f"the case's outcome is '{o or 'none'}'"


def _cost(row: dict):
    c = (row.get("result") or {}).get("cost_usd")
    return float(c) if isinstance(c, (int, float)) and not isinstance(c, bool) and c >= 0 else None


def _same_cases(baseline: dict, candidate: dict) -> None:
    """Refuse two versions of one case, in either file: they are two different questions."""
    seen: dict = {}
    for r in baseline["rows"] + candidate["rows"]:
        version = r.get("case_version")
        if version and seen.setdefault(str(r.get("case_id")), version) != version:
            raise ValueError(f"case {r['case_id']} changed between the runs; "
                             "export both models from the same version of the eval")


def cases(side: dict, scorer: str, threshold: float) -> tuple:
    per: dict = {}
    for r in side["rows"]:
        k = r.get("case_id")
        if not k:
            raise ValueError("a result row has no case_id")
        per.setdefault(str(k), []).append((_outcome(r, scorer, threshold), _cost(r)))
    out, reasons = experiments.combine(per)
    crit = {str(r["case_id"]) for r in side["rows"] if r.get("critical")}
    return out, reasons, crit


def compare(baseline: dict, candidate: dict, *, scorer: str, threshold: float = 1.0,
            candidates: int = 1, critical: tuple = (), stopped: str = "", rules=None,
            judge_false_pass_rate: float = 0.0, max_drop=None, flagged=None, labels=None) -> dict:
    if scorer not in (OUTCOME, SCORE):
        raise ValueError(f"--scorer for BenchRouter is '{OUTCOME}' or '{SCORE}', got '{scorer}'")
    if rules:
        raise ValueError("release rules are not checked on BenchRouter results; drop --rules")
    _same_cases(baseline, candidate)
    b, b_why, b_crit = cases(baseline, scorer, threshold)
    c, c_why, c_crit = cases(candidate, scorer, threshold)
    v = experiments.judge(
        b, c, reasons={"baseline": b_why, "candidate": c_why}, candidates_tried=candidates,
        judge_false_pass_rate=judge_false_pass_rate, max_drop=max_drop, flagged=flagged, labels=labels,
        scored_by=scoring.UNKNOWN, critical=critical,
        critical_cases=tuple(sorted(b_crit | c_crit)),
        # the case version is a hash of the case; a row without one cannot be compared
        questions=tuple(experiments.asked((str(r["case_id"]), r.get("case_version"), None)
                                          for r in side["rows"]) for side in (baseline, candidate)),
        stopped=stopped, cost_missing="not_recorded",
        cost_missing_why="some results carry no cost_usd")
    v.update(scorer=scorer, threshold=threshold, source="benchrouter", spend_usd=0.0,
             unscored={"baseline": len(b_why), "candidate": len(c_why)},
             models={"baseline": baseline.get("model"), "candidate": candidate.get("model")},
             runs={"baseline": baseline.get("run"), "candidate": candidate.get("run")},
             run_cost_usd={"baseline": baseline.get("cost_usd"),
                           "candidate": candidate.get("cost_usd")})
    return v


def _demo() -> Optional[None]:
    row = lambda i, ok: {"case_id": f"c{i}", "outcome": "pass" if ok else "fail"}  # noqa: E731
    base = {"rows": [row(i, i % 5 != 0) for i in range(20)]}             # 16 of 20
    cand = {"rows": [row(i, i % 10 != 0) for i in range(20)]}            # 18 of 20
    v = compare(base, cand, scorer=OUTCOME)
    assert v["decision"] == "not_enough_evidence", v["decision"]       # "beats" on 20 cases
