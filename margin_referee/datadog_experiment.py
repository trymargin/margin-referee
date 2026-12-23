"""A second opinion on two Datadog Agent Observability offline experiments you already ran: the
baseline and the candidate on the same dataset. Nothing is re-run and nothing is spent. The
verdict is :func:`margin_referee.decide.decide`'s, reached through the same pairing as a Braintrust
check (:func:`experiments.judge`).

An experiment is read from the saved result of ``experiment.run()``. Field names are from
Datadog's own SDKs (read 2026-12-02):

* Python (``ddtrace``, docs "Set Up and Use Agent Observability Offline Experiments"):
  ``results["rows"]``, each with ``idx``, ``input``, ``output``, ``expected_output``,
  ``evaluations[<name>]["value"]`` and ``error["message"]``. Save it with
  ``json.dump(results, f, default=str)``.
* Node.js (``dd-trace`` ``index.d.ts``, ``ExperimentResult``): ``rows`` (the first run) and
  ``runs[].rows``, each with ``index``, ``input``, ``output``, ``expectedOutput``, ``isError``,
  ``errorMessage``, ``evaluations[<name>]`` (the value itself) and ``evaluationErrors[<name>]``.
  Save it with ``JSON.stringify(results)``.

The rules:

* ⛔ A row carries no dataset record id (only Go's SDK exposes one), and an index is only a
  position. So a case is keyed by its ``input`` together with its expected output, never by its
  index: two experiments on different datasets, or on one dataset reordered, cannot pair the
  wrong rows. Rows with the same key are repeats (several runs, or a duplicated record): the case
  passes only if every one passed. A row with no input is left out and counted (``unkeyed``).
* A row passes on a determined value for ``scorer`` at or above ``threshold`` (default 1.0).
  ``true``/``yes`` is 1, ``false``/``no`` is 0, a number is itself. A categorical label or a JSON
  result is not a number, and Margin does not choose which label passes.
* Nothing is guessed. A task error, an evaluator error, or a missing or non-numeric value leaves
  the row UNANSWERED, with its reason. Unanswered is never a fail and never a pass, and it blocks
  a promotion.
* A Datadog evaluator may be code or a model judge, and the result does not say which. Datadog
  records no price on these rows, so no saving is claimed.
"""
from __future__ import annotations

import json
from typing import Optional

from margin_referee import experiments, scoring
from margin_referee.mlflow_eval import value


def parse(text: str) -> list:
    """Every row of every run in a saved ``experiment.run()`` result."""
    text = (text or "").strip()
    if not text:
        return []
    doc = json.loads(text)
    if isinstance(doc, list):
        return [r for r in doc if isinstance(r, dict)]
    if not isinstance(doc, dict):
        raise ValueError("a Datadog experiment result is a JSON object with rows")
    runs = doc.get("runs")
    if isinstance(runs, list) and runs:
        # Node keeps the first run's rows twice (``rows`` is an alias), so read the runs only
        return [r for run in runs if isinstance(run, dict)
                for r in run.get("rows") or [] if isinstance(r, dict)]
    rows = doc.get("rows")
    if not isinstance(rows, list):
        raise ValueError("no rows: save the whole result of experiment.run()")
    return [r for r in rows if isinstance(r, dict)]


def load(path: str) -> list:
    with open(path) as f:
        return parse(f.read())


def _expected(row: dict):
    return row.get("expected_output", row.get("expectedOutput"))


def key(row: dict) -> Optional[str]:
    if row.get("input") in (None, ""):
        return None
    return "input:" + json.dumps([row["input"], _expected(row)], sort_keys=True, default=str)


def _error(row: dict) -> Optional[str]:
    err = row.get("error")
    if isinstance(err, dict) and err.get("message"):
        return str(err["message"])
    if row.get("isError"):
        return str(row.get("errorMessage") or "the task errored")
    return None


def _outcome(row: dict, scorer: str, threshold: float):
    if _error(row):
        return "the task errored"
    evs = row.get("evaluations") if isinstance(row.get("evaluations"), dict) else {}
    if scorer not in evs:
        return f"the row has no '{scorer}' evaluation"
    ev = evs[scorer]
    if isinstance(ev, dict):
        if ev.get("error"):
            return f"the '{scorer}' evaluator errored"
        ev = ev.get("value")
    if (row.get("evaluationErrors") or {}).get(scorer):
        return f"the '{scorer}' evaluator errored"
    v = value(ev)
    if v is None:
        return f"the '{scorer}' value is not a number or true/false"
    return 1.0 if v >= threshold else 0.0


def cases(rows: list, scorer: str, threshold: float) -> tuple:
    per: dict = {}
    unkeyed = 0
    for r in rows:
        k = key(r)
        if k is None:
            unkeyed += 1
            continue
        per.setdefault(k, []).append((_outcome(r, scorer, threshold), None))
    out, reasons = experiments.combine(per)
    return out, reasons, {"rows": len(rows), "unkeyed": unkeyed, "cases": len(per),
                          "repeated": sum(len(v) > 1 for v in per.values())}


def outputs(rows: list) -> list:
    return [(k, r.get("output")) for r in rows if (k := key(r)) and "output" in r]


def compare(baseline: list, candidate: list, *, scorer: str, threshold: float = 1.0,
            candidates: int = 1, critical: tuple = (), stopped: str = "", rules=None,
            judge_false_pass_rate: float = 0.0, max_drop=None, flagged=None, labels=None) -> dict:
    """The verdict on two experiments' rows. ``rules`` are release rules, checked on each row's
    ``output``."""
    b, b_why, b_n = cases(baseline, scorer, threshold)
    c, c_why, c_n = cases(candidate, scorer, threshold)
    fails = None if rules is None else experiments.paired_fails(
        *(experiments.output_fails(outputs(side), rules) for side in (baseline, candidate)),
        rules=rules)
    v = experiments.judge(
        b, c, reasons={"baseline": b_why, "candidate": c_why}, candidates_tried=candidates,
        judge_false_pass_rate=judge_false_pass_rate, max_drop=max_drop, flagged=flagged, labels=labels,
        scored_by=scoring.UNKNOWN,  # a Datadog evaluator may be code or a model judge
        critical=critical, stopped=stopped, rules=rules, rule_fails=fails,
        cost_missing="not_recorded", cost_missing_why="Datadog experiment rows carry no cost")
    v.update(scorer=scorer, threshold=threshold, source="datadog", spend_usd=0.0,
             unscored={"baseline": len(b_why), "candidate": len(c_why)},
             counts={"baseline": b_n, "candidate": c_n})
    return v
