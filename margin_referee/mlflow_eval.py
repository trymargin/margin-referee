"""A second opinion on two MLflow evaluation runs you already scored: the baseline and the
candidate on the same rows. Nothing is re-run and nothing is spent. The verdict is
:func:`margin_referee.decide.decide`'s, reached through the same pairing as a Braintrust check
(:func:`experiments.judge`).

A run is read from a file export of its per-row results. Field names are from ``mlflow`` 3.18.0's
own source (read 2026-11-28):

* ``mlflow.genai.evaluate``: ``EvaluationResult.result_df`` (``mlflow/genai/utils/trace_utils.py``,
  ``construct_eval_result_df``) has one row per trace: ``trace_id``, a ``<scorer>/value`` column
  per scorer (with ``<scorer>/rationale`` and ``<scorer>/error_message`` when present), then the
  trace columns ``request``, ``response``, ``state``, ``tags``, ``assessments``. The same trace
  columns come from ``mlflow.search_traces(run_id=...)``. An ``assessments`` entry is
  ``{"assessment_name", "feedback": {"value", "error"}, "valid"}``. Export either with
  ``df.to_json("run.json", orient="records")`` (or ``orient="split"``).
* ``mlflow.evaluate`` (classic): the ``eval_results_table.json`` artifact it logs
  (``mlflow/models/evaluation/default_evaluator.py``), pandas ``split`` JSON
  (``{"columns", "data"}``) with a ``<metric>/score`` column per metric and the dataset's own
  columns (``inputs`` among them).

The rules:

* Rows are paired the way ``mlflow.genai.compare_evaluations`` pairs them: by the trace's eval
  request id (tag ``mlflow.eval.requestId``), else by the row's inputs (``inputs``, else
  ``request``). A row with neither is left out and counted (``unkeyed``). Two rows of one run with
  the same key are repeats: the case passes only if every one passed.
* A row passes on a determined score for ``scorer`` at or above ``threshold`` (default 1.0). It is
  read from the ``<scorer>/value`` or ``<scorer>/score`` column, else from the row's assessments of
  that name (several must all pass). ``yes``/``true`` is 1, ``no``/``false`` is 0, a boolean or a
  number is itself.
* Nothing is guessed. A row with no such score, a non-numeric one, a scorer error, or a trace in
  state ``ERROR`` is UNANSWERED, with its reason. Unanswered is never a fail and never a pass, and
  it blocks a promotion.
* MLflow records tokens, not prices, so no saving is claimed.
"""
from __future__ import annotations

import json
import math
from typing import Optional

from margin_referee import experiments, scoring

REQUEST_ID = "mlflow.eval.requestId"
_WORDS = {"yes": 1.0, "true": 1.0, "no": 0.0, "false": 0.0}


def parse(text: str) -> list:
    """Rows from an export: pandas ``split`` JSON, a JSON array of records, or JSONL."""
    text = (text or "").strip()
    if not text:
        return []
    try:
        doc = json.loads(text)
    except ValueError:
        doc = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(doc, dict) and isinstance(doc.get("columns"), list) \
            and isinstance(doc.get("data"), list):
        cols = doc["columns"]
        return [dict(zip(cols, r)) for r in doc["data"] if isinstance(r, list)]
    if isinstance(doc, dict):
        doc = doc.get("rows", doc.get("data", [doc]))
    if not isinstance(doc, list):
        raise ValueError("an MLflow export is a table of rows")
    return [r for r in doc if isinstance(r, dict)]


def load(path: str) -> list:
    with open(path) as f:
        return parse(f.read())


def _json(v):
    """A cell that pandas wrote as a JSON string, decoded; anything else as it is."""
    if isinstance(v, str) and v[:1] in "{[":
        try:
            return json.loads(v)
        except ValueError:
            return v
    return v


def key(row: dict) -> Optional[str]:
    tags = _json(row.get("tags"))
    rid = tags.get(REQUEST_ID) if isinstance(tags, dict) else None
    if isinstance(rid, str) and rid:
        return f"request:{rid}"
    for col in ("inputs", "request"):
        if row.get(col) not in (None, ""):
            return "input:" + json.dumps(_json(row[col]), sort_keys=True, default=str)
    return None


def _expectation(x):
    """An expectation's value: ``{"value": ...}``, or for a list or an object
    ``{"serialized_value": {"value": "<JSON>"}}``. Any other shape is compared as it stands."""
    held = x.get("serialized_value") if isinstance(x, dict) else None
    if isinstance(held, dict) and "value" in held:
        return _json(held["value"])
    return x["value"] if isinstance(x, dict) and x.get("value") is not None else x


def expected(row: dict):
    """What the row expected: ``genai.evaluate`` keeps expectations as assessments, and
    ``mlflow.evaluate`` as a column. None when it records none."""
    found = _json(row.get("assessments"))
    named: dict = {}
    for a in found if isinstance(found, list) else []:
        # an expectation another one overrode stays in the trace with ``valid`` false; the
        # scorer read below skips it the same way, and only the live one was asked
        if isinstance(a, dict) and a.get("expectation") is not None \
                and a.get("valid") is not False:
            named.setdefault(str(a.get("assessment_name") or a.get("name")), []).append(
                _expectation(a["expectation"]))
    # two live expectations under one name are both part of the question, not the last one
    # (sorted, since MLflow does not promise an order across runs)
    out = {k: v[0] if len(v) == 1 else sorted(v, key=lambda x: json.dumps(
        x, sort_keys=True, default=str)) for k, v in named.items()}
    out.update({c: _json(row[c]) for c in ("expectations", "ground_truth", "targets", "target",
                                           "expected_response")
                if row.get(c) not in (None, "")})
    return out or None


def value(v) -> Optional[float]:
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)):
        return float(v) if math.isfinite(v) else None
    if isinstance(v, str):
        w = v.strip().lower()
        if w in _WORDS:
            return _WORDS[w]
        try:
            f = float(w)
        except ValueError:
            return None
        return f if math.isfinite(f) else None
    return None


def _outcome(row: dict, scorer: str, threshold: float):
    if str(row.get("state") or "").upper() == "ERROR":
        return "the trace errored"
    if row.get(f"{scorer}/error_message"):
        return f"the '{scorer}' scorer errored"
    found = [row[c] for c in (f"{scorer}/value", f"{scorer}/score") if row.get(c) is not None]
    if not found:
        for a in _json(row.get("assessments")) or []:
            if not isinstance(a, dict):
                continue
            fb = a.get("feedback")
            if a.get("assessment_name") != scorer or not isinstance(fb, dict) \
                    or a.get("valid") is False:
                continue
            if fb.get("error"):
                return f"the '{scorer}' scorer errored"
            found.append(fb.get("value"))
    if not found:
        return f"the row has no '{scorer}' score"
    vals = [value(v) for v in found]
    if None in vals:
        return f"the '{scorer}' score is not a number or yes/no"
    return 1.0 if min(vals) >= threshold else 0.0


def per_row(rows: list, scorer: str, threshold: float) -> tuple:
    """``({case: [(outcome, None), ...]}, unkeyed rows)``: one entry per row of the case."""
    out: dict = {}
    unkeyed = 0
    for r in rows:
        k = key(r)
        if k is None:
            unkeyed += 1
            continue
        out.setdefault(k, []).append((_outcome(r, scorer, threshold), None))
    return out, unkeyed


def cases(rows: list, scorer: str, threshold: float) -> tuple:
    per, unkeyed = per_row(rows, scorer, threshold)
    out, reasons = experiments.combine(per)
    return out, reasons, {"rows": len(rows), "unkeyed": unkeyed, "cases": len(per),
                          "repeated": sum(len(v) > 1 for v in per.values())}


def _labels(rows: list, of) -> dict:
    return {k: of({"metadata": r}) for r in rows if (k := key(r)) and of({"metadata": r})}


def outputs(rows: list) -> list:
    return [(k, _json(r.get("response", r.get("outputs")))) for r in rows
            if (k := key(r)) and ("response" in r or "outputs" in r)]


def compare(baseline: list, candidate: list, *, scorer: str, threshold: float = 1.0,
            candidates: int = 1, critical: tuple = (), stopped: str = "", rules=None,
            judge_false_pass_rate: float = 0.0,
            max_drop=None, flagged=None, labels=None) -> dict:
    """The verdict on two runs' rows. ``rules`` are release rules, checked on each row's
    ``response`` (or ``outputs``)."""
    b, b_why, b_n = cases(baseline, scorer, threshold)
    c, c_why, c_n = cases(candidate, scorer, threshold)
    fails = None if rules is None else experiments.paired_fails(
        *(experiments.output_fails(outputs(side), rules) for side in (baseline, candidate)),
        rules=rules)
    v = experiments.judge(
        b, c, reasons={"baseline": b_why, "candidate": c_why}, candidates_tried=candidates,
        judge_false_pass_rate=judge_false_pass_rate, max_drop=max_drop, flagged=flagged, labels=labels,
        # an MLflow scorer may be code or a model grader; the export does not say
        scored_by=scoring.UNKNOWN,
        critical=critical, stopped=stopped, rules=rules, rule_fails=fails,
        questions=tuple(experiments.asked(
            (k, _json(r.get("inputs", r.get("request"))), expected(r))
            for r in rows if (k := key(r))) for rows in (baseline, candidate)),
        cost_missing="not_recorded", cost_missing_why="MLflow rows carry no cost",
        seg_of={**_labels(baseline, experiments.segment_of),
                **_labels(candidate, experiments.segment_of)},
        group_of={**_labels(baseline, experiments.group_of),
                  **_labels(candidate, experiments.group_of)})
    v.update(scorer=scorer, threshold=threshold, source="mlflow", spend_usd=0.0,
             unscored={"baseline": len(b_why), "candidate": len(c_why)},
             counts={"baseline": b_n, "candidate": c_n})
    return v
