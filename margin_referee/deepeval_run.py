"""A second opinion on two DeepEval test runs you already scored: the baseline and the candidate
on the same test cases. Nothing is re-run and nothing is spent. The verdict is
:func:`margin_referee.decide.decide`'s, reached through the same pairing as a Braintrust check
(:func:`experiments.judge`).

Field names are from ``deepeval`` 4.3.6's own source (read 2026-11-29):

* A saved test run is ``TestRun.model_dump(by_alias=True, exclude_none=True)``
  (``deepeval/test_run/test_run.py``). ``deepeval test run`` and ``evaluate()`` write it to
  ``test_run_<timestamp>.json`` in ``DisplayConfig(results_folder=...)`` or
  ``DEEPEVAL_RESULTS_FOLDER``, and to ``.deepeval/.latest_run_full.json``;
  ``.deepeval/.latest_test_run.json`` holds the same object under ``testRunData``.
  Its ``testCases`` are ``LLMApiTestCase`` (``deepeval/test_run/api.py``): ``name``, ``input``,
  ``actualOutput``, ``success``, ``tokenCost``, ``metadata`` and ``metricsData``, a list of
  ``MetricData`` (``deepeval/tracing/api.py``): ``name``, ``threshold``, ``success``, ``score``,
  ``reason``, ``error``.
* ``evaluate()``'s own return, ``EvaluationResult.test_results`` (``deepeval/evaluate/types.py``),
  dumped as JSON: the same fields in snake_case (``metrics_data``, ``actual_output``).

The rules:

* A case passes on DeepEval's own ``success`` for the metric named by ``--scorer``, or on every
  metric when no scorer is named. DeepEval sets ``success`` against the metric's own threshold.
* Nothing is guessed. A metric that errored (``error`` set), that recorded no ``success``, or that
  was skipped (DeepEval leaves a skipped metric out of ``metricsData``) leaves the case UNANSWERED,
  with its reason. A determined fail on any required metric is a fail.
* Cases pair by ``input`` when every input is unique in both runs, else by test case ``name``.
  When neither is unique the run is refused: two cases with one id cannot be paired.
* A metric no case in a run carries is refused by name, never read as all-unanswered.
* The cost per case is ``tokenCost`` (the cost of the call under test, when the run recorded
  it). ``evaluationCost`` is what the judge cost and is never read as the system's cost.
"""
from __future__ import annotations

import json
import math
import pathlib
from typing import Optional

from margin_referee import experiments, scoring


def _get(d: dict, camel: str, snake: str):
    return d[camel] if camel in d else d.get(snake)


def parse(text: str, name: str = "the file") -> list:
    """The LLM test cases of a saved test run, a ``.latest_test_run.json`` wrapper, or a dumped
    ``EvaluationResult``."""
    try:
        doc = json.loads(text)
    except ValueError as exc:
        raise ValueError(f"{name} is not JSON: {exc}")
    if isinstance(doc, dict) and isinstance(doc.get("testRunData"), dict):
        doc = doc["testRunData"]
    if isinstance(doc, dict):
        rows = doc.get("testCases", doc.get("test_cases", doc.get("test_results")))
        if not rows and doc.get("conversationalTestCases"):
            # ponytail: conversational runs pair by turns, not by input; add when one is asked for
            raise ValueError(f"{name} holds conversational test cases only; check reads "
                             "single-turn LLM test cases")
    else:
        rows = doc
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{name} holds no DeepEval test cases (expected a saved test run: "
                         "test_run_*.json or .deepeval/.latest_test_run.json)")
    cases = [r for r in rows if isinstance(r, dict)]
    if not cases:
        raise ValueError(f"{name} holds no test case objects (every entry in testCases is "
                         "something other than a case)")
    return cases


def load(path: str) -> list:
    return parse(pathlib.Path(path).read_text(), path)


def metrics(case: dict, name: str) -> dict:
    """``{metric name: MetricData}`` for one case; a name twice in one case is refused."""
    out: dict = {}
    for m in _get(case, "metricsData", "metrics_data") or []:
        if not isinstance(m, dict) or not m.get("name"):
            continue
        if not isinstance(m["name"], str):
            raise ValueError(f"{name}: test case {case.get('name')!r} has a metric whose name "
                             f"is not text ({m['name']!r})")
        if m["name"] in out:
            raise ValueError(f"{name}: test case {case.get('name')!r} carries metric "
                             f"{m['name']!r} twice, so its result is ambiguous: give each "
                             "metric its own name")
        out[m["name"]] = m
    return out


def outcome(ms: dict, required: list):
    """1.0, 0.0, or why the case is unanswered."""
    if not ms:
        return "no metric ran on this case"
    whys = []
    for r in required:
        m = ms.get(r)
        if m is None:
            whys.append(f"the '{r}' metric was skipped on this case")
        elif m.get("error"):
            whys.append(f"the '{r}' metric errored: {str(m['error'])[:120]}")
        elif not isinstance(m.get("success"), bool):
            whys.append(f"the '{r}' metric recorded no success")
        elif m["success"] is False:
            return 0.0
    return whys[0] if whys else 1.0


def _cost(case: dict):
    c = _get(case, "tokenCost", "token_cost")
    ok = isinstance(c, (int, float)) and not isinstance(c, bool) and math.isfinite(c) and c >= 0
    return float(c) if ok else None


def _dup(rows: list, field: str):
    """The first repeated (or empty) ``field`` value in one run, else None."""
    seen: set = set()
    for c in rows:
        v = c.get(field)
        k = json.dumps(v, sort_keys=True, default=str)
        if v in (None, "") or k in seen:
            return str(v)
        seen.add(k)
    return None


def _key_field(sides: list) -> str:
    """``input`` when every input is unique in both runs, else ``name``; else refused."""
    for field in ("input", "name"):
        if all(_dup(rows, field) is None for rows, _ in sides):
            return field
    rows, name = next((r, n) for r, n in sides if _dup(r, "name") is not None)
    raise ValueError(f"{name} has two test cases named {_dup(rows, 'name')!r} and their inputs "
                     "repeat too, so cases cannot be paired: give each test case its own name")


def _key(case: dict, field: str) -> str:
    v = case.get(field)
    return v if isinstance(v, str) else json.dumps(v, sort_keys=True, default=str)


def compare(baseline: list, candidate: list, *, scorer: Optional[str] = None,
            candidates: int = 1, critical: tuple = (), rules=None,
            judge_false_pass_rate: float = 0.0, max_drop=None, flagged=None, labels=None) -> dict:
    """The verdict on two DeepEval runs' test cases. ``rules`` are release rules, checked on
    each case's ``actualOutput``."""
    sides = [(baseline, "the baseline run"), (candidate, "the candidate run")]
    field = _key_field(sides)
    per = [{_key(c, field): metrics(c, n) for c in rows} for rows, n in sides]
    names = [sorted({m for ms in p.values() for m in ms}) for p in per]
    if scorer is not None:
        for (_, n), have in zip(sides, names):
            if scorer not in have:
                raise ValueError(f"{n} has no metric named {scorer!r}; its metrics are: "
                                 + (", ".join(have) or "none"))
        required = [scorer]
    else:
        for (_, n), have, other in ((sides[0], names[0], names[1]),
                                    (sides[1], names[1], names[0])):
            only = [m for m in have if m not in other]
            if only:
                raise ValueError(f"metric {only[0]!r} is in {n} only, so the two runs were not "
                                 "scored the same way: name one metric with --scorer")
        required = names[0]
    got, why = [], []
    for (rows, _), p in zip(sides, per):
        cases, reasons = {}, {}
        for c in rows:
            k = _key(c, field)
            o = outcome(p[k], required)
            if isinstance(o, str):
                reasons[k] = o
            else:
                cases[k] = (o, _cost(c))
        got.append(cases)
        why.append(reasons)
    fails = None if rules is None else experiments.paired_fails(
        *(experiments.output_fails(((_key(c, field), _get(c, "actualOutput", "actual_output"))
                                    for c in rows), rules) for rows, _ in sides), rules=rules)
    priced = any(_cost(c) is not None for rows, _ in sides for c in rows)
    segs = [{_key(c, field): experiments.segment_of(c) for c in rows
               if experiments.segment_of(c)} for rows, _ in sides]
    groups = [{_key(c, field): experiments.group_of(c) for c in rows
               if experiments.group_of(c)} for rows, _ in sides]
    v = experiments.judge(
        got[0], got[1], reasons={"baseline": why[0], "candidate": why[1]},
        candidates_tried=candidates, critical=critical, rules=rules, rule_fails=fails,
        judge_false_pass_rate=judge_false_pass_rate, max_drop=max_drop, flagged=flagged, labels=labels,
        questions=tuple(experiments.asked(
            (_key(c, field), c.get("input"), _get(c, "expectedOutput", "expected_output"))
            for c in rows) for rows, _ in sides),
        cost_missing="unknown" if priced else "not_recorded",
        cost_missing_why=("some test cases carry no tokenCost" if priced
                          else "the test cases carry no tokenCost"),
        seg_of={**segs[0], **segs[1]}, group_of={**groups[0], **groups[1]},
        # every DeepEval metric is model-evaluated: this source cannot score with a
        # bare code check, so say so rather than claim grading was free (item 7)
        scored_by=scoring.MODEL_JUDGE)
    v.update(source="deepeval", spend_usd=0.0, scorer=scorer, metrics=required,
             paired_by=field, unscored={"baseline": len(why[0]), "candidate": len(why[1])})
    return v
