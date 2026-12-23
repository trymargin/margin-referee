"""The verdict on two OpenAI Evals runs you exported before the hosted Evals product shut down
(2026-11-30), or a saved run against the first run you make after moving (MAR-2384).

    margin-referee check before.json after.json --source openai-evals --scorer status

A run is read from OpenAI's API, ``GET /v1/evals/{eval_id}/runs/{run_id}/output_items`` (read
2026-12-05 from the API reference). Save one run per file: the list response (``data`` plus
``has_more``/``last_id``), a list of pages, a list of items, or JSON lines of items. Each item is
an ``eval.run.output_item`` with ``status``, ``datasource_item``, ``results`` (``name``, ``type``,
``score``, ``passed``) and ``sample`` (``output``, ``model``, ``usage``, ``error``).

The rules:

* ⛔ A case is keyed by its ``datasource_item`` CONTENT, never by ``datasource_item_id`` or item
  id: an id is a row number in one data source, and two runs over edited files would pair the
  wrong rows. Rows with the same key are repeats: the case passes only if every one passed. A row
  with no ``datasource_item`` is left out and counted (``unkeyed``).
* One file is one run. A file holding items from two ``run_id`` values is refused.
* ``--scorer status`` reads the item's own ``status`` (``pass`` / ``fail``). Any other name reads
  that testing criterion's result: an exact name, or the one result whose name starts with it
  followed by ``-`` (OpenAI appends an id, ``String check-a2486074-…``).
* Nothing is guessed. A sample with an ``error``, a status other than pass or fail, a missing or
  ambiguous result, or a result with neither ``passed`` nor a number leaves the case UNANSWERED.
* A ``string_check`` or ``text_similarity`` result is a code check; a ``label_model`` or
  ``score_model`` result is a model judge, and the verdict then asks for that judge's measured
  TPR and TNR (MAR-2383). The items carry tokens, not prices, so no saving is claimed.
"""
from __future__ import annotations

import json
from typing import Optional

from margin_referee import experiments, scoring
from margin_referee.mlflow_eval import value

STATUS = "status"


def parse(text: str) -> list:
    text = (text or "").strip()
    if not text:
        return []
    try:
        doc = json.loads(text)
    except json.JSONDecodeError:
        doc = [json.loads(line) for line in text.splitlines() if line.strip()]
    pages = doc if isinstance(doc, list) else [doc]
    items: list = []
    for p in pages:
        if isinstance(p, dict) and isinstance(p.get("data"), list):
            items += [i for i in p["data"] if isinstance(i, dict)]
        elif isinstance(p, dict) and p.get("object") == "eval.run.output_item":
            items.append(p)
        else:
            raise ValueError("not OpenAI Evals output items: save the response of "
                             "GET /v1/evals/{eval_id}/runs/{run_id}/output_items")
    runs = {i.get("run_id") for i in items}
    if len(runs) > 1:
        raise ValueError(f"one file is one run; this one holds {len(runs)}: "
                         + ", ".join(sorted(str(r) for r in runs)))
    return items


def load(path: str) -> list:
    with open(path) as f:
        return parse(f.read())


def key(item: dict) -> Optional[str]:
    src = item.get("datasource_item")
    if src in (None, "", {}):
        return None
    return "item:" + json.dumps(src, sort_keys=True, default=str)


def _result(item: dict, scorer: str):
    results = [r for r in item.get("results") or [] if isinstance(r, dict)]
    exact = [r for r in results if r.get("name") == scorer]
    found = exact or [r for r in results if str(r.get("name") or "").startswith(scorer + "-")]
    if len(found) != 1:
        return None, (f"no '{scorer}' result" if not found
                      else f"{len(found)} results match '{scorer}'")
    return found[0], ""


def _outcome(item: dict, scorer: str, threshold: float):
    if (item.get("sample") or {}).get("error"):
        return "the sample errored"
    if scorer == STATUS:
        status = str(item.get("status") or "").lower()
        return {"pass": 1.0, "fail": 0.0}.get(status, f"the item's status is '{status or 'none'}'")
    r, why = _result(item, scorer)
    if r is None:
        return f"the item has {why}"
    if isinstance(r.get("passed"), bool):
        return 1.0 if r["passed"] else 0.0
    v = value(r.get("score"))
    if v is None:
        return f"the '{scorer}' result has neither passed nor a number"
    return 1.0 if v >= threshold else 0.0


def graded_by(items: list, scorer: str) -> str:
    """What graded these scores, from the result ``type``s; unknown when they do not say."""
    if scorer == STATUS:
        types = {str(r.get("type") or "") for i in items for r in i.get("results") or []
                 if isinstance(r, dict)}
    else:
        types = {str((_result(i, scorer)[0] or {}).get("type") or "") for i in items}
    types.discard("")
    if not types:
        return scoring.UNKNOWN
    return scoring.MODEL_JUDGE if any("model" in t for t in types) else scoring.CODE_CHECK


def cases(items: list, scorer: str, threshold: float) -> tuple:
    per: dict = {}
    unkeyed = 0
    for i in items:
        k = key(i)
        if k is None:
            unkeyed += 1
            continue
        per.setdefault(k, []).append((_outcome(i, scorer, threshold), None))
    out, reasons = experiments.combine(per)
    return out, reasons, {"rows": len(items), "unkeyed": unkeyed, "cases": len(per),
                          "repeated": sum(len(v) > 1 for v in per.values())}


def _text(item: dict) -> str:
    out = (item.get("sample") or {}).get("output") or []
    return "\n".join(str(m.get("content") or "") for m in out if isinstance(m, dict))


def outputs(items: list) -> list:
    return [(k, _text(i)) for i in items if (k := key(i)) and (i.get("sample") or {}).get("output")]


def compare(baseline: list, candidate: list, *, scorer: str, threshold: float = 1.0,
            candidates: int = 1, critical: tuple = (), stopped: str = "", rules=None,
            judge_false_pass_rate: float = 0.0, max_drop=None, flagged=None, labels=None) -> dict:
    """The verdict on two runs' output items. ``rules`` are checked on each sample's output."""
    b, b_why, b_n = cases(baseline, scorer, threshold)
    c, c_why, c_n = cases(candidate, scorer, threshold)
    fails = None if rules is None else experiments.paired_fails(
        *(experiments.output_fails(outputs(side), rules) for side in (baseline, candidate)),
        rules=rules)
    by = {graded_by(baseline, scorer), graded_by(candidate, scorer)}
    scored_by = (scoring.MODEL_JUDGE if scoring.MODEL_JUDGE in by else
                 scoring.CODE_CHECK if by == {scoring.CODE_CHECK} else scoring.UNKNOWN)
    v = experiments.judge(
        b, c, reasons={"baseline": b_why, "candidate": c_why}, candidates_tried=candidates,
        judge_false_pass_rate=judge_false_pass_rate, max_drop=max_drop, flagged=flagged, labels=labels, scored_by=scored_by,
        critical=critical, stopped=stopped, rules=rules, rule_fails=fails,
        cost_missing="not_recorded",
        cost_missing_why="OpenAI Evals output items carry tokens, not prices")
    v.update(scorer=scorer, threshold=threshold, source="openai-evals", spend_usd=0.0,
             unscored={"baseline": len(b_why), "candidate": len(c_why)},
             counts={"baseline": b_n, "candidate": c_n})
    return v
