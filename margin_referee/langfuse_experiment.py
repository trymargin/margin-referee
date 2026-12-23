"""A second opinion on two Langfuse experiments you already ran on the same dataset: the baseline
and the candidate (a model, a prompt, or a skill version against no skill). Nothing is re-run and
nothing is spent. The verdict is :func:`margin_referee.decide.decide`'s, reached through the same
pairing as a Braintrust check (:func:`experiments.judge`).

An experiment is read from Langfuse's public API, ``GET /api/public/experiment-items`` with
``fields=core,io,scores,itemMetadata`` (read from the published OpenAPI spec, 2026-12-03). Save one experiment
per file: the ``data`` items of every page, a list of pages, or a JSON-lines file of items::

    GET /api/public/experiment-items?experimentName=<name>&fields=core,io,scores,itemMetadata
        &fromStartTime=<ISO date>&limit=100   (follow meta.cursor until it is empty)

Each item has ``experimentName``, ``traceId``, ``level``, ``input``, ``expectedOutput``,
``output`` and ``scores`` (v3 scores: ``name``, ``dataType``, ``value``).

The rules:

* ⛔ A case is keyed by its ``input`` together with its expected output, never by item or trace
  id: the spec does not say an experiment item id is shared across two runs, and a key built from
  the content cannot pair the wrong rows. Rows with the same key are repeats: the case passes
  only if every one passed. A row with no input is left out and counted (``unkeyed``).
* One file is one experiment. A file holding items from two experiment names is refused.
* A row passes on a determined value for ``scorer`` at or above ``threshold`` (default 1.0).
  A boolean is 1 or 0, a number is itself, ``true``/``yes`` is 1. A categorical label is not a
  number, and Margin does not choose which label passes.
* Nothing is guessed. An ``ERROR``-level item, a missing or non-numeric score, or two scores of
  that name that disagree (an item score and a trace score, say) leave the row UNANSWERED, with
  its reason. Unanswered is never a fail and never a pass, and it blocks a promotion.
* A case's ``segment`` (or ``category``), ``group`` and ``critical: true`` are read from the dataset
  item's metadata, else from the item's own. The export carries them only when ``fields`` also
  names ``itemMetadata`` (or ``metadata``); without them there are no segments.
* A Langfuse score may come from code, a model judge or a person, and the item does not say
  which. These items carry no cost, so no saving is claimed.
"""
from __future__ import annotations

import json
import re
import urllib.parse
from typing import Optional

from margin_referee import experiments, scoring
from margin_referee.mlflow_eval import value


def parse(text: str) -> list:
    """Every experiment item in a saved API response (one page, a list of pages, a list of
    items, or JSON lines)."""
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
        elif isinstance(p, dict) and "experimentName" in p:
            items.append(p)
        else:
            raise ValueError("not Langfuse experiment items: save the data of "
                             "GET /api/public/experiment-items")
    names = {i.get("experimentName") for i in items}
    if len(names) > 1:
        raise ValueError(f"one file is one experiment; this one holds {len(names)}: "
                         + ", ".join(sorted(str(n) for n in names)))
    return items


def load(path: str) -> list:
    with open(path) as f:
        return parse(f.read())


def key(item: dict) -> Optional[str]:
    if item.get("input") in (None, ""):
        return None
    return "input:" + json.dumps([item["input"], item.get("expectedOutput")], sort_keys=True,
                                 default=str)


def _outcome(item: dict, scorer: str, threshold: float):
    if str(item.get("level") or "").upper() == "ERROR":
        return "the item errored"
    found = [s for s in item.get("scores") or [] if isinstance(s, dict) and s.get("name") == scorer]
    if not found:
        return f"the item has no '{scorer}' score"
    if any(str(s.get("dataType") or "").upper() in ("CATEGORICAL", "TEXT") for s in found):
        return f"the '{scorer}' score is a label, not a number or true/false"
    vals = [value(s.get("value")) for s in found]
    if any(v is None for v in vals):
        return f"the '{scorer}' score is not a number or true/false"
    passes = {v >= threshold for v in vals}
    if len(passes) > 1:
        return f"the item's '{scorer}' scores disagree"
    return 1.0 if passes.pop() else 0.0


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


def _labels(items: list, read) -> dict:
    """``{case: label}``, ``read`` off the dataset item's metadata first, then the run's own."""
    out = {}
    for i in items:
        got = (read({"metadata": i.get("experimentItemMetadata")})
               or read({"metadata": i.get("metadata")}))
        if got and (k := key(i)):
            out[k] = got
    return out


def _critical(e: dict) -> bool:
    return isinstance(e["metadata"], dict) and e["metadata"].get("critical") is True


def outputs(items: list) -> list:
    return [(k, i.get("output")) for i in items if (k := key(i)) and "output" in i]


_PROJECT = re.compile(r"(https?://[^\s/?#@]+(?:/[^\s?#]+)?/project/[A-Za-z0-9_-]+)(?:[/?#]\S*)?")


def project_url(url: str) -> str:
    """The project's base address from any page inside it, as copied from the browser."""
    got = _PROJECT.fullmatch((url or "").strip())
    if got is None:
        raise ValueError(f"not a Langfuse project address: {url!r}. Copy one from your browser, "
                         "like https://cloud.langfuse.com/project/<id>")
    return got[1]


def case_links(items: list, cases_named, project: str, scorer: str, threshold: float) -> dict:
    """``{case: trace address}`` for the named cases (MAR-2354), on Langfuse's documented form
    ``<project>/traces/<traceId>``. A repeated case links to the first of its runs that failed,
    never to one that errored or passed."""
    want, out = set(cases_named), {}
    for i in items:
        k, trace = key(i), i.get("traceId")
        if (k in want and k not in out and isinstance(trace, str) and trace
                and _outcome(i, scorer, threshold) == 0.0):
            out[k] = f"{project}/traces/{urllib.parse.quote(trace, safe='')}"
    return out


def compare(baseline: list, candidate: list, *, scorer: str, threshold: float = 1.0,
            candidates: int = 1, critical: tuple = (), stopped: str = "", rules=None,
            judge_false_pass_rate: float = 0.0, max_drop=None, flagged=None, labels=None,
            project: str = "") -> dict:
    """The verdict on two experiments' items. ``rules`` are release rules, checked on each
    item's ``output``. ``project`` is the Langfuse project's address: the items carry a trace id
    but not the project, so without it no case is linked."""
    project = project_url(project) if project else ""
    b, b_why, b_n = cases(baseline, scorer, threshold)
    c, c_why, c_n = cases(candidate, scorer, threshold)
    fails = None if rules is None else experiments.paired_fails(
        *(experiments.output_fails(outputs(side), rules) for side in (baseline, candidate)),
        rules=rules)
    v = experiments.judge(
        b, c, reasons={"baseline": b_why, "candidate": c_why}, candidates_tried=candidates,
        judge_false_pass_rate=judge_false_pass_rate, max_drop=max_drop, flagged=flagged, labels=labels,
        scored_by=scoring.UNKNOWN,  # a Langfuse score may be code, a judge or a person
        critical=critical, stopped=stopped, rules=rules, rule_fails=fails,
        seg_of=_labels([*baseline, *candidate], experiments.segment_of),
        group_of=_labels([*baseline, *candidate], experiments.group_of),
        critical_cases=tuple(sorted(_labels([*baseline, *candidate], _critical))),
        cost_missing="not_recorded", cost_missing_why="Langfuse experiment items carry no cost")
    links = project and case_links(candidate, v.get("worse_cases") or [], project, scorer,
                                   threshold)
    if links:
        v["case_links"] = links
    v.update(scorer=scorer, threshold=threshold, source="langfuse", spend_usd=0.0,
             unscored={"baseline": len(b_why), "candidate": len(c_why)},
             counts={"baseline": b_n, "candidate": c_n})
    return v
