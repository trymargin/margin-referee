"""A second opinion on two LangSmith experiments you already ran and scored: the baseline and a
candidate (a prompt before and after an Engine fix, a base model and its SmithTune fine-tune).
Nothing is re-run and nothing is spent. The verdict is :func:`margin_referee.decide.decide`'s,
reached through the same pairing as a Braintrust check (:func:`experiments.judge`).

An experiment is read as LangSmith stores it. Field names are from LangSmith's published OpenAPI
document, https://api.smith.langchain.com/openapi.json (read 2026-11-27), and the API reference
at https://docs.langchain.com/langsmith/ :

* An experiment is a tracing project ("session") linked to a dataset.
  ``GET /api/v2/sessions?id=<uuid>`` or ``?name=<name>`` -> ``{"items": [Session],
  "next_cursor"}``; a Session carries ``id``, ``name``, ``start_time``, ``reference_dataset_id``.
* One run of one dataset example is a ROOT run carrying ``reference_example_id``.
  ``POST /api/v2/runs/query`` with ``project_ids``, ``is_root``, ``min_start_time``, ``selects``,
  ``page_size``, ``cursor`` -> ``{"items": [run], "next_cursor"}``. (``/api/v1/runs/query``, marked
  deprecated in that document, answers ``{"runs": [run], "cursors": {"next"}}``; a file exported
  from either parses here.) Run fields read: ``id``, ``reference_example_id``, ``error``,
  ``status``, ``total_cost``, ``start_time``, ``metadata`` (v1: ``extra.metadata``). The v2
  ``selects`` names are the document's ``query.RunSelectField`` enum (read 2026-12-25), and a v2
  run carries ``start_time`` and ``metadata`` only when they are selected. ⛔ ``inputs`` and ``outputs``
  are never selected, so no prompt or answer text is requested.
* A score is a feedback row. ``GET /api/v1/feedback?session=<id>&key=<key>`` (``limit`` at most
  100, ``offset``) -> ``[{"id", "run_id", "key", "score", "value"}]``.
* A dataset split lives on the example, not the run: ``GET /api/v1/examples?dataset=<id>`` with
  ``select=id&select=metadata&select=modified_at&exclude_default_fields=true`` -> ``[{"id",
  "modified_at", "metadata": {"dataset_split": [...]}}]``.

The rules:

* Cases are paired across the two experiments by ``reference_example_id``. A root run with none is
  not a dataset case: it is left out and counted (``unlinked``).
* A run passes only on a determined score for ``key``: a boolean ``score``, or a numeric ``score``
  at or above ``threshold`` (default 1.0, so a 0/1 score passes at 1). Several feedback rows with
  that key on one run must all pass.
* Nothing is guessed. A run with no such feedback, a feedback row with no numeric score (a
  category label only), a run that errored and a run that did not finish are UNANSWERED, each
  with its reason. Unanswered is never a fail and never a pass, and it blocks a promotion.
* Repeats (several runs per example): the case passes only if every repeat passed. One determined
  fail fails it; otherwise one unanswered repeat leaves it unanswered.
* Cost is the runs' recorded ``total_cost``, summed over a case's repeats. A run with no
  ``total_cost``, or one of zero, has no recorded cost (a model LangSmith has no price for, a
  fine-tune for one, is not free), and then no saving is claimed.
* A case whose ``inputs`` (the run's), or whose example's ``outputs`` (the reference answer),
  differ between the two exports is unanswered: the question changed. A connected read asks for
  neither. It reads each dataset as of its own experiment's start, and an example edited between
  the two starts (``modified_at``) is unanswered: the edit may be to metadata only, but nobody
  could tell, and exporting both runs with their inputs and examples settles it.
* Segment: the run's ``metadata.segment`` (else ``metadata.category``), else the example's dataset
  split when it has exactly one.

ponytail: never run against a live key. What that leaves unconfirmed is listed in the README
("Judging a LangSmith Engine fix or a SmithTune model"). Export to a file if the API differs.
"""
from __future__ import annotations

import datetime
import json
import math
import os
import re
import urllib.parse
import urllib.request
from typing import Any, Callable, Optional

from margin_referee import experiments, scoring

API = "https://api.smith.langchain.com"
PAGE = 100  # the most GET /api/v1/feedback and /api/v1/examples return per page
_UUID = re.compile(r"[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
# START_TIME dates the runs on a change record (R6 round 1 item 7); without it a connected read
# returned runs with no timestamp, so the record could only say no run date was taken
_RUN_SELECTS = ["ID", "REFERENCE_EXAMPLE_ID", "ERROR", "STATUS", "TOTAL_COST", "METADATA",
                "START_TIME", "IS_ROOT", "APP_PATH"]


def ui_host(api_base: str) -> str:
    """The LangSmith app a run's ``app_path`` is relative to, from the API base it was read from:
    ``api.smith.langchain.com`` -> ``smith.langchain.com`` (``eu.api.`` -> ``eu.``), as the
    official SDK maps it; a self-hosted base keeps its host and drops a trailing ``/api``."""
    parts = urllib.parse.urlsplit(api_base.strip())
    host = parts.netloc
    host = host.replace("api.smith.langchain.com", "smith.langchain.com", 1)
    path = parts.path.rstrip("/")
    path = path[:-4] if path.endswith("/api") else path
    return f"{parts.scheme or 'https'}://{host}{path}"


def case_links(data: dict, cases_named, ui: Optional[str]) -> dict:
    """``{case: url}`` for the named cases whose root run carries LangSmith's own ``app_path``
    (MAR-2354). Nothing is built for a run without one, and nothing at all without ``ui``."""
    if not ui:
        return {}
    want, out = set(cases_named), {}
    for run in data.get("runs") or []:
        ex, path = run.get("reference_example_id"), run.get("app_path")
        key = f"example:{ex}" if isinstance(ex, str) and ex else None
        if key in want and key not in out and isinstance(path, str) and path.startswith("/"):
            out[key] = ui.rstrip("/") + path
    return out


_UNFINISHED = ("pending", "interrupted", "cancelled")


def parse(text: str) -> dict:
    """``{"runs", "feedback", "examples"}`` from an exported file: one JSON object with those
    keys (``items`` is read as ``runs``), or a JSON array or JSONL of rows, where a row with
    ``key`` and ``run_id`` is feedback and any other row is a run."""
    text = (text or "").strip()
    if not text:
        return {"runs": [], "feedback": [], "examples": []}
    try:
        data = json.loads(text)
    except ValueError:
        data = [json.loads(line) for line in text.splitlines() if line.strip()]

    def rows(x: Any) -> list:
        return [r for r in x if isinstance(r, dict)] if isinstance(x, list) else []
    if isinstance(data, dict):
        return {"runs": rows(data.get("runs") or data.get("items")),
                "feedback": rows(data.get("feedback")), "examples": rows(data.get("examples"))}
    fb = [r for r in rows(data) if "key" in r and "run_id" in r]
    return {"runs": [r for r in rows(data) if not ("key" in r and "run_id" in r)],
            "feedback": fb, "examples": []}


def _http(base: str, api_key: str) -> Callable[[str, str, dict], Any]:
    def get(method: str, path: str, payload: dict) -> Any:
        headers = {"X-Api-Key": api_key, "Accept": "application/json",
                   "User-Agent": "margin-referee"}
        url, body = base.rstrip("/") + path, None
        if method == "GET":
            url += "?" + urllib.parse.urlencode(payload, doseq=True)
        else:
            body = json.dumps(payload).encode()
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.load(r)
    return get


def fetch(experiment: str, get: Callable[[str, str, dict], Any],
          max_pages: Optional[int] = None, ui: Optional[str] = None) -> dict:
    """One experiment's root runs, its feedback and its dataset's example splits, paged to the
    end. ``get(method, path, payload)`` is the transport: ``payload`` is the query string of a
    GET and the JSON body of a POST. ``truncated`` is True when ``max_pages`` stopped the read.
    ``ValueError`` when no experiment has that id or name."""
    experiment = experiment.strip()
    q = {"id": [experiment]} if _UUID.fullmatch(experiment) else {"name": experiment}
    found = get("GET", "/api/v2/sessions", {**q, "page_size": 2})
    items = [s for s in (found.get("items") if isinstance(found, dict) else None) or []
             if isinstance(s, dict) and isinstance(s.get("id"), str)]
    if not items:
        raise ValueError(f"no LangSmith experiment has the id or name {experiment!r}")
    session = items[0]
    out: dict = {"runs": [], "feedback": [], "examples": [], "truncated": False,
                 "experiment": {"id": session["id"], "name": session.get("name"),
                                "start_time": session.get("start_time")},
                 **({"ui": ui} if ui else {})}
    pages = 0

    def room() -> bool:
        nonlocal pages
        if max_pages is not None and pages >= max_pages:
            out["truncated"] = True
            return False
        pages += 1
        return True

    cursor = None
    while room():
        # min_start_time defaults to one day ago, which would hide an older experiment's runs
        body = {"project_ids": [session["id"]], "is_root": True, "selects": _RUN_SELECTS,
                "include_subtree_usage": True, "page_size": PAGE,
                "min_start_time": session.get("start_time") or "1970-01-01T00:00:00Z"}
        page = get("POST", "/api/v2/runs/query", {**body, **({"cursor": cursor} if cursor else {})})
        page = page if isinstance(page, dict) else {}
        runs = page.get("items") or []
        out["runs"].extend(r for r in runs if isinstance(r, dict))
        cursor = page.get("next_cursor")
        if not runs or not cursor:
            break

    def offset_paged(path: str, params: dict, into: list) -> None:
        offset = 0
        while room():
            rows = get("GET", path, {**params, "limit": PAGE, "offset": offset})
            rows = rows if isinstance(rows, list) else []
            into.extend(r for r in rows if isinstance(r, dict))
            if len(rows) < PAGE:
                return
            offset += PAGE
    offset_paged("/api/v1/feedback", {"session": session["id"]}, out["feedback"])
    if session.get("reference_dataset_id"):
        offset_paged("/api/v1/examples", {"dataset": session["reference_dataset_id"],
                                          **({"as_of": session["start_time"]}
                                             if session.get("start_time") else {}),
                                          "select": ["id", "metadata", "modified_at"],
                                          "exclude_default_fields": "true"}, out["examples"])
    return out


def _meta(run: dict) -> dict:
    if isinstance(run.get("metadata"), dict):
        return run["metadata"]
    extra = run.get("extra") if isinstance(run.get("extra"), dict) else {}
    return extra["metadata"] if isinstance(extra.get("metadata"), dict) else {}


def _is_root(run: dict) -> bool:
    if isinstance(run.get("is_root"), bool):
        return run["is_root"]
    return not run.get("parent_run_id") and not run.get("parent_run_ids")


def _score(fb: dict) -> Optional[float]:
    """A feedback row's determined score, or None (a category label or a comment is not one)."""
    s = fb.get("score")
    if isinstance(s, bool):
        return float(s)
    return float(s) if isinstance(s, (int, float)) and math.isfinite(s) else None


def _cost(run: dict) -> Optional[float]:
    """The run's recorded ``total_cost`` (a number, or v1's decimal string), or None. Zero is
    not a recorded cost: an unpriced model must not read as a free one."""
    c = run.get("total_cost")
    if isinstance(c, bool):
        return None
    try:
        c = float(c)
    except (TypeError, ValueError):
        return None
    return c if math.isfinite(c) and c > 0 else None


def _outcome(run: dict, scores: list, key: str, threshold: float):
    """1.0 or 0.0 for a run with a determined score; else the reason it is unanswered."""
    status = str(run.get("status") or "").lower()
    if run.get("error") or status == "error":
        return "the run errored"
    if status in _UNFINISHED:
        return f"the run did not finish ({status})"
    if not scores:
        return f"the run has no '{key}' feedback"
    if None in scores:
        return f"the run's '{key}' feedback has no numeric score"
    return 1.0 if min(scores) >= threshold else 0.0


def cases(data: dict, key: str, threshold: float) -> tuple[dict, dict, dict]:
    """``({case: (passed 0/1, cost or None)}, {case: why it is unanswered}, counts)`` for one
    experiment. A case is one dataset example; its repeats are judged together."""
    scores: dict = {}
    for fb in data.get("feedback") or []:
        if fb.get("key") == key and isinstance(fb.get("run_id"), str):
            scores.setdefault(fb["run_id"], []).append(_score(fb))
    per: dict = {}
    counts = {"runs": 0, "unlinked": 0, "repeated": 0}
    for run in data.get("runs") or []:
        if not _is_root(run):
            continue
        counts["runs"] += 1
        ex = run.get("reference_example_id")
        if not isinstance(ex, str) or not ex:
            counts["unlinked"] += 1
            continue
        per.setdefault(f"example:{ex}", []).append(
            (_outcome(run, scores.get(run.get("id"), []), key, threshold), _cost(run)))
    out, reasons = experiments.combine(per)
    counts["repeated"] = sum(len(r) > 1 for r in per.values())
    counts["costed"] = sum(1 for _, c in out.values() if c is not None)
    return out, reasons, counts


def _critical(e: dict) -> str:
    """``"critical"`` when the run's metadata marks it ``"critical": true`` (MAR-1778)."""
    return "critical" if e["metadata"].get("critical") is True else ""


def _tuned(e: dict) -> str:
    return "tuned" if e["metadata"].get("tuned") is True else ""


def _labels(data: dict, of: Callable[[dict], str], splits: bool = False) -> dict:
    split = {}
    if splits:
        for ex in data.get("examples") or []:
            s = (ex.get("metadata") or {}).get("dataset_split") \
                if isinstance(ex.get("metadata"), dict) else None
            if isinstance(ex.get("id"), str) and isinstance(s, list) and len(s) == 1 \
                    and isinstance(s[0], str) and s[0].strip():
                split[ex["id"]] = s[0].strip()[:64]
    out = {}
    for run in data.get("runs") or []:
        ex = run.get("reference_example_id")
        if _is_root(run) and isinstance(ex, str) and ex:
            label = of({"metadata": _meta(run)}) or split.get(ex, "")
            if label:
                out[f"example:{ex}"] = label
    return out


def run_outputs(data: dict) -> list:
    """``(case key, output)`` for each root run of a dataset example that carries ``outputs``.
    A connected read never selects ``outputs``, so only an export that includes them has any; a
    single-field ``outputs`` object is read as that field's value."""
    out = []
    for run in data.get("runs") or []:
        ex, got = run.get("reference_example_id"), run.get("outputs")
        if _is_root(run) and isinstance(ex, str) and ex and "outputs" in run:
            if isinstance(got, dict) and len(got) == 1:
                got = next(iter(got.values()))
            out.append((f"example:{ex}", got))
    return out


EDITED = ("the dataset example was edited between the runs, and this read does not show whether "
          "the question changed: export both runs with their inputs and examples")


def _asked(baseline: dict, candidate: dict) -> tuple:
    """:func:`experiments.asked` per side. The reference answers are on the examples, so they are
    compared only when both exports carry them."""
    refs = [{ex["id"]: ex["outputs"] for ex in d.get("examples") or []
             if isinstance(ex.get("id"), str) and ex.get("outputs") is not None}
            for d in (baseline, candidate)]
    return tuple(experiments.asked(
        (f"example:{ex}", run.get("inputs"), ref.get(ex) if all(refs) else None)
        for run in d.get("runs") or []
        if _is_root(run) and isinstance(ex := run.get("reference_example_id"), str) and ex)
        for d, ref in zip((baseline, candidate), refs))


def _when(x) -> Optional[datetime.datetime]:
    try:
        t = datetime.datetime.fromisoformat(str(x).replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=datetime.timezone.utc)


def edited_since(baseline: dict, candidate: dict) -> Optional[set]:
    """The case keys both experiments ran whose example was edited after the earlier one started.
    None when the read does not say."""
    starts = [_when((d.get("experiment") or {}).get("start_time")) for d in (baseline, candidate)]
    at: dict = {}
    for ex in [*(baseline.get("examples") or []), *(candidate.get("examples") or [])]:
        if isinstance(ex.get("id"), str) and (t := _when(ex.get("modified_at"))):
            at[ex["id"]] = max(t, at.get(ex["id"], t))
    if None in starts or not at:
        return None
    ran = [{r.get("reference_example_id") for r in d.get("runs") or []}
           for d in (baseline, candidate)]
    return {f"example:{ex}" for ex in ran[0] & ran[1] & at.keys() if at[ex] > min(starts)}


def compare(baseline: dict, candidate: dict, *, key: str, threshold: float = 1.0,
            candidates: int = 1, critical: tuple = (), stopped: str = "",
            rules=None, judge_false_pass_rate: float = 0.0,
            max_drop=None, flagged=None, labels=None) -> dict:
    """The verdict on two experiments (each ``{"runs", "feedback", "examples"}``). ``rules`` are
    release rules, checked on each root run's ``outputs`` when the export carries them."""
    b, b_why, b_n = cases(baseline, key, threshold)
    c, c_why, c_n = cases(candidate, key, threshold)
    asked = _asked(baseline, candidate)
    edited = edited_since(baseline, candidate)
    for k in edited or ():
        if any(not side.get(k, ((), ()))[i] for side in asked for i in (0, 1)):
            for out, why in ((b, b_why), (c, c_why)):
                out.pop(k, None)
                why[k] = EDITED
    nothing = not b_n["costed"] or not c_n["costed"]
    fails = None if rules is None else experiments.paired_fails(
        *(experiments.output_fails(run_outputs(side), rules) for side in (baseline, candidate)),
        rules=rules)
    v = experiments.judge(
        b, c, reasons={"baseline": b_why, "candidate": c_why},
        candidates_tried=candidates, critical=critical, stopped=stopped,
        rules=rules, rule_fails=fails, judge_false_pass_rate=judge_false_pass_rate,
        # a LangSmith key may be a code evaluator or a model grader; the export does not say
        scored_by=scoring.UNKNOWN,
        max_drop=max_drop, flagged=flagged, labels=labels, questions=asked,
        cost_missing="not_recorded" if nothing else "unknown",
        cost_missing_why=("the runs carry no total_cost" if nothing
                          else "some runs carry no total_cost"),
        seg_of={**_labels(baseline, experiments.segment_of, True),
                **_labels(candidate, experiments.segment_of, True)},
        group_of={**_labels(baseline, experiments.group_of),
                  **_labels(candidate, experiments.group_of)},
        # MAR-1778: a run whose metadata says ``"critical": true``
        critical_cases=tuple(sorted({*_labels(baseline, _critical),
                                     *_labels(candidate, _critical)})),
        tuned_on=tuple(sorted({*_labels(baseline, _tuned), *_labels(candidate, _tuned)})))
    if edited is not None:
        v["questions"]["edited_since_the_earlier_run"] = len(edited)
    links = case_links(candidate, v.get("worse_cases") or [], candidate.get("ui"))
    if links:  # MAR-2354: each worse case opens on its candidate run in LangSmith
        v["case_links"] = links
    v.update(scorer=key, threshold=threshold, source="langsmith", spend_usd=0.0,
             unscored={"baseline": len(b_why), "candidate": len(c_why)},
             counts={"baseline": b_n, "candidate": c_n})
    return v


def load(source: str, api_key: Optional[str] = None) -> dict:
    """A file path, or ``ls:<experiment id or name>`` read with ``LANGSMITH_API_KEY`` from
    ``LANGSMITH_ENDPOINT`` (default ``https://api.smith.langchain.com``)."""
    if source.startswith("ls:"):
        api_key = api_key or os.environ.get("LANGSMITH_API_KEY", "")
        if not api_key:
            raise SystemExit("set LANGSMITH_API_KEY (a read-only key) to read "
                             "ls:<experiment id or name>")
        try:
            base = os.environ.get("LANGSMITH_ENDPOINT") or API
            return fetch(source[3:], _http(base, api_key), ui=ui_host(base))
        except ValueError as exc:
            raise SystemExit(str(exc))
    with open(source) as f:
        return parse(f.read())


def _demo() -> None:
    def exp(passed, cost):
        runs = [{"id": f"run{i}", "reference_example_id": f"ex{i}", "status": "success",
                 "total_cost": cost} for i in range(len(passed))]
        return {"runs": runs, "feedback": [{"run_id": f"run{i}", "key": "correct", "score": p}
                                           for i, p in enumerate(passed) if p is not None]}
    base = exp([1] * 120, 0.01)
    assert compare(base, exp([1] * 120, 0.002), key="correct")["promoted"]
    v = compare(base, exp([0, 0] + [1] * 118, 0.002), key="correct")
    assert v["lost"] == 2 and not v["promoted"], v
    v = compare(base, exp([None] + [1] * 119, 0.002), key="correct")  # no score: never a fail
    assert v["unanswered"] == 1 and v["lost"] == 0 and not v["promoted"], v
    v = compare(base, exp([1] * 120, None), key="correct")
    assert not v["promoted"] and v["cost"] == "not_recorded", v


if __name__ == "__main__":
    _demo()
