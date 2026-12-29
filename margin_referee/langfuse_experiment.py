"""A second opinion on two Langfuse experiments you already ran on the same dataset: the baseline
and the candidate (a model, a prompt, or a skill version against no skill). Nothing is re-run and
nothing is spent. The verdict is :func:`margin_referee.decide.decide`'s, reached through the same
pairing as a Braintrust check (:func:`experiments.judge`).

``lf:<experiment name>`` reads it live with the project's API keys (below); otherwise an
experiment is read from Langfuse's public API, ``GET /api/public/experiment-items`` with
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

import base64
import http.client
import json
import os
import re
import urllib.parse
import urllib.request
from typing import Any, Callable, Optional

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
    ids = sorted({str(i["experimentId"]) for i in items if i.get("experimentId")})
    if len(ids) > 1:  # a name is not an experiment: two runs can share one (MAR-2444)
        raise ValueError(f"these items come from {len(ids)} experiments ({', '.join(ids[:5])}"
                         f"{', …' if len(ids) > 5 else ''}) that share a name; save each one's "
                         "items to its own file (experimentId=<id>) and check the files")
    names = {i.get("experimentName") for i in items}
    if len(names) > 1:
        raise ValueError(f"one file is one experiment; this one holds {len(names)}: "
                         + ", ".join(sorted(str(n) for n in names)))
    return items


#: Langfuse Cloud, the address read when ``LANGFUSE_HOST`` is unset.
CLOUD = "https://cloud.langfuse.com"
#: ``fromStartTime`` is required by the API; the epoch drops no item, however old. No later
#: start is offered: a start inside a run would judge part of it, silently.
EPOCH = "1970-01-01T00:00:00Z"
#: Items per page (the API's maximum) and pages per experiment. A read that would need more
#: pages is refused, never judged on part of the experiment.
PAGE, MAX_PAGES = 100, 2000
_FIELDS = "core,io,scores,itemMetadata"
#: ``lf:<name>`` reads, kept for this process: one check reads each side several times (a
#: second judge, other bars), and every read must see the same items.
_LIVE: dict = {}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """urllib would send the Authorization header on to a redirect's target, another host
    included; a redirect is refused instead (it surfaces as an HTTP error)."""
    def redirect_request(self, *a, **kw):
        return None


def _http(host: str, public_key: str, secret_key: str) -> Callable[[str, dict], Any]:
    auth = base64.b64encode(f"{public_key}:{secret_key}".encode()).decode()
    opener = urllib.request.build_opener(_NoRedirect)

    def get(path: str, params: dict) -> Any:
        q = urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
        req = urllib.request.Request(f"{host}{path}" + (f"?{q}" if q else ""), headers={
            "Authorization": f"Basic {auth}", "Accept": "application/json",
            "User-Agent": "margin-referee"})
        with opener.open(req, timeout=60) as r:
            return json.load(r)
    return get


def fetch(name: str, get: Callable[[str, dict], Any], max_pages: int = MAX_PAGES) -> list:
    """Every item of the experiment named ``name``, cursor-paged to the end through
    ``get(path, params)``. ``ValueError`` for a name the API would split, an experiment with no
    items, or one longer than ``max_pages`` pages: part of an experiment is never judged."""
    name = name.strip()
    if not name:
        raise ValueError("lf: needs an experiment name, like lf:my-experiment")
    if "," in name:
        raise ValueError(f"lf:{name}: Langfuse reads a comma in experimentName as a list of "
                         "names, so this experiment cannot be asked for by name; save its "
                         "items to a file instead")
    items: list = []
    cursor = None
    for _ in range(max_pages):
        page = get("/api/public/experiment-items", {
            "experimentName": name, "fields": _FIELDS, "fromStartTime": EPOCH,
            "limit": PAGE, "cursor": cursor})
        if not isinstance(page, dict) or not isinstance(page.get("data"), list):
            raise ValueError(f"lf:{name}: Langfuse did not answer with experiment items")
        items += [i for i in page["data"] if isinstance(i, dict)]
        cursor = (page.get("meta") or {}).get("cursor")
        if not cursor:
            break
    else:
        raise ValueError(f"lf:{name}: more than {max_pages * PAGE} items; part of an "
                         "experiment is not judged. Save its items to a file instead")
    if not items:
        raise ValueError(f"lf:{name}: no experiment items with that name")
    return parse(json.dumps(items))


def project_of(get: Callable[[str, dict], Any], host: str) -> str:
    """The project address the key belongs to, or "" when the key is not project-scoped."""
    try:
        data = (get("/api/public/projects", {}) or {}).get("data") or []
    except (OSError, ValueError, AttributeError, http.client.HTTPException):
        return ""  # an organization key, or no clean answer: no links, the same verdict
    pid = data[0].get("id") if len(data) == 1 and isinstance(data[0], dict) else None
    url = f"{host}/project/{pid}" if isinstance(pid, str) and pid else ""
    return url if url and _PROJECT.fullmatch(url) else ""  # an id links cannot carry: none


def live_project(source: str) -> str:
    """The project address an ``lf:`` read found, or ""."""
    return (_LIVE.get(source) or ({}, ""))[1]


def load(path: str, get=None) -> list:
    """A saved file, or ``lf:<experiment name>`` read with ``LANGFUSE_PUBLIC_KEY`` and
    ``LANGFUSE_SECRET_KEY`` from ``LANGFUSE_HOST`` (default Langfuse Cloud). ``get`` is the
    transport (tests)."""
    if not path.startswith("lf:"):
        with open(path) as f:
            return parse(f.read())
    if path not in _LIVE:
        host = (os.environ.get("LANGFUSE_HOST") or os.environ.get("LANGFUSE_BASE_URL")
                or CLOUD).strip().rstrip("/")
        if get is None:
            pk, sk = (os.environ.get(k, "").strip()
                      for k in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"))
            if not (pk and sk):
                raise SystemExit("set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY (a project's "
                                 "API keys) to read lf:<experiment name>")
            get = _http(host, pk, sk)
        try:
            _LIVE[path] = (fetch(path[3:], get), project_of(get, host))
        except (OSError, http.client.HTTPException) as exc:  # a cut-off body too: never exit 1
            raise ValueError(f"{path}: Langfuse could not be read at {host}: {exc!r}")
    return _LIVE[path][0]


def _structured(v):
    """Langfuse returns an object input as a JSON string (``"{\\"message\\": ...}"``, measured on a
    self-hosted Langfuse v4, 2026-12-24), so a case id printed as double-escaped JSON. An object or
    list written as a string reads as itself; any other string stays as it was. Two strings that parse
to the same value (``'{"a":1}'`` and ``'{ "a": 1 }'``) are then one case."""
    if isinstance(v, str) and v[:1] in "{[":
        try:
            got = json.loads(v)
        except (ValueError, RecursionError):  # a string nested past the parser's depth stays text
            return v
        return got if isinstance(got, (dict, list)) else v
    return v


def key(item: dict) -> Optional[str]:
    if item.get("input") in (None, ""):
        return None
    return "input:" + json.dumps([_structured(item["input"]), _structured(item.get("expectedOutput"))],
                                 sort_keys=True, default=str)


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
    """Langfuse keeps metadata values as strings: a dataset item created with ``{"critical": True}``
    comes back from ``/api/public/experiment-items`` as ``{"critical": "true"}`` (measured on a
    self-hosted Langfuse v4, 2026-12-24). Reading only ``True`` dropped every critical segment."""
    return _marked(e, "critical")


def _marked(e: dict, name: str) -> bool:
    m = e["metadata"]
    return isinstance(m, dict) and (m.get(name) is True or m.get(name) == "true")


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
        tuned_on=tuple(sorted(_labels([*baseline, *candidate], lambda e: _marked(e, "tuned")))),
        cost_missing="not_recorded", cost_missing_why="Langfuse experiment items carry no cost")
    links = project and case_links(candidate, v.get("worse_cases") or [], project, scorer,
                                   threshold)
    if links:
        v["case_links"] = links
    v.update(scorer=scorer, threshold=threshold, source="langfuse", spend_usd=0.0,
             unscored={"baseline": len(b_why), "candidate": len(c_why)},
             counts={"baseline": b_n, "candidate": c_n})
    return v


def read_live(baseline: str, candidate: str, source: str) -> str:
    """``lf:<experiment name>`` on either side: read each live from Langfuse once, before
    anything is judged, so every later read of a side sees the same items (MAR-2444). Returns
    the source to judge with: ``langfuse`` when either side is ``lf:``, else ``source``."""
    live = [x for x in (baseline, candidate) if x.startswith("lf:")]
    if not live:
        return source
    if source not in ("braintrust", "langfuse"):  # braintrust is check's default
        raise SystemExit(f"lf: reads a Langfuse experiment: drop --source {source}")
    try:
        for x in live:
            load(x)
    except ValueError as exc:
        raise SystemExit(f"langfuse: {exc}")
    return "langfuse"
