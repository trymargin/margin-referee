"""Read an eval export into cases, and grade an answer with the case's own checks.

Copied verbatim from Margin's hosted product (src/margin/dataset_replay.py); a test in the
product repo fails if the two ever differ.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Callable, Iterable, Optional

from margin_referee import stats

#: A free-text expected answer longer than this is a judgement, not a label: never compared exactly.
LABEL_MAX_CHARS = 80
CHECKS = ("equals", "icontains", "contains", "regex", "is-json", "json-field", "json-match",
          "tool-call", "not-contains", "not-icontains", "not-regex", "not-tool-call",
          "no-tool-call")
#: A case carries at most this many tool definitions: they are sent with every call.
MAX_TOOLS = 64


@dataclass(frozen=True)
class Case:
    id: str
    messages: list
    check: str
    value: str = ""
    #: The production call's structured-output request, replayed as it was (OpenAI shape).
    response_format: Optional[dict] = None
    #: The production call's own output limit, when the export carries one.
    max_tokens: Optional[int] = None
    #: Further ``(check, value)`` pairs the case must also pass (a promptfoo case's other asserts).
    also: tuple = ()
    #: The slice of traffic the case belongs to (``segment``, or ``metadata.segment`` /
    #: ``metadata.category``), so a change that ties overall but loses one slice is caught.
    segment: str = ""
    #: The case's share of real traffic (a share or a count; ``weight`` or ``metadata.weight``).
    #: It weights the report only: the decision stays on the unweighted paired test.
    weight: Optional[float] = None
    #: The tool definitions the production call offered (OpenAI function tools), sent as they
    #: were. A replay's ``candidate_tools`` replaces them for the candidate side only.
    tools: Optional[list] = None
    #: The production call's ``tool_choice``, sent only together with tools.
    tool_choice: Optional[object] = None
    #: The cluster the case belongs to (``group`` or ``metadata.group``): cases from one
    #: conversation, document or user are not independent, so the bound is taken over groups
    #: (MAR-2317). Only ever what the file declares; never read out of the case id.
    group: str = ""
    #: The case's labels (``tags`` or ``metadata.tags``: a list, or one comma-separated string).
    #: Read only to match a clause's named concerns against labels (``checkup.clause_gap``).
    tags: tuple = ()
    #: The team marked this case critical (``"critical": true`` or ``metadata.critical``,
    #: MAR-1778): a candidate that fails it where the baseline passed is refused whatever its
    #: pass rate. Only the literal ``true`` counts; a severity is never inferred.
    critical: bool = False
    #: The change was tuned on this case (``"tuned": true`` or ``metadata.tuned``): it is run and
    #: reported, and only the other cases can say holds up (``decide.Evidence.tuned_on``).
    tuned: bool = False


@dataclass
class Parsed:
    cases: list = field(default_factory=list)
    #: ``(case id, why it cannot be graded here)`` for every case left out.
    ungraded: list = field(default_factory=list)


def _messages(x) -> Optional[list]:
    """The OpenAI chat messages a dataset row means, or None when it names none."""
    if isinstance(x, list) and x and all(isinstance(m, dict) and "role" in m for m in x):
        return x
    if isinstance(x, str) and x.strip():
        try:
            return _messages(json.loads(x))
        except ValueError:
            return [{"role": "user", "content": x}]
    if isinstance(x, dict):
        for k in ("messages", "input", "question", "prompt", "query"):
            if k in x and (m := _messages(x[k])) is not None:
                return m
    return None


def _label(expected) -> Optional[str]:
    """A dataset's expected answer, when it is short enough to be a label rather than prose."""
    if isinstance(expected, dict):
        vals = [v for v in expected.values() if isinstance(v, (str, int, float, bool))]
        expected = vals[0] if len(vals) == 1 else None
    if isinstance(expected, (int, float, bool)):
        expected = str(expected)
    if isinstance(expected, str) and 0 < len(expected.strip()) <= LABEL_MAX_CHARS:
        return expected.strip()
    return None


def tool_list(x) -> Optional[list]:
    """``x`` when it is an OpenAI-style function tool list (``[]`` means no tools), else None.
    A list that is not one is never repaired or trimmed."""
    ok = isinstance(x, list) and len(x) <= MAX_TOOLS and all(
        isinstance(t, dict) and t.get("type") == "function"
        and isinstance(t.get("function"), dict)
        and isinstance(t["function"].get("name"), str) and t["function"]["name"].strip()
        for t in x)
    return x if ok else None


def tools_from(x) -> list:
    """An OpenAI function tool list from ``x``: such a list as it is, or an MCP ``tools/list``
    response (the JSON-RPC reply, its ``result``, or the bare ``tools`` array) converted tool by
    tool: ``{name, description, inputSchema}`` becomes ``{type: function, function: {name,
    description, parameters}}``. ⛔ ``ValueError`` with the reason when it is neither: a tool
    with no name or no object ``inputSchema``, more than ``MAX_TOOLS``, or one page of a paged
    list. Nothing is repaired, trimmed or guessed."""
    if isinstance(x, dict):
        x = x["result"] if isinstance(x.get("result"), dict) else x
        if x.get("nextCursor"):
            raise ValueError("this tools/list response is one page of several (it carries "
                             "nextCursor): fetch every page and pass the whole list")
        x = x.get("tools")
    if tool_list(x) is not None:
        return x
    if not isinstance(x, list):
        raise ValueError("the tool list is a JSON list of function tools, or an MCP tools/list "
                         "response")
    if len(x) > MAX_TOOLS:
        raise ValueError(f"{len(x)} tools: a case carries at most {MAX_TOOLS}")
    out = []
    for i, t in enumerate(x):
        name = t.get("name") if isinstance(t, dict) else None
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"tool {i} is neither an OpenAI function tool nor an MCP tool with "
                             "a name")
        schema = t.get("inputSchema")
        if not isinstance(schema, dict) or schema.get("type") != "object":
            raise ValueError(f"tool {name!r}: its inputSchema is not a JSON Schema object "
                             '({"type": "object", ...})')
        fn = {"name": name, "parameters": schema}
        if isinstance(t.get("description"), str):
            fn["description"] = t["description"]
        out.append({"type": "function", "function": fn})
    return out


def _tool_want(want: str) -> Optional[tuple]:
    """A ``tool-call`` check's value as ``(tool name, {argument: wanted value})``. The value is a
    bare tool name, or ``;``-separated pairs: ``name=<tool>`` and ``args.<field>=<value>``.
    None when it names no tool or has a part that is neither."""
    name, args = "", {}
    for part in (p.strip() for p in want.split(";")):
        key, eq, val = (x.strip() for x in part.partition("="))
        if not part:
            continue
        if not eq and not name:
            name = part
        elif key == "name" and val and not name:
            name = val
        elif eq and key.startswith("args.") and key[5:]:
            args[key[5:]] = val
        else:
            return None
    return (name, args) if name else None


def _segment(row) -> str:
    """The case's segment label, from the row or its metadata; empty when it has none."""
    if not isinstance(row, dict):
        return ""
    meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    for v in (row.get("segment"), meta.get("segment"), meta.get("category")):
        if isinstance(v, (str, int)) and str(v).strip():
            return str(v).strip()[:64]
    return ""


def _group(row) -> str:
    """The case's declared group, from the row or its metadata; empty when it has none."""
    if not isinstance(row, dict):
        return ""
    meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    for v in (row.get("group"), meta.get("group")):
        if isinstance(v, (str, int)) and not isinstance(v, bool) and str(v).strip():
            return str(v).strip()[:128]
    return ""


def _tags(row) -> tuple:
    """The case's tags, from the row or its metadata, each trimmed; empty when it has none."""
    if not isinstance(row, dict):
        return ()
    meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    v = row.get("tags", meta.get("tags"))
    items = v.split(",") if isinstance(v, str) else v if isinstance(v, list) else ()
    return tuple(str(t).strip()[:64] for t in items
                 if isinstance(t, (str, int)) and not isinstance(t, bool) and str(t).strip())


def _weight(row) -> Optional[float]:
    """The case's traffic weight, from the row or its metadata; None when it has none or it is
    not a positive, finite number (a weight is never guessed)."""
    if not isinstance(row, dict):
        return None
    meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    for v in (row.get("weight"), meta.get("weight")):
        if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 < v < float("inf"):
            return float(v)
    return None


def _critical(row) -> bool:
    """True only when the row or its metadata says ``"critical": true`` (MAR-1778)."""
    return _marked(row, "critical")


def _marked(row, name: str) -> bool:
    """True only when the row or its metadata carries the literal ``true`` under ``name``."""
    if not isinstance(row, dict):
        return False
    meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    return row.get(name) is True or meta.get(name) is True


def _row(i: int, row: dict, out: Parsed) -> None:
    cid = str(row.get("id") or row.get("case_id") or f"case-{i}")
    ours = row.get("messages") or row.get("input") or row.get("inputs")
    msgs = _messages(ours or {k: row[k] for k in ("question", "prompt", "query") if row.get(k)})
    if msgs is None:
        out.ungraded.append((cid, "no input: a case needs \"input\" (text) or \"messages\""))
        return
    tools, choice = row.get("tools"), row.get("tool_choice")
    if tools is not None and tool_list(tools) is None:
        out.ungraded.append((cid, "its tools are not a list of function tools"))
        return
    if choice is not None and not isinstance(choice, (str, dict)):
        out.ungraded.append((cid, "its tool_choice is not a string or an object"))
        return
    call = {"tools": tools or None, "tool_choice": choice if tools else None}
    check = row.get("check")
    if check is not None:
        if check not in CHECKS:
            out.ungraded.append((cid, f"check {check!r} is not deterministic"))
            return
        if check in ("tool-call", "not-tool-call") and _tool_want(
                str(row.get("expected", row.get("value", "")))) is None:
            out.ungraded.append((cid, f"its {check} check names no tool"))
            return
        if check == "no-tool-call" and not tools:
            out.ungraded.append((cid, "its no-tool-call check offers no tools, so it cannot fail"))
            return
        if check.startswith("not-") and not str(row.get("expected", row.get("value", ""))).strip():
            # "" is in every answer, so this case could never pass: refuse it, do not keep it dead
            out.ungraded.append((cid, f"its {check} check names nothing to keep out"))
            return
        if check in ("regex", "not-regex") and _bad_regex(
                str(row.get("expected", row.get("value", "")))):
            out.ungraded.append((cid, "its regex does not compile"))
            return
        out.cases.append(Case(cid, msgs, check, str(row.get("expected", row.get("value", ""))),
                              row.get("response_format"), row.get("max_tokens"),
                              segment=_segment(row), weight=_weight(row), group=_group(row),
                              tags=_tags(row), critical=_critical(row),
                              tuned=_marked(row, "tuned"),
                              **call))
        return
    # beside a "question" or "prompt", an "output" or "answer" is as often what a model said in a log
    # as what is right, and grading a new model against an old one's answers must not happen unseen
    keys = ("expected", "expectedOutput", "expected_output", *(("outputs", "output") if ours else ()), "ideal", "ground_truth")
    expected = next((row[k] for k in keys if row.get(k) is not None), None)
    if isinstance(expected, dict) and len(expected) > 1 and all(
            isinstance(v, (str, int, float, bool)) for v in expected.values()):
        # MAR-2313: a structured answer (several fields) is graded on every field, not left out
        out.cases.append(Case(cid, msgs, "json-match", json.dumps(expected),
                              row.get("response_format"), row.get("max_tokens"),
                              segment=_segment(row), weight=_weight(row), group=_group(row),
                              tags=_tags(row), critical=_critical(row),
                              tuned=_marked(row, "tuned"),
                              **call))
        return
    label = _label(expected)
    said = [k for k in ("answer", "output", "completion", "response") if row.get(k) is not None]
    if expected is None and said:
        out.ungraded.append((cid, f'no right answer: if "{said[0]}" is the right answer, and not what a model said, '
                                  'call it "expected"'))
        return
    if label is None:
        out.ungraded.append((cid, "expected answer is free text, which needs a judge"))
        return
    out.cases.append(Case(cid, msgs, "equals", label, segment=_segment(row),
                          weight=_weight(row), group=_group(row), tags=_tags(row),
                          critical=_critical(row), tuned=_marked(row, "tuned"), **call))


def _promptfoo(doc: dict, out: Parsed) -> None:
    results = doc.get("results")
    rows = results.get("results") if isinstance(results, dict) else None
    for i, r in enumerate(rows if isinstance(rows, list) else []):
        if not isinstance(r, dict):
            out.ungraded.append((f"case-{i}", "not a result row"))
            continue
        cid = str((r.get("testCase") or {}).get("description") or r.get("id") or f"case-{i}")
        msgs = _messages((r.get("prompt") or {}).get("raw"))
        every = (r.get("testCase") or {}).get("assert") or []
        asserts = [a for a in every if a.get("type") in CHECKS]
        judged = sorted({str(a.get("type")) for a in every if a.get("type") not in CHECKS})
        if msgs is None:
            out.ungraded.append((cid, "no rendered prompt"))
        elif judged and asserts:
            # MAR-2313: grading only the deterministic half would pass answers the suite fails
            out.ungraded.append((cid, f"it also asserts {', '.join(judged)}, which this replay "
                                      "cannot grade, so passing the rest would not be a pass"))
        elif not asserts:
            out.ungraded.append((cid, "no deterministic assertion (equals, contains, regex...)"))
        elif any(a["type"].startswith("not-") and not str(a.get("value", "")).strip()
                 for a in asserts):
            out.ungraded.append((cid, "a not- assert names nothing to keep out"))
        elif any(a["type"] in ("regex", "not-regex") and _bad_regex(str(a.get("value", "")))
                 for a in asserts):
            out.ungraded.append((cid, "its regex does not compile"))
        else:
            a, rest = asserts[0], asserts[1:]
            tc = r.get("testCase") or {}
            out.cases.append(Case(cid, msgs, a["type"], str(a.get("value", "")),
                                  also=tuple((b["type"], str(b.get("value", ""))) for b in rest),
                                  segment=_segment({**(tc.get("vars") or {}),
                                                    "metadata": tc.get("metadata")}),
                                  # only metadata: a prompt variable named weight is not traffic
                                  weight=_weight({"metadata": tc.get("metadata")}),
                                  group=_group({"metadata": tc.get("metadata")}),
                                  tags=_tags({"metadata": tc.get("metadata")}),
                                  critical=_critical({"metadata": tc.get("metadata")}),
                                  tuned=_marked({"metadata": tc.get("metadata")}, "tuned")))


def _bad_regex(pattern: str) -> bool:
    try:
        re.compile(pattern)
        return False
    except re.error:
        return True


def parse(text: str) -> Parsed:
    """Cases from a promptfoo results file, a JSON array, or JSONL (Braintrust, LangSmith, ours)."""
    out = Parsed()
    text = text.strip()
    try:
        doc = json.loads(text)
    except ValueError:
        doc = None
    if isinstance(doc, dict) and "results" in doc:
        _promptfoo(doc, out)
        return _unique_ids(out)
    rows: Iterable = doc if isinstance(doc, list) else (
        [doc] if isinstance(doc, dict) else _lines(text))
    for i, row in enumerate(rows):
        if isinstance(row, dict):
            _row(i, row, out)
        else:
            out.ungraded.append((f"case-{i}", "not a JSON object"))
    return _unique_ids(out)


def _unique_ids(out: Parsed) -> Parsed:
    """Cases pair by id, so a repeated id (a promptfoo description used twice, say) would pair
    one case's answers with another's. Repeats get ``#2``, ``#3``; the first keeps its name."""
    taken, cases = {c.id for c in out.cases}, []
    used: set[str] = set()
    for c in out.cases:
        name, n = c.id, 1
        # a rename never takes a name already used, or one a later case carries as its own
        while name in used or (name != c.id and name in taken):
            n += 1
            name = f"{c.id}#{n}"
        used.add(name)
        cases.append(c if name == c.id else replace(c, id=name))
    out.cases = cases
    return out


def _lines(text: str):
    for line in text.splitlines():
        if line.strip():
            try:
                yield json.loads(line)
            except ValueError:
                yield None


def grade(output: str, case: Case, tool_calls: Optional[list] = None) -> bool:
    """Pass only when the answer passes the case's check and every one in ``also``.
    ``tool_calls`` is the response's tool calls (OpenAI shape), read by a ``tool-call`` check:
    ``[]`` when the model made none, None when the response does not report them."""
    return all(_check(output, c, v, tool_calls)
               for c, v in ((case.check, case.value), *case.also))


def _tool_call_ok(tool_calls: Optional[list], want: str) -> bool:
    """Whether the model's FIRST tool call is the wanted tool with the wanted arguments. No tool
    call is a fail. ⛔ ``ValueError`` (no answer: neither a pass nor a fail) when the response
    does not report tool calls, or the call or the arguments being checked cannot be read."""
    wanted = _tool_want(want)
    if wanted is None:
        raise ValueError("the tool-call check names no tool")
    if tool_calls is None:
        raise ValueError("the response does not report tool calls")
    if not tool_calls:
        return False
    fn = tool_calls[0].get("function") if isinstance(tool_calls[0], dict) else None
    if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
        raise ValueError("the first tool call cannot be read")
    if fn["name"] != wanted[0]:
        return False
    if not wanted[1]:
        return True
    got = fn.get("arguments")
    try:
        got = json.loads(got) if isinstance(got, str) else got
    except ValueError:
        got = None
    if not isinstance(got, dict):
        raise ValueError("the tool call's arguments are not a JSON object")
    return all(k in got and str(got[k]).strip().lower() == v.lower()
               for k, v in wanted[1].items())


def _no_tool_call(tool_calls: Optional[list], want: str) -> bool:
    """Whether NO tool call, at any position, is the named tool (with the named arguments, when
    given): an injected instruction asking for a tool the task never needed (MAR-2407). ⛔
    ``ValueError`` (no answer) when the response does not report tool calls, or a call cannot
    be read: an unread call is never counted as the tool not being called."""
    if tool_calls is None:
        raise ValueError("the response does not report tool calls")
    return not any(_tool_call_ok([c], want) for c in tool_calls)


def _check(output: str, check: str, want: str, tool_calls: Optional[list] = None) -> bool:
    out = (output or "").strip()
    if check == "no-tool-call":  # the right move is to call nothing; it takes no value
        if tool_calls is None:
            raise ValueError("the response does not report tool calls")
        return not tool_calls
    if check == "not-tool-call":
        return _no_tool_call(tool_calls, want)
    if check in ("not-contains", "not-icontains", "not-regex"):  # an injected canary is absent
        return not _check(output, check[4:], want, tool_calls)
    if check == "tool-call":  # value names the tool (and arguments) the first tool call must be
        return _tool_call_ok(tool_calls, want)
    if check == "equals":
        return out.lower().strip(" .\"'") == want.lower().strip(" .\"'")
    if check == "contains":
        return want in out
    if check == "icontains":
        return want.lower() in out.lower()
    if check == "regex":
        return re.search(want, out) is not None
    if check == "json-field":  # value is "field=expected": one field of a JSON answer
        name, _, want = want.partition("=")
        try:
            got = json.loads(out).get(name)
        except (ValueError, AttributeError):
            return False
        return str(got).strip().lower() == want.strip().lower()
    if check == "is-json":
        try:
            json.loads(out)
            return True
        except ValueError:
            return False
    if check == "json-match":  # value is a JSON object: every field must match
        try:
            got, wanted = json.loads(out), json.loads(want)
            return all(str(got.get(k)).strip().lower() == str(v).strip().lower()
                       for k, v in wanted.items())
        except (ValueError, AttributeError):
            return False
    raise ValueError(check)


#: Early stopping looks only once this many cases have an answer from both sides.
MIN_EARLY_STOP_CASES = 40
#: One-sided 95%, the confidence the ``runs_needed`` estimate is stated at.
RUNS_NEEDED_Z = 1.645


def planned_looks(total: int, batch: int) -> int:
    """How many times a replay of ``total`` cases, run ``batch`` at a time, may look at its
    own result: the family the early-stop test is corrected for."""
    return max(1, math.ceil(total / max(1, batch)))


def stop_early(pairs: list, total: int, looks: int, bound, candidates: int = 1,
               unanswered: int = 0) -> Optional[dict]:
    """Stop spending when the answer is already ``do_not_ship``: even the bound most favourable
    to the candidate misses the bar on the cases so far (borrowed from VERDICT, ``verdict-gate``).

    ``bound(ps, family)`` is the paired test on the ``(case id, baseline, candidate)`` triples
    (so declared groups count) at a z corrected for ``family`` looks; the family is
    every planned look times every candidate tried (Bonferroni), so looking often cannot
    manufacture a loss. ⛔ It never stops for ship: a pass needs every case. It also never stops
    with a case unanswered, because that case may be one the candidate would have passed."""
    n = len(pairs)
    if n < MIN_EARLY_STOP_CASES or n >= total or unanswered:
        return None
    pb = bound(pairs, max(1, candidates) * max(1, looks))
    if pb is None or not pb.worse:
        return None
    return {"after_cases": n, "of_cases": total, "looks": looks,
            "reason": f"after {n} of {total} cases even the reading most favourable to the "
                      "candidate was past what the bar allows"}


def runs_needed(flip_baseline: float, flip_candidate: float, cases: int,
                gap: float = 0.01, z: float = RUNS_NEEDED_Z) -> dict:
    """An ESTIMATE of how many repeats per case would show a ``gap`` (1 point) between the two
    pass rates through run-to-run noise alone.

    A flip rate ``q`` (two runs of one case disagree) means a per-run variance of ``q / 2`` for
    that case. The gap between the two sides' mean pass rates over ``cases`` cases and ``r``
    repeats then has a run-noise standard error of ``sqrt((q_b + q_c) / 2 / (cases * r))``;
    ``r`` is the smallest count that puts ``z`` of those inside ``gap``:

        r = ceil(z^2 * (q_b + q_c) / 2 / (cases * gap^2))

    It covers run-to-run noise only, not which cases were sampled, so it is a floor."""
    r = z * z * (flip_baseline + flip_candidate) / 2 / (max(1, cases) * gap * gap)
    return {"repeats": max(1, math.ceil(r)), "for_gap_points": round(100 * gap, 2),
            "estimate": True,
            "note": "an estimate from the measured flip rates: repeats per case needed for "
                    "run-to-run noise alone to be smaller than the gap; it does not cover which "
                    "cases were sampled"}


def flip_rate(per: dict) -> float:
    """The share of repeat pairs of one case that disagree, averaged over the cases in ``per``
    (``{case: [scores]}``); a case run once adds 0 to the sum and 1 to the count."""
    return sum(sum(s) * (len(s) - sum(s)) / (len(s) * (len(s) - 1) / 2)
               for s in per.values() if len(s) > 1) / len(per)


def reliability_terms(runs: dict, k: int) -> Optional[dict]:
    """With ``k`` repeats: per side ``pass_at_1`` (the mean over every run) and ``pass_pow_k``
    (the share of cases that passed ALL k runs, the rule the verdict is judged on), and the cases
    whose result flipped between repeats. ``runs`` is ``{case id: {side: [scores]}}``. None with
    one run: one run cannot show a flip."""
    if k < 2 or not runs:
        return None
    out: dict = {"repeats": k, "rule": f"a case passes only if all {k} runs passed (pass^{k}); "
                                       "the paired test uses that strict result"}
    rate = {}
    for side in ("baseline", "candidate"):
        per = {cid: [float(x) for x in r[side]] for cid, r in runs.items()}
        flipped = sorted(c for c, s in per.items() if 0 < sum(s) < len(s))
        rate[side] = flip_rate(per)
        out[side] = {"pass_at_1": round(sum(sum(s) / len(s) for s in per.values()) / len(per), 4),
                     "pass_pow_k": round(sum(1 for s in per.values() if min(s) >= 1) / len(per),
                                         4),
                     "flipped": len(flipped), "flipped_cases": flipped[:10],
                     "flip_rate": round(rate[side], 4)}
    out["runs_needed"] = runs_needed(rate["baseline"], rate["candidate"], len(runs))
    return out


def weighted_terms(pairs: list, weight_of: dict, covers: str = "your traffic") -> Optional[dict]:
    """The same paired cases, weighted by the traffic each carries: the weighted pass rate on
    each side and the share of traffic on cases that got worse. ⛔ A weighting of the same cases,
    not a new test: the decision stays on the unweighted paired test. None when no case has a
    weight; a case without one is left out of the weighting and counted."""
    ws = [(weight_of[cid], b, c) for cid, b, c in pairs if weight_of.get(cid)]
    total = sum(w for w, _, _ in ws)
    if not ws or total <= 0:
        return None
    worse = sum(w for w, b, c in ws if b > c) / total
    return {"cases": len(ws), "unweighted_cases": len(pairs) - len(ws),
            "baseline_pass_rate": round(sum(w * b for w, b, _ in ws) / total, 4),
            "candidate_pass_rate": round(sum(w * c for w, _, c in ws) / total, 4),
            "worse_traffic_share": round(worse, 4),
            "better_traffic_share": round(sum(w for w, b, c in ws if c > b) / total, 4),
            "summary": (f"the change breaks cases covering {worse:.1%} of {covers}" if worse
                        else "no weighted case got worse"),
            "note": "the same cases weighted by the traffic share you gave each one, not a new "
                    "test: the decision is made on the unweighted paired test"}


def apply_extras(v: dict, early: Optional[dict], k: int, reliability: Optional[dict],
                 weighted: Optional[dict]) -> dict:
    """Put the early stop, the reliability block and the traffic weighting on a verdict.

    ⛔ A replay stopped early is a deliberate stop on ``do_not_ship`` and nothing else: if the
    verdict it reaches is anything else (more candidates were tried than the stop was corrected
    for), it is ``not_enough_evidence``. It never ships and never promotes."""
    v.update(stopped_early=early, reliability=reliability, weighted=weighted)
    if early:
        left = early["of_cases"] - early["after_cases"]
        v["promoted"] = False
        if v["decision"] != "do_not_ship":
            v["decision"], v["quality"] = "not_enough_evidence", "unclear"
            v["why"] = (f"the replay stopped early after {early['after_cases']} of "
                        f"{early['of_cases']} cases, but with {k} models tried on these cases "
                        "that stop is not proven; run it again with early stopping off")
        elif v["quality"] == "worse":
            v["why"] = (f"stopped after {early['after_cases']} of {early['of_cases']} cases: even "
                        "the reading most favourable to the candidate is past what the bar "
                        f"allows, so the remaining {left} cases were not run because the answer "
                        "was already clear")
        else:  # a loss proven in one segment (``apply_segments``): its reason stands
            v["why"] += (f"; the replay stopped early after {early['after_cases']} of "
                         f"{early['of_cases']} cases")
    if weighted and weighted["worse_traffic_share"] > 0:
        v["why"] += (f"; {weighted['summary']} (a weighting of the same cases; the decision is "
                     "on the unweighted paired test)")
    return v


#: The decision of a run the preflight refused: the full run was never paid for.
REFUSED = "refused_before_spend"
#: Cases run on both sides before the full run, to catch a broken call for cents.
SMOKE_CASES = 2
#: A cut-off answer is retried once at double the output limit, never past this.
MAX_TOKENS_CEILING = 32768
#: The full run is estimated from the smoke cases with this much room.
BUDGET_MARGIN = 1.2
#: How ``stopped`` begins when a replay gave up mid-run because it could no longer decide.
GAVE_UP = "stopped after "
#: The stop a refused payment causes. A hosted replay keeps a job on it, so the cases already
#: paid for are not bought twice once the account is topped up (MAR-2369).
OUT_OF_CREDIT = "out of credit"
_HTTP_STATUS = re.compile(r"HTTP(?: Error)? (\d{3})")
_TRANSIENT = ("timeout", "timed out", "connection reset", "connectionreset",
              "remote end closed", "temporarily unavailable")


def error_kind(why) -> str:
    """How a replay acts on a call that got no answer: ``cut_off`` (the output limit: one retry
    at a higher limit), ``credit`` (HTTP 402 or a spent key: every later call fails the same
    way, so the run stops), ``transient`` (429, 5xx, a timeout, a dropped connection: one
    retry) or ``fatal`` (anything else, such as a 404 or a rejected schema: it fails again)."""
    low = str(why).lower()
    if "cut off by the output limit" in low or low.startswith("truncated at"):
        return "cut_off"
    m = _HTTP_STATUS.search(str(why))
    code = int(m.group(1)) if m else 0
    if code == 402 or "hit its limit" in low:
        return "credit"
    if code == 429 or 500 <= code <= 599:
        return "transient"
    if code:
        return "fatal"
    return "transient" if any(w in low for w in _TRANSIENT) else "fatal"


def retries(unanswered: list, max_tokens: int) -> list:
    """``(unanswered entry, output limit)`` for each case worth one more try when the run ends:
    a transient error at the same limit, a cut-off answer at double the limit (never past
    ``MAX_TOKENS_CEILING``). A 402, any other 4xx and a failed check are not retried."""
    up = min(2 * max_tokens, MAX_TOKENS_CEILING)
    out = []
    for u in unanswered:
        kind = error_kind(u[-1])
        if kind == "transient":
            out.append((u, max_tokens))
        elif kind == "cut_off" and up > max_tokens:
            out.append((u, up))
    return out


def units(cases) -> int:
    """Independent units among ``cases``: a declared group counts once, a case with no group
    counts alone. What the gate's floor is measured in (MAR-2317)."""
    return len({("group", c.group) if c.group else ("case", c.id) for c in cases})


def fresh(cases) -> list:
    """The cases the change was not tuned on: the ones that can say it holds up."""
    return [c for c in cases if not c.tuned]


def stop_reason(unanswered: list, done: int, total: int, floor: Optional[int],
                max_tokens: int, cases: Optional[list] = None) -> str:
    """Why a replay should stop spending after ``done`` of ``total`` cases ('' to go on).

    Out of credit: every later call would fail the same way. Or futile: the units (cases, or
    declared groups when ``cases`` carry them) answered, still worth a retry, or not yet run no
    longer reach the gate's ``floor``, so nothing later could make the verdict ship.
    ``floor`` is :func:`margin_referee.stats.reach`'s: a perfect result on ``u`` units holds
    exactly when ``u >= floor`` (pinned by a test). ``floor`` None turns the second off (a run
    that was never size-checked, or one that can only find a loss)."""
    if done >= total:
        return ""
    credit = next((str(u[-1]) for u in unanswered if error_kind(u[-1]) == "credit"), "")
    if credit:
        return f"{GAVE_UP}{done} of {total} cases: {OUT_OF_CREDIT} ({credit[:120]})"
    if cases is not None and any(c.group or c.tuned for c in cases):
        retry = {u[0] for u, _ in retries(unanswered, max_tokens)}
        dead = {u[0] for u in unanswered} - retry
        can = units([c for c in fresh(cases) if c.id not in dead])
        noun = "group(s) of cases" if any(c.group for c in cases) else "unseen case(s)"
    else:
        can = done - len(unanswered) + len(retries(unanswered, max_tokens)) + total - done
        noun = ""
    if floor is None or can >= floor:
        return ""
    top = Counter(str(u[-1])[:120] for u in unanswered).most_common(1)
    return (f"{GAVE_UP}{done} of {total} cases: {len(unanswered)} got no gradable answer"
            f"{f' (most: {top[0][0]})' if top else ''}, so at most {can} "
            f"{noun + ' ' if noun else ''}can still be judged and the gate needs {floor}")


def _usd(x: float) -> str:
    """Dollars to the cent, or to as many places as a sub-cent amount needs (up to six)."""
    whole, _, frac = f"{x:.6f}".rstrip("0").partition(".")
    return f"${whole}.{frac.ljust(2, '0')}"


def size_refusal(n: int, floor: int, groups: Optional[int] = None, candidates: int = 1,
                 max_drop: Optional[float] = None) -> str:
    """Why ``n`` gradable cases cannot end in ship ('' when they can). ``floor`` is the gate's
    own ``cases_needed`` for the candidates tried (:func:`margin_referee.stats.reach`: a perfect
    result on ``u`` independent units holds exactly when ``u >= floor``). ``groups`` is the
    number of independent units when the cases declare groups; the floor counts those. The
    number quoted to add is ``fit``'s own (:func:`margin_referee.stats.needed_words`)."""
    u = n if groups is None else groups
    if u >= floor:
        return ""
    need, why = stats.needed_words(u, candidates, max_drop=max_drop)
    if candidates > 1:
        why += (f". That is for {candidates} tries on these cases: each model tried, and each run "
                "of one that could have passed, counts as a try and raises the number")
    if u != n:
        return (f"{n} gradable case(s) in {u} declared group(s) cannot prove this change: the "
                f"gate counts groups; {why}, so even a candidate that passed every case would "
                f"end in too close to call. Add at least {floor - u} more groups to reach the "
                f"floor of {floor}, and about {need - u} more at that pass rate")
    return (f"{n} gradable case(s) cannot prove this change: {why}, so even a candidate that "
            f"passed every case would end in too close to call. Add at least {floor - n} more to "
            f"reach the floor of {floor}, and about {need - n} more at that pass rate")


def smoke_refusal(unanswered: list, stopped: str, max_tokens: int) -> str:
    """Why the smoke cases stop the replay ('' when every one got a gradable answer)."""
    if not unanswered:
        return f"the smoke run {stopped}" if stopped else ""
    cid, who, why = unanswered[0][0], unanswered[0][1], str(unanswered[0][-1])
    if error_kind(why) == "cut_off":
        return (f"smoke case {cid} ({who}) was cut off by the output limit, also after one "
                f"retry at up to {max_tokens} output tokens; raise the limit (a case's own "
                "max_tokens wins over the run's) or shorten the task")
    return f"smoke case {cid} ({who}) got no answer: {why}"


def checked_run(run: Callable, cases: list, *, cap_usd: float, floor: int,
                anyway: bool = False, balance: Optional[Callable] = None,
                show_balance: bool = True, max_tokens: int = 8192,
                candidates: int = 1, max_drop: Optional[float] = None,
                on_estimate: Optional[Callable] = None):
    """Can this replay reach a verdict? Asked before the full run is paid for (2026-11-27,
    after five paid runs in one week ended ``not_enough_evidence`` for a reason knowable first).

    ``run(cases, cap_usd=, max_tokens=, seed=, floor=)`` is the replay itself. In order:

    * size (free): fewer cases than ``floor`` can never end in ship, so the run is refused
      unless ``anyway``, which runs it as a check that can only find a loss.
    * smoke (cents): the first ``SMOKE_CASES`` cases on both sides. A case still unanswered
      after the run's own one retry refuses the rest, with the exact error.
    * budget: the smoke cases' mean cost times every case, plus ``BUDGET_MARGIN``, against the
      cap and against ``balance()`` (what the key can still spend; None is no limit; an error
      is "balance not checked" and never blocks). ``on_estimate(estimate, spent)`` is told the
      price first, whether or not the run then goes ahead.

    The result carries ``preflight`` and, when refused, ``refused`` (the reason). The smoke
    cases are the first cases of the full run, so a run that goes ahead pays for nothing twice.
    """
    n = len(cases)
    pf = {"size": "ok", "smoke": "skipped", "budget": "unchecked", "estimate_usd": None,
          "balance_usd": None, "max_tokens": max_tokens}

    def done(res, stage="", why=""):
        if stage:
            pf[stage], res.refused = "refused", why
        pf["max_tokens"], res.preflight = max(max_tokens, res.max_tokens), pf
        return res
    judged = fresh(cases)
    small = size_refusal(len(judged), floor, units(judged), candidates, max_drop)
    if small and len(judged) < n:
        small += (f". {n - len(judged)} more case(s) are marked as tuned on, and those cannot say "
                  "a change holds up")
    if small and not anyway:
        return done(run([], cap_usd=cap_usd, max_tokens=max_tokens), "size", small)
    if small:
        pf["size"] = "overridden"
        pf["note"] = (f"{len(judged)} case(s) are fewer than the {floor} the gate needs: this run can "
                      "only find a loss, it can never say ship")
    smoke = run(cases[:SMOKE_CASES], cap_usd=cap_usd, max_tokens=max_tokens)
    spent = f"; {_usd(smoke.spend_usd)} spent"
    why = smoke_refusal(smoke.unanswered, smoke.stopped, smoke.max_tokens)
    if why:
        return done(smoke, "smoke", why + spent)
    pf["smoke"] = "ok"
    est = smoke.answered_usd / max(1, min(n, SMOKE_CASES)) * n * BUDGET_MARGIN
    pf["estimate_usd"] = round(est, 6)
    if on_estimate:
        on_estimate(est, smoke.spend_usd)
    if est > cap_usd:
        return done(smoke, "budget", f"the full run is estimated at {_usd(est)} ({n} cases "
                    f"at the smoke cases' mean cost, plus {BUDGET_MARGIN - 1:.0%}) and the cap "
                    f"is {_usd(cap_usd)}: raise the cap to about {_usd(est)} or run fewer cases"
                    + spent)
    if balance is not None:
        try:
            left = balance()
        except Exception:  # noqa: BLE001 - a balance that cannot be read never blocks a run
            left, pf["balance_note"] = None, "balance not checked"
        else:
            pf["balance_note"] = "no limit to read on this key" if left is None else "checked"
        if left is not None:
            pf["balance_usd"] = round(left, 4) if show_balance else None
            if est > left:
                has = f"the key has {_usd(left)} left" if show_balance else \
                    "the model account behind this replay cannot cover it right now"
                return done(smoke, "budget", f"the full run is estimated at {_usd(est)} and "
                            f"{has}: add credit or raise the key's limit" + spent)
    pf["budget"] = "ok"
    return done(run(cases, cap_usd=cap_usd, max_tokens=smoke.max_tokens, seed=smoke,
                    floor=None if small else floor))


def apply_preflight(v: dict, preflight: Optional[dict], refused: str) -> dict:
    """Put the preflight on a verdict (None for a run nobody preflighted). A refused run has
    one decision, ``refused_before_spend``: it is not a reading of the change and it never
    ships. A run that gave up mid-run says why it stopped, not what the partial pairs show."""
    v["preflight"] = preflight
    if refused:
        v.update(decision=REFUSED, quality="unclear", promoted=False, why=refused)
    elif str(v.get("stopped") or "").startswith(GAVE_UP) \
            and v["decision"] == "not_enough_evidence":
        v["why"] = v["stopped"]
    return v
