"""Draft ``tool-call`` replay cases from a log of real requests (for an MCP or tool vendor).

A vendor changing its tool list does not hold its callers' eval cases, but it does hold its own
logs: what was asked, and which tool was called. Each logged request becomes one case that
offers the vendor's tool list and expects the tool the log recorded.

⛔ The expected tool is only ever the one the log recorded. An empty ``tool_calls`` list says the
model called none, and becomes a ``no-tool-call`` case. A request with no recorded tool goes to the
review file with no check, and nothing here picks a tool for it. Every row carries
``draft: true`` and ``source_line`` so a person reads it against the log before it is used.
"""
from __future__ import annotations

import json
from typing import Optional

from margin_referee import cases as cases_mod

#: Log row keys copied onto the case as they are (the parser reads them).
PASSED = ("segment", "group", "weight", "metadata")


def _called(row: dict) -> tuple:
    """``(tool name, arguments)`` as the log row recorded them; ``(None, None)`` when it
    records no call. Reads ``tool`` (a name, with ``args`` or ``arguments`` beside it), or
    ``tool``/``tool_call``/the first of ``tool_calls`` as an object (OpenAI or MCP shape)."""
    calls = row.get("tool_calls")
    call = row.get("tool") or row.get("tool_call") or (
        calls[0] if isinstance(calls, list) and calls else None)
    if isinstance(call, str):
        name, args = call, row.get("args", row.get("arguments"))
    elif isinstance(call, dict):
        fn = call["function"] if isinstance(call.get("function"), dict) else call
        name, args = fn.get("name"), fn.get("arguments", fn.get("args"))
    else:
        return None, None
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            args = None
    name = name.strip() if isinstance(name, str) else ""
    return (name or None), (args if isinstance(args, dict) else {})


def _declined(row: dict, reply: Optional[dict]) -> bool:
    """Whether the log SAYS no tool was called: an empty ``tool_calls`` list, on the row or on the
    recorded reply. A missing key or a null says only that nothing was recorded."""
    return any(isinstance(d, dict) and d.get("tool_calls") == [] for d in (row, reply))


def _reply(row: dict) -> Optional[dict]:
    """The model's reply a trace export records beside the request: ``output`` (a message, or a
    list of them, as Langfuse writes a generation) or OpenAI's ``choices[0].message``."""
    out = row.get("output")
    if isinstance(out, list) and out:
        out = out[-1]
    choices = row.get("choices") or (out.get("choices") if isinstance(out, dict) else None)
    if isinstance(choices, list) and choices and isinstance(choices[0], dict) \
            and isinstance(choices[0].get("message"), dict):
        return choices[0]["message"]
    return out if isinstance(out, dict) else None


def _expected(name: str, args: dict) -> tuple:
    """``(the check's expected value, the argument names left out of it)``. An argument is
    checked only when the grader's own parser reads it back exactly; a nested value, or one
    holding ``;``, cannot be written in a check and is left out and named. None when the tool
    name itself cannot be written."""
    if cases_mod._tool_want(f"name={name}") != (name, {}):
        return None, []
    parts, left = [f"name={name}"], []
    for k, v in args.items():
        text = str(v).strip() if isinstance(v, (str, int, float)) else None
        part = f"args.{k}={text}"
        if text is not None and cases_mod._tool_want(f"name={name};{part}") == (name, {k: text}):
            parts.append(part)
        else:
            left.append(str(k))
    return ";".join(parts), left


def draft(tools: list, log_text: str) -> dict:
    """``{"cases": [...], "review": [...], "skipped": [(line, why)]}`` from a request log.

    ``tools`` is the tool list callers are offered today (OpenAI function tools). ``log_text``
    is one request per line: a JSON object with the request (``request``, ``input``,
    ``messages``, ``prompt``, ``query`` or ``question``) and, when the log has it, the call that
    was made. A line that is not JSON is read as the request text itself."""
    names = {t["function"]["name"] for t in tools}
    out: dict = {"cases": [], "review": [], "skipped": []}
    for n, line in enumerate(log_text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            row = line.strip()
        if isinstance(row, str):
            row = {"request": row}
        if not isinstance(row, dict):
            out["skipped"].append((n, "not a request: a JSON object or a line of text"))
            continue
        msgs = cases_mod._messages(row.get("request") or row)
        if msgs is None:
            out["skipped"].append((n, "no request text"))
            continue
        name, args = _called(row)
        reply = _reply(row)
        if name is None and reply is not None:
            name, args = _called(reply)
        if len(msgs) > 1 and msgs[-1].get("role") == "assistant" and _called(msgs[-1])[0]:
            # A chat log keeps the call in its last assistant turn. That turn is an answer, so it
            # always leaves the input (a case that shows the model its own reply cannot fail),
            # and it names the expected call only when the log records no reply of its own.
            if name is None and reply is None:
                name, args = _called(msgs[-1])
            msgs = msgs[:-1]
        case = {"id": str(row.get("id") or f"line-{n}"), "input": msgs, "tools": tools,
                **{k: row[k] for k in PASSED if k in row}, "draft": True, "source_line": n}
        why: Optional[str] = None
        if name is None and _declined(row, reply):
            out["cases"].append({**case, "check": "no-tool-call"})
            continue
        if name is None:
            why = ("the log records no called tool; if calling none was right, write "
                   "\"tool_calls\": [] on the row")
        elif name not in names:
            why = f"the log's tool {name!r} is not in the tool list"
        else:
            expected, left = _expected(name, args)
            if expected is None:
                why = f"the tool name {name!r} cannot be written in a tool-call check"
        if why:
            out["review"].append({**case, "needs_review": why})
            continue
        case.update(check="tool-call", expected=expected)
        if left:
            case["draft_note"] = ("arguments the log recorded but the check leaves out (nested, or "
                                  "holding text a check cannot carry): " + ", ".join(left))
        out["cases"].append(case)
    return out
