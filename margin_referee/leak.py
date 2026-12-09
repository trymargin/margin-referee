"""Does a proposed change teach to the test? Flag case-specific values the diff writes in.

The easiest way for an agent to pass an eval is to put the eval into the fix: the exact item,
quantity, ZIP code or expected answer. The case passes and the change helps nobody else (Ramp's
browser-agent optimizer rejects any edit that names the case's item, quantity or address for this
reason). This reads a unified diff and the case file and lists every value from a case's input or
expected answer that appears on an ADDED line. Free, runs nothing.

What counts as a case-specific value:
* a token holding a digit, 3+ characters (a ZIP, a SKU, an order number, "12.50");
* a quoted phrase in the case's user input;
* the case's expected answer, when it is a short label (not a long free-text judgement).
A value found in at least half the cases is shared boilerplate (a product name, a format) and is
skipped, so the list stays about values that identify one case.
"""
from __future__ import annotations

import re
from collections import defaultdict

from margin_referee import cases as _cases

_ID_TOKEN = re.compile(r"[A-Za-z0-9][\w.\-/]*\d[\w.\-/]*|\d[\w.\-/]*")
_QUOTED = re.compile(r"[\"“']([^\"”']{4,60})[\"”']")
_MIN_LEN = 3


def _text(messages) -> str:
    out = []
    for m in messages or []:
        if isinstance(m, dict) and m.get("role") in ("user", None):
            c = m.get("content")
            if isinstance(c, str):
                out.append(c)
            elif isinstance(c, list):
                out.extend(p.get("text", "") for p in c if isinstance(p, dict))
    return "\n".join(out)


def literals(case) -> set:
    """The values that identify ``case``: id-like tokens, quoted phrases, its short label."""
    text = _text(case.messages)
    found = {t.strip(".,;:/") for t in _ID_TOKEN.findall(text)}
    found |= {q.strip() for q in _QUOTED.findall(text)}
    for want in [case.value, *(v for _, v in case.also)]:
        if want and len(want) <= _cases.LABEL_MAX_CHARS and case.check in (
                "equals", "icontains", "contains"):
            found.add(want.strip())
    return {f for f in found if len(f) >= _MIN_LEN}


def added_lines(diff: str) -> list:
    """(line number in the diff, text) of every added line, skipping file headers."""
    return [(i, line[1:]) for i, line in enumerate(diff.splitlines(), 1)
            if line.startswith("+") and not line.startswith("+++")]


def report(diff: str, case_text: str) -> dict:
    parsed = _cases.parse(case_text)
    per_case = {c.id: literals(c) for c in parsed.cases}
    seen = defaultdict(int)
    for vals in per_case.values():
        for v in {v.lower() for v in vals}:
            seen[v] += 1
    common = {v for v, n in seen.items() if per_case and n >= max(2, len(per_case) / 2)}
    added = added_lines(diff)
    hits = []
    for cid, vals in per_case.items():
        for v in sorted(vals):
            if v.lower() in common:
                continue
            pat = re.compile(r"(?<![\w])" + re.escape(v) + r"(?![\w])", re.I)
            for ln, text in added:
                if pat.search(text):
                    hits.append({"case": cid, "value": v, "diff_line": ln,
                                 "text": text.strip()[:160]})
    return {"cases": len(per_case), "added_lines": len(added), "hits": hits,
            "skipped_as_common": sorted(common)}
