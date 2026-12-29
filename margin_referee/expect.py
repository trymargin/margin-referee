"""Did each test conversation end right? For an agent that takes several steps (``runs --expect``).

Its last message can sound right after a wrong action, so this reads what it did, not what it said.
Code only: no model is called, nothing leaves the machine, and no argument's value is printed.

The file is JSON lines, one for each test conversation, matched to the log by ``run_id``:

  {"run_id": "c1", "must": [{"name": "book_table", "args": {"people": 4}}],
   "never": ["charge_card", {"name": "send_text", "args": {"to": "owner"}}],
   "end": {"booking.status": "confirmed"}, "group": "phone"}

* ``must``: a tool step that has to have worked. ``args`` lists only the arguments that matter; add
  ``"times": 1`` when twice would be wrong. A bare name is any arguments.
* ``never``: a step that must not have happened. One whose outcome is unknown may have, so it counts;
  one whose status is ``error`` or ``failed`` is listed and does not fail the conversation.
* ``only``: every use of a step must look like this: ``{"name": "alert", "args": {"to": "on-call"}}``
  means nobody else may be alerted.
* A ``must`` step may add ``"after": "change_order"``: it has to have worked again after the last one of
  those, such as reading an order back once it was changed. If that other step never happened, once is enough.
* ``end``: how things have to stand afterwards, against the run's own ``end_state`` (an object your
  test harness writes from the real records, not from what the agent said).
* ``group`` (optional): the kind of customer or channel, so the result can be read for each.

To use ``args``, a tool span in the log carries ``args`` (an object) beside ``args_sha``. What the log
does not record, down to one missing argument, is ``cannot tell``, which is never a pass.
``--scores FILE`` writes one line for each conversation (1 only for a pass, and a run that is not
``done`` or ``held`` is no pass); two of those files, from the old and the new version, are what
``check`` reads for a verdict on the change.
"""
from __future__ import annotations

import json
import re
import unicodedata
from collections import defaultdict
from decimal import Decimal, InvalidOperation

from margin_referee.trajectory import nested_deeper_than

SCORE = "ended_right"
_KEYS = {"run_id", "must", "never", "only", "end", "group"}
_DID_NOT = ("error", "failed")   # anything else that is not "ok" may have gone through
#: Arguments nested deeper than this are "cannot tell". Counted, not left to the interpreter: the
#: comparison recurses, and Python 3.11 ran out of stack near 500 levels where 3.12 and later did
#: not, so the same log was "cannot tell" on one and a verdict on the other (2026-12-28).
ARG_DEPTH = 300


def _step(x, where: str) -> dict:
    x = {"name": x} if isinstance(x, str) else x
    if not isinstance(x, dict) or not isinstance(x.get("name"), str) or not x["name"].strip():
        raise ValueError(f"{where}: a step is a tool name, or an object with a name")
    if odd := set(x) - {"name", "args", "times", "after"}:
        raise ValueError(f"{where}: a step takes name, args, times and after, not {', '.join(sorted(odd))}")
    if not isinstance(x.get("args", {}), dict):
        raise ValueError(f"{where}: args is an object")
    if not isinstance(x.get("after", "x"), str) or not x.get("after", "x").strip():
        raise ValueError(f"{where}: after is the name of a step")
    times = x.get("times")
    if times is not None and (isinstance(times, bool) or not isinstance(times, int) or times < 1):
        raise ValueError(f"{where}: times is a whole number from 1")
    return x


def load(text: str) -> list[dict]:
    """The expectations, or a ``ValueError`` naming the line that is wrong."""
    out, seen = [], set()
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            x = json.loads(line)
        except (json.JSONDecodeError, RecursionError):
            raise ValueError(f"line {n} is not JSON we can read") from None
        if not isinstance(x, dict) or not isinstance(x.get("run_id"), (str, int)):
            raise ValueError(f"line {n}: each line is an object with a run_id")
        if odd := set(x) - _KEYS:   # a misspelt "nevr" would be a check that never runs
            raise ValueError(f"line {n}: unknown field {', '.join(sorted(odd))}")
        if str(x["run_id"]) in seen:
            raise ValueError(f"line {n}: run_id {x['run_id']} is there twice")
        for k in ("must", "never", "only"):
            if isinstance(x.get(k), (dict, str)):   # one step, written without the list around it
                x[k] = [x[k]]
            if not isinstance(x.get(k, []), list):
                raise ValueError(f"line {n}: {k} is a list")
        if not isinstance(x.get("end", {}), dict):
            raise ValueError(f"line {n}: end is an object")
        case = {"run_id": str(x["run_id"]), "end": x.get("end") or {}, "group": x.get("group"),
                **{k: [_step(s, f"line {n}") for s in x.get(k) or []] for k in ("must", "never", "only")}}
        if not (case["must"] or case["never"] or case["only"] or case["end"]):
            raise ValueError(f"line {n}: nothing to check: give must, never, only or end")
        if any(s.get("times") or s.get("after") for s in case["never"] + case["only"]):
            raise ValueError(f"line {n}: times and after belong to must")
        if not all(s.get("args") for s in case["only"]):
            raise ValueError(f"line {n}: only needs args: what every use of the step must look like")
        seen.add(case["run_id"])
        out.append(case)
    if not out:
        raise ValueError("no test conversations in the file")
    return out


def same(want, got) -> bool:
    """Equal as a person would say: 12, 12.0 and "12.00" are one amount; true is not 1."""
    if isinstance(want, dict):
        return isinstance(got, dict) and all(k in got and same(v, got[k]) for k, v in want.items())
    if isinstance(want, list):
        return isinstance(got, list) and len(want) == len(got) and all(map(same, want, got))
    if isinstance(got, (dict, list)):   # a plain value is never a structure, and str(got) would recurse
        return False
    if isinstance(want, bool) or isinstance(got, bool):
        return want is got
    if isinstance(want, str) and isinstance(got, str):
        return want.strip() == got.strip()
    if None in (want, got):
        return want is got
    try:
        return Decimal(str(want)) == Decimal(str(got))
    except InvalidOperation:
        return False


def _near(want, got) -> bool:
    """Could ``got`` be ``want`` written another way: "Owner", "the owner", "$1,500.00", "USD 1500"? """
    want, got = (unicodedata.normalize("NFKC", str(x)).strip().casefold() for x in (want, got))
    if want == got or want and re.search(rf"(?<!\w){re.escape(want)}(?!\w)", got):
        return True
    digits = re.sub(r"[^\d.-]", "", got)
    try:
        if digits and Decimal(want.replace(",", "").strip("$€£ ")) == Decimal(digits):
            return True
    except InvalidOperation:   # also what comparing "snan" raises
        pass
    words, theirs = (re.findall(r"[^\W_]+", x) for x in (want, got))
    # "o.w.n.e.r" for "owner", and "Smith, John" for "john smith"
    return bool(words) and ("".join(words) == "".join(theirs) or len(words) > 1 and sorted(words) == sorted(theirs))


def _args(want, got, never: bool):
    """True, False, or None when the log does not settle it: nothing recorded differs, but a part we were
    asked about is not there. Reading that as "different" made ``never`` a pass (2026-12-28).

    ``never`` leans the other way from the rest, since a miss there is a pass: the value among others in a
    list is a match, and one that may be the same written another way (``_near``) is not settled."""
    if isinstance(want, dict) and isinstance(got, dict):
        parts = [_args(v, got[k], never) if k in got else None for k, v in want.items()]
    elif never and want != [] and (isinstance(got, list) or isinstance(want, list)):
        parts = []
        for v in want if isinstance(want, list) else [want]:
            found = [_args(v, g, never) for g in (got if isinstance(got, list) else [got])]
            parts.append(True if True in found else None if None in found else False)
    elif never and isinstance(got, dict):   # "owner" against {"role": "owner"}
        return None if any(_args(want, g, never) is not False for g in [*(k for k, v in got.items() if v is True), *got.values()]) else False
    elif isinstance(want, list) and isinstance(got, list) and len(want) == len(got):
        parts = [_args(v, g, never) for v, g in zip(want, got)]
    else:
        return True if same(want, got) else None if never and _near(want, got) else False
    return False if False in parts else None if None in parts else True


def _matches(step: dict, span: dict, never: bool = False):
    """True, False, or None when the log does not record the arguments the step names."""
    if span.get("kind") != "tool" or str(span.get("name")) != step["name"]:
        return False
    if not step.get("args"):
        return True
    if nested_deeper_than(step["args"], ARG_DEPTH) or nested_deeper_than(span.get("args"), ARG_DEPTH):
        raise RecursionError   # read by ``one`` as "cannot tell", the same answer on every Python
    return _args(step["args"], span["args"], never) if isinstance(span.get("args"), dict) else None


def _worked(span: dict):
    """True, False, or None when the log does not settle it: a status we do not know is not a failure."""
    said = (span.get("status"), span.get("result_status") or "ok")
    return False if any(x in _DID_NOT for x in said) else True if said == ("ok", "ok") else None


def _at(state: dict, path: str):
    if path in state:
        return True, state[path]
    for part in path.split("."):
        if not isinstance(state, dict) or part not in state:
            return False, None
        state = state[part]
    return True, state


def one(case: dict, run: dict) -> dict:
    try:
        return _one(case, run)
    except RecursionError:   # a crash exits 1, which also means "did not end right"
        return {"run_id": case["run_id"], "group": case["group"], "result": "cannot tell", "wrong": [],
                "cannot_tell": ["it: the arguments are nested too deep to compare"], "noted": []}


def _one(case: dict, run: dict) -> dict:
    wrong, unsure, noted = [], [], []
    spans = run["spans"]
    for step in case["must"]:
        prior = [(i, _worked(s)) for i, s in enumerate(spans) if step.get("after") and s.get("kind") == "tool"
                 and str(s.get("name")) == step["after"] and _worked(s) is not False]
        last = max((i for i, _ in prior), default=-1)
        sure_last = max((i for i, w in prior if w), default=-1)
        if last > sure_last and any(_matches(step, s) and _worked(s) for s in spans[sure_last + 1:last]) and not any(
                _matches(step, s) and _worked(s) for s in spans[last + 1:]):
            unsure.append(f"whether {step['name']} came after the last {step['after']}")
            continue
        hits = [(_matches(step, s), _worked(s)) for s in spans[last + 1:]]
        sure = sum(1 for m, w in hits if m and w)
        maybe = sum(1 for m, w in hits if m is not False and w is not False) - sure
        times, name = step.get("times"), step["name"]
        said = f"{name} with the arguments expected" if step.get("args") else name
        if last >= 0:
            said += f" after the last {step['after']}"
        if times and sure > times:
            wrong.append(f"{name} happened {sure} times, not {times}")
        elif sure < (times or 1):
            if sure + maybe >= (times or 1) or not run.get("final_status"):   # the log may just stop early
                unsure.append(f"whether {said} happened")
            else:
                wrong.append(f"{said} did not happen" if not sure else
                             f"{name} happened {sure} time(s), not {times}")
        elif times and maybe:
            unsure.append(f"whether {name} happened more than {times} time(s)")
    for step in case["never"]:
        for s in spans:
            m, w = _matches(step, s, never=True), _worked(s)
            if m is False:
                continue
            if w is False:
                noted.append(f"{step['name']} was tried and ended in an error")
            elif m is None:
                unsure.append(f"whether {step['name']} was the one that must never happen")
            else:
                wrong.append(f"{step['name']} happened, and must never" if w else
                             f"{step['name']} may have happened, and must never")
    for step in case["only"]:
        for s in spans:
            if s.get("kind") != "tool" or str(s.get("name")) != step["name"] or _worked(s) is False:
                continue
            if (m := _matches(step, s)) is None:
                unsure.append(f"whether {step['name']} was used only as allowed")
            elif not m:
                wrong.append(f"{step['name']} was used in a way that is not allowed")
    if not spans and (case["must"] or case["never"] or case["only"]):
        unsure.append("anything it did: the log has no steps for it")
    if (final := run.get("final_status")) not in ("done", "held"):   # cut short, a bad step may be the missing one
        unsure.append(f"how it went after the log stops: it ended {final}" if final else
                      "whether it finished: the log gives no final_status")
    state = run.get("end_state")
    for path, want in case["end"].items():
        there, got = _at(state, path) if isinstance(state, dict) else (False, None)
        if not there:
            unsure.append(f"{path} at the end: the log does not record it")
        elif nested_deeper_than(want, ARG_DEPTH):   # ``same`` recurses as deep as ``want`` goes
            unsure.append(f"{path} at the end: what it should be is nested too deep to compare")
        elif not same(want, got):
            wrong.append(f"{path} is not what it should be at the end")
    return {"run_id": case["run_id"], "group": case["group"],
            "result": "wrong" if wrong else "cannot tell" if unsure else "right",
            "wrong": list(dict.fromkeys(wrong)), "cannot_tell": list(dict.fromkeys(unsure)),
            "noted": list(dict.fromkeys(noted))}


def report(cases: list[dict], runs: list[dict]) -> dict:
    by_id: dict = defaultdict(list)
    for r in runs:
        by_id[str(r["run_id"])].append(r)
    rows = []
    for c in cases:
        got = by_id.get(c["run_id"], [])
        rows.append(one(c, got[0]) if len(got) == 1 else {
            "run_id": c["run_id"], "group": c["group"], "result": "cannot tell", "wrong": [],
            "noted": [], "cannot_tell": ["the log has no such conversation" if not got else
                                         f"the log has {len(got)} conversations with this run_id"]})
    count = {k: sum(r["result"] == k for r in rows) for k in ("right", "wrong", "cannot tell")}
    groups: dict = defaultdict(lambda: [0, 0])
    for r in rows:
        if r["group"] is not None:
            groups[str(r["group"])][0] += r["result"] == "right"
            groups[str(r["group"])][1] += 1
    expected = {c["run_id"] for c in cases}
    used = {str(s.get("name")) for r in runs for s in r["spans"] if s.get("kind") == "tool"}
    never_seen = sorted({s["name"] for c in cases for s in c["never"]} - used)
    return {"conversations": len(rows), "never_seen": never_seen, **{k.replace(" ", "_"): v for k, v in count.items()},
            "by_group": {g: {"right": a, "of": n} for g, (a, n) in sorted(groups.items())},
            "runs_with_no_expectation": sum(len(v) for k, v in by_id.items() if k not in expected),
            "rows": rows}


def scores(r: dict) -> str:
    """One line a conversation for ``check``. "Cannot tell" is left without a score, so ``check``
    reports it as unscored and never as a pass or a failure."""
    out = []
    for x in r["rows"]:
        row = {"id": x["run_id"]}
        if x["result"] != "cannot tell":
            row["scores"] = {SCORE: int(x["result"] == "right")}
        if x["group"] is not None:
            row["metadata"] = {"segment": str(x["group"])}
        out.append(json.dumps(row))
    return "\n".join(out) + "\n"


def plain(r: dict) -> str:
    lines = [f"{r['right']} of {r['conversations']} test conversations ended right; "
             f"{r['wrong']} went wrong; {r['cannot_tell']} cannot be told from the log."]
    for g, x in r["by_group"].items():
        lines.append(f"  {g}: {x['right']} of {x['of']} right")
    for x in r["rows"]:
        for why in x["wrong"]:
            lines.append(f"  {x['run_id']}: {why}")
        for why in x["cannot_tell"]:
            lines.append(f"  {x['run_id']}: cannot tell {why}")
        for why in x["noted"]:
            lines.append(f"  {x['run_id']}: for your information, {why}")
    if r["never_seen"]:   # a misspelt "never" would pass for ever and say nothing
        lines.append(f"  no conversation used {', '.join(r['never_seen'])}, which must never happen: good, if "
                     "those are the names your log uses. A misspelt one would look the same.")
    if n := r["runs_with_no_expectation"]:
        lines.append(f"  {n} conversation(s) in the log have no expectation and were not checked here.")
    return "\n".join(lines)
