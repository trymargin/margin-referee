"""Turn a person's edits and rejections into test cases, on your own machine (``corrections``).

An owner who changes a total from 41.20 to 412.00 has said what was wrong and what is right. This
keeps both, so the next version of the agent is tested on it. No model is called, nothing leaves the
machine, nobody is asked anything, and the report prints counts and field names, never a value.

The input is JSON lines, one for each decision, written by you from your own records:

  {"id": "p1/total", "shop": "s1", "decision": "edited", "field": "total", "input": "the bill's text",
   "before": "41.20", "after": "412.00", "at": "2026-12-20"}

``decision`` is ``approved``, ``edited`` or ``rejected`` (give ``why`` if they said). ``"batch": true``
marks one tap that approved many: nobody read those, so they are left out. ``group`` is optional.

It writes to ``--out`` (a folder it closes to other users and to git):

* ``must_pass.jsonl``: what the person ended with after an edit.
* ``approved.jsonl``: what they approved as it was. Weak proof: people miss most mistakes in work they
  only approve, so a grader that fails one of these may be right. Never used as a right answer.
* ``must_fail.jsonl``: what the agent had written, where the change was one of fact: a number, a
  date, something left out, something that should have been blank; and every rejection.
  Give ``input``, all the agent was shown: a new fact that is not in it goes to ``look.jsonl`` as
  ``"not_in_input"``. The agent could not have known it, so it is a missing input, not a wrong answer.
* ``look.jsonl``: changed words where code cannot tell taste from a mistake. Your agent sorts these.
* ``kept_back.jsonl``: one sure case in five, for a last check only. An agent that reads these while it
  works on a fix has used them up.

Run your own grader over the first two and give its scores to ``controls``: a grader that passes what
an owner had to correct cannot see that mistake.

ONE SHOP AT A TIME. With more than one ``shop`` in the file it stops until ``--shop`` names one, so one
customer's papers never test another's. Every case has a ``delete_by`` date (``--keep-days``, 90 unless
you say); each run removes the ones past it, so a copy never outlives the record it came from.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
from collections import Counter
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from functools import lru_cache

FILES = ("must_pass", "approved", "must_fail", "look", "kept_back")
DECISIONS = ("approved", "edited", "rejected")
_NUM = re.compile(r"(?:(?<![\w-])-)?\d[\d,]*(?:\.\d+)?")   # the dash in 2026-12-03 is not a minus
#: 1.200,50 or 1,5: written the European way, or a slip. Not ours to say which.
_COMMA_CENTS = re.compile(r"\.\d+,|,\d{1,2}(?!\d)")
_MONEY = "$€£¥"
_UNITS = frozenset("am pm mg g kg lb lbs oz ml l gal cm m km mm in ft yd mi min mins hour hours day days week weeks month "
                   "months year years dozen each case cases box boxes usd eur gbp cad".split())
_SPELLED = frozenset("zero one two three four five six seven eight nine ten eleven twelve".split())


def _number(x):
    if isinstance(x, bool) or x is None or "_" in str(x) or _COMMA_CENTS.search(str(x)):
        return None
    try:
        got = Decimal(re.sub(rf"^\s*[{_MONEY}]|,", "", str(x)).strip())
        return got if got.is_finite() else None
    except InvalidOperation:
        return None


def _blank(x) -> bool:
    return x is None or (isinstance(x, (str, list, dict)) and not (x.strip() if isinstance(x, str) else x))


def _words(x) -> str:
    return " ".join(re.sub(rf"[^\w\s%{_MONEY}]", " ", str(x)).lower().split())


def _money(x) -> set:
    return set(str(x)) & set(_MONEY)


def kind(before, after) -> str:
    """What changed: ``nothing``, ``wording`` (case, spacing or punctuation only), a change of fact
    (``left out``, ``should be blank``, ``number``, ``number in the text``, ``value``), or ``words``:
    code cannot call it a mistake or a matter of taste, or it may be one thing written two ways."""
    if _blank(before) and _blank(after):
        return "nothing"
    if _blank(before) or _blank(after):
        return "left out" if _blank(before) else "should be blank"
    if isinstance(before, bool) or isinstance(after, bool):   # true equals 1 in Python, not in a record
        return "nothing" if before is after else "value"
    if type(before) is type(after) and isinstance(before, (list, dict)):
        return _nested(before, after)
    if before == after:
        return "nothing"
    if _money(before) and _money(after) and _money(before) != _money(after):
        return "value"   # $5 is not 5 euros
    a, b = _number(before), _number(after)
    if a is not None and b is not None:
        return "nothing" if a == b else "number"
    if isinstance(before, (list, dict)) or isinstance(after, (list, dict)):
        return "value"
    return _text(str(before), str(after))


def _nested(before, after) -> str:
    if isinstance(before, dict):
        kinds = {kind(before.get(k), after.get(k)) for k in {*before, *after}}
    elif len(before) == len(after):
        kinds = {kind(x, y) for x, y in zip(before, after)}
        if kinds - {"nothing", "wording"} and sorted(map(repr, before)) == sorted(map(repr, after)):
            return "words"   # the same things in another order: that may matter, and may not
    else:
        return "value"
    return ("nothing" if kinds <= {"nothing"} else "wording" if kinds <= {"nothing", "wording"} else
            "words" if kinds <= {"nothing", "wording", "words"} else "value")


def _text(before: str, after: str) -> str:
    was, now = _words(before), _words(after)
    changed = set(was.split()) ^ set(now.split())
    if changed & _SPELLED or len({w for w in changed if w in _UNITS}) > 1 and any(w.isdigit() for w in changed):
        return "words"   # 5 and five, 1 kg and 1000 g: perhaps one thing written two ways
    nums = [[_number(n) if _number(n) is not None else n for n in _NUM.findall(x)] for x in (before, after)]
    if nums[0] == nums[1]:
        if was == now:
            return "wording"
        gone, new = set(was.split()) - set(now.split()), set(now.split()) - set(was.split())
        return "value" if gone and new and gone | new <= _UNITS else "words"   # 10 AM to 10 PM
    if _COMMA_CENTS.search(before) or _COMMA_CENTS.search(after):
        return "words"
    if _NUM.sub("#", before) != _NUM.sub("#", after) and re.sub(r"\D", "", before) and not (
            re.search(r"\d\.\d|(?<![\w-])-\d", before + " " + after)) and (
            sorted(re.findall(r"\d+", before)) == sorted(re.findall(r"\d+", after))
            or re.sub(r"\D", "", before) == re.sub(r"\D", "", after)):
        return "words"   # 12/03/2026 and 2026-12-03, 555-0100 and 5550100: perhaps one thing written two ways
    return "number in the text"   # an amount, a date, a quantity, or two of them the wrong way round


#: A date (a four-digit year, or three short parts with / or -) or a phone number: one thing, whose parts are not amounts.
_DATED = re.compile(r"(?<![\d.])(?:\d{4}([-/.])\d{1,2}\1\d{1,2}|\d{1,2}([-/.])\d{1,2}\2\d{4}|\d{1,2}([-/])\d{1,2}\3\d{2}"
                    r"|\(?\d{3}\)?[-. ]?\d{3}[-. ]\d{4}|\d{3}[-. ]\d{4})(?!\d)")
_COUNT = {w: Decimal(i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}


@lru_cache(maxsize=256)   # every field of one bill has the same input
def _facts(text: str) -> tuple[set, list]:
    """The amounts in ``text``, and each date or phone number as (its parts in order of size, its digits run together)."""
    dated = [(tuple(sorted(map(int, re.findall(r"\d+", d)))), re.sub(r"\D", "", d))
             for d in (m[0] for m in _DATED.finditer(text))]
    rest = _DATED.sub(" ", text)
    has = {_number(n) for n in re.findall(r"(?<![\w.,-])-?\d[\d,]*(?:\.\d+)?(?![\w]|[.,]\d)", rest)}
    has |= {Decimal(n.replace(".", "").replace(",", ".")) for n in re.findall(r"(?<![\w.,])\d{1,3}(?:\.\d{3})*,\d{1,2}(?!\d)", rest)}
    return has - {None} | {_COUNT[w] for w in _words(rest).split() if w in _COUNT}, dated


def _in_input(after, given) -> bool:
    """Whether the corrected fact can be found in what the agent was shown. True when nothing says otherwise."""
    if given is None or isinstance(after, (list, dict)) or _blank(after):
        return True
    given = given if isinstance(given, str) else json.dumps(given, ensure_ascii=False)
    (want, when), (has, dated) = _facts(str(after)), _facts(given)
    if not (want or when):
        return f" {_words(after)} " in f" {_words(given)} "
    parts, runs = {d[0] for d in dated}, {d[1] for d in dated} | set(re.findall(r"\d{7,}", given))
    return all(n in has or str(n) in runs for n in want) and all(d[0] in parts or d[1] in runs for d in when)


def load(text: str, shop: str = "") -> list[dict]:
    """The decisions of one shop, or a ``ValueError`` that says what to change."""
    rows, seen, shops = [], set(), set()
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            x = json.loads(line)
        except (json.JSONDecodeError, RecursionError):
            raise ValueError(f"line {n} is not JSON we can read") from None
        if not isinstance(x, dict) or not isinstance(x.get("id"), (str, int)) or not str(x["id"]).strip():
            raise ValueError(f"line {n}: each line is an object with an id")
        if x.get("decision") not in DECISIONS:
            raise ValueError(f"line {n}: decision is approved, edited or rejected")
        if x["decision"] == "edited" and not {"before", "after"} <= set(x):
            raise ValueError(f"line {n}: an edit needs before and after")
        if x["decision"] != "edited" and "before" not in x:
            raise ValueError(f"line {n}: before is what the agent had written")
        try:
            x["at"] = date.fromisoformat(str(x.get("at"))[:10])
        except ValueError:
            raise ValueError(f"line {n}: at is the day of the decision, like 2026-12-20") from None
        shops.add(str(x.get("shop") or ""))
        if shop and str(x.get("shop") or "") != shop:
            continue
        if str(x["id"]) in seen:
            raise ValueError(f"line {n}: id {x['id']} is there twice")
        seen.add(str(x["id"]))
        rows.append(x)
    if not shop and len(shops) > 1:
        raise ValueError(f"the file holds {len(shops)} shops. Name one with --shop: one customer's papers never test another's")
    if not rows:
        raise ValueError(f"no decisions for shop {shop}" if shop else "no decisions in the file")
    return rows


def _kept_back(x: dict) -> bool:
    return int(hashlib.sha256(str(x["id"]).encode()).hexdigest(), 16) % 5 == 0


def build(rows: list[dict], today: date, keep_days: int = 90) -> tuple[dict, dict]:
    """``(files, report)``. The report holds counts and field names only."""
    files: dict = {f: [] for f in FILES}
    changed, skipped = Counter(), Counter()
    for x in rows:
        until = x["at"] + timedelta(days=keep_days)
        if until < today:
            skipped["past their delete-by date"] += 1
            continue
        if x.get("batch"):
            skipped["approved in a batch, so nobody read them"] += 1
            continue
        k = kind(x["before"], x["after"]) if x["decision"] == "edited" else x["decision"]
        if k == "nothing":
            skipped["edits that changed nothing"] += 1
            continue
        same = {"id": str(x["id"]), "decided": x["at"].isoformat(), "delete_by": until.isoformat(),
                **{f: x[f] for f in ("shop", "field", "input", "group") if x.get(f) is not None}}
        right = {**same, "output": x["before"] if k == "approved" else x.get("after"), "should": "pass"}
        wrong = {**same, "output": x["before"], "should": "fail", "changed": k,
                 **({"why": x["why"]} if x.get("why") else {})}
        unknown = k not in ("approved", "wording", "words", "rejected", "should be blank") and not _in_input(
            x["after"], x.get("input"))
        if unknown:
            wrong["not_in_input"] = True
        if k not in ("approved", "wording"):
            changed[x["field"] if isinstance(x.get("field"), str) and x["field"] else "the whole answer",
                    "a fact the agent was not given" if unknown else k] += 1
        if _kept_back(x) and k not in ("approved", "words") and not unknown:   # only what is sure makes a last check
            files["kept_back"] += [right] if k == "wording" else [wrong] if k == "rejected" else [right, wrong]
        elif k in ("approved", "wording"):
            files["approved" if k == "approved" else "must_pass"].append(right)
        elif k == "rejected":
            files["must_fail"].append(wrong)
        else:
            if not unknown:
                files["must_pass"].append(right)
            files["look" if k == "words" or unknown else "must_fail"].append(wrong)
    return files, {"decisions": len(rows), "files": {f: len(v) for f, v in files.items()},
                   "changed": [{"field": f, "what": k, "times": n} for (f, k), n in changed.most_common()],
                   "left_out": dict(skipped)}


def _kept(p: pathlib.Path) -> list[dict]:
    """The cases an earlier run wrote, or a ``ValueError`` that names the damaged line, never its words."""
    out = []
    for n, line in enumerate(p.read_text(encoding="utf-8").splitlines() if p.exists() else [], 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
            date.fromisoformat(r["delete_by"]), date.fromisoformat(r["decided"])
            if not isinstance(r["id"], str) or not isinstance(r.get("shop") or "", (str, int)):
                raise ValueError
        except (ValueError, TypeError, KeyError, RecursionError):
            raise ValueError(f"{p} line {n} is damaged. Delete the folder and run this again from your records") from None
        out.append(r)
    return out


def write(files: dict, rows_read: list[dict], out: str, today: date, keep_days: int = 90) -> dict:
    """Add the new cases to the folder. A decision read again replaces what it said before, whatever it says
    now; a case past its date is removed, and a shorter ``keep_days`` counts for the old ones too."""
    d = pathlib.Path(out)
    read = {(r.get("shop"), str(r["id"])) for r in rows_read}
    held, removed, shops = {}, 0, set()
    for f in FILES:
        rows = []
        for r in _kept(d / f"{f}.jsonl"):
            until = min(date.fromisoformat(r["delete_by"]), date.fromisoformat(r["decided"]) + timedelta(days=keep_days))
            if until < today:
                removed += 1
            elif (r.get("shop"), r["id"]) not in read:
                rows.append({**r, "delete_by": until.isoformat()})
        held[f] = rows + files[f]
        shops |= {str(r.get("shop") or "") for r in held[f]}
    if len(shops) > 1:   # nothing is written until every file is known to be one shop's
        raise ValueError(f"{out} already holds another shop's cases: use one folder for each shop")
    d.mkdir(parents=True, exist_ok=True)
    os.chmod(d, 0o700)
    (d / ".gitignore").write_text("*\n", encoding="utf-8")   # a customer's papers never reach a repository
    for f, rows in held.items():
        p = d / f"{f}.jsonl"
        tmp = p.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
        os.replace(tmp, p)
    return {"held": {f: len(rows) for f, rows in held.items()}, "removed": removed}


def plain(r: dict) -> str:
    n = r["files"]
    lines = [f"{r['decisions']} decisions read: {n['must_pass']} right answers, {n['must_fail']} known mistakes, "
             f"{n['look']} to sort, {n['approved']} approved as they were (weak proof), {n['kept_back']} kept back for a last check."]
    lines += [f"  {c['field']}: {c['what']}, {c['times']} time(s)" for c in r["changed"]]
    lines += [f"  left out: {n} {why}" for why, n in r["left_out"].items()]
    if r.get("removed"):
        lines.append(f"  removed: {r['removed']} past their delete-by date")
    if n["must_fail"]:
        lines.append("  next: run your grader over must_pass.jsonl and must_fail.jsonl, then `margin-referee controls`")
    return "\n".join(lines)


def today_utc() -> date:
    from datetime import timezone
    return datetime.now(timezone.utc).date()
