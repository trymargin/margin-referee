"""Can the grader fail? Break answers it passes, one thing at a time, and see what it notices.

``audit`` reads the cases and ``controls`` grades wrong answers you wrote. This writes the wrong
answers itself, from answers your grader already passes, so it finds the fields nobody thought
to check: a grader can report every case right and never have looked at the price.

Input: JSON lines, one saved answer each: ``{"id", "output", ...}``. ``output`` is JSON (an
object or a list) or text; every other key (``expected``, ``input``) is handed to the grader
untouched. The grader is a command. It gets the same rows as JSON lines on stdin, each with a
``row`` number added, and prints one line per row: ``{"row": 0, "passed": true}``.

No model is called and nothing leaves the machine, unless your grader does that itself.
It tests the grader, never the model that wrote the answers.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shlex
import signal
import subprocess
import tempfile
import time
from collections import defaultdict
from datetime import date, timedelta
from typing import Any, Callable, Iterator

from margin_referee import stats

_ISO = re.compile(r"(\d{4})-(\d\d)-(\d\d)")
_NUM = re.compile(r"(?<![\w.,/-])\d(?:[\d,]*\d)?(?:\.\d+)?(?![\w/-])")
_DAY = re.compile(r"\b((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.? )(\d{1,2})\b")
_NOT = re.compile(r"\b(?:not|never)\s+|\b(?:can|won)['’]t\b|\bcannot\b|n['’]t\b", re.I)
#: "Hi Dana,", "Dear Ms. Ortiz:" or "Hello Bay Street Dental,": capitalised words, then punctuation
#: or a new line. "Hello, I can help" and "Dear Hiring Manager," name nobody, and a grader that
#: passes them is right, so any word of _NOBODY means no name. A missed plant costs less than a good
#: grader blamed.
_HELLO = re.compile(
    r"\A\s*(?:hi|hello|hey|dear|good (?:morning|afternoon|evening))[ ,]+"
    r"(?:(?:mr|mrs|ms|mx|dr|prof)\.?[ ]+)?"
    r"(?-i:([^\W\d_a-z][\w’'.-]*(?:[ ](?:&[ ])?[^\W\d_a-z][\w’'.-]*){0,4}))"
    r"(?=[ \t]*(?:[,:!\u2014\u2013\r\n]|\Z))", re.I)
_NOBODY = frozenset(
    "there all team everyone everybody sir sirs madam both folks guys again thanks i valued customer "
    "customers client clients member members parent parents resident residents applicant applicants "
    "candidate guest guests professor support sales billing accounts hiring manager department office "
    "admissions committee staff owner homeowner tenant tenants patient patients student students user "
    "subscriber reader friend friends neighbor neighbors colleague colleagues happy merry world "
    "thank sorry yes no good account holder policyholder cardholder vendor supplier partner partners "
    "donor volunteer volunteers director editor human resources traveler shopper families family gang "
    "y'all buddy boss mom dad great sure absolutely congratulations welcome unfortunately "
    "colleagues".split())
#: A plain list, "5, 6 and 7", "$5 or $10": the order of its items says nothing. The gaps are
#: bounded and it never starts inside a number, so a page of digits stays quick.
_N = r"[$€£]?\d(?:[\d,]*\d)?(?:\.\d+)?"
_JOIN = r"\s{0,2},?\s{0,2}(?:and|or|&)\s{1,2}"
_LIST = re.compile(rf"(?<![\d.,])(?:{_N}(?:\s?,\s{{1,2}}{_N}){{2,}}(?:{_JOIN}{_N})?"
                   rf"|{_N}(?:\s?,\s{{1,2}}{_N})?{_JOIN}{_N})")
#: The most a command may print, on stdout or stderr.
MOST_OUTPUT = 64_000_000
_NAMES = ("Jordan", "Morgan")
_OTHER, _POLITE = "something else entirely", "Thank you for your message. We will be in touch soon."


def _digit(s: str) -> str | None:
    """The last digit changed: 10422 becomes 10423."""
    i = next((i for i in range(len(s) - 1, -1, -1) if s[i].isdigit()), None)
    return None if i is None else s[:i] + str((int(s[i]) + 1) % 10) + s[i + 1:]


def _leaf(v: Any) -> Iterator[tuple[str, Any]]:
    """Every way one value is broken: (what was done, the new value)."""
    if v is None:
        yield "filled in when it was empty", _OTHER
        return
    if isinstance(v, bool):
        yield "flipped", not v
    elif isinstance(v, (int, float)):
        yield "slightly off", v + 1 if isinstance(v, int) else round(v + 0.02, 6)
        yield "ten times too big", v * 10 if v else 10
    elif isinstance(v, str) and v:
        if m := _ISO.fullmatch(v):
            y, mo, d = m.groups()
            try:
                day = date.fromisoformat(v)   # 9999-12-31, "no end date", has no day after it
                yield "one day off", (day + timedelta(days=-1 if day == date.max else 1)).isoformat()
                if mo != d and int(d) <= 12:
                    yield "day and month swapped", f"{y}-{d}-{mo}"
            except ValueError:
                yield "replaced", _OTHER   # 2026-13-40: not a date, so treat it as text
        else:
            if (x := _digit(v)) is not None:
                yield "one digit off", x
            yield "replaced", _OTHER
    if v not in ("", [], {}):
        yield "left empty", None


def _walk(v: Any, path: str, pick: int) -> Iterator[tuple[str, str, Callable[[Any], None]]]:
    """(field, change, edit) for one JSON answer. ``pick`` chooses which list item is broken, so
    across answers a grader that only reads the first line item does not look thorough."""
    items = v.items() if isinstance(v, dict) else []
    for k, x in items:
        name = f"{path}.{k}" if path else str(k)
        if isinstance(x, dict) and x:
            for f, c, e in _walk(x, name, pick):
                yield f, c, (lambda o, e=e, k=k: e(o[k]))
        elif isinstance(x, list) and x:
            yield name, "one item dropped", (lambda o, k=k: o[k].pop())
            yield name, "left empty", (lambda o, k=k: o.__setitem__(k, []))
            for f, c, e in _items(x, name, pick):
                yield f, c, (lambda o, e=e, k=k: e(o[k]))
        elif not isinstance(x, (dict, list)):
            for c, new in _leaf(x):
                yield name, c, (lambda o, k=k, new=new: o.__setitem__(k, new))


def _items(xs: list, name: str, pick: int) -> Iterator[tuple[str, str, Callable[[Any], None]]]:
    i = pick % len(xs)
    if isinstance(xs[i], dict):
        for f, c, e in _walk(xs[i], f"{name}[]", pick):
            yield f, c, (lambda o, e=e: e(o[i]))
    elif not isinstance(xs[i], list):
        for c, new in _leaf(xs[i]):
            yield f"{name}[]", c, (lambda o, new=new: o.__setitem__(i, new))


def _swaps(t: str, nums: list) -> list[tuple[re.Match, re.Match]]:
    """Pairs of numbers whose swap changes what the text says: the first number with the first that
    differs from it, then neighbours. Not 1,000 with 1000.0, and not two items of one list."""
    lists = [m.span() for m in _LIST.finditer(t)]
    value = [float(m.group().replace(",", "")) for m in nums]
    home, k = [], 0   # which list each number sits in, if any
    for m in nums:
        while k < len(lists) and lists[k][1] <= m.start():
            k += 1
        home.append(k if k < len(lists) and lists[k][0] <= m.start() else -1 - len(home))

    def differ(a, b):
        return value[a] != value[b] and home[a] != home[b]
    n = len(nums)
    first = next(((0, b) for b in range(1, n) if differ(0, b)), None)
    pairs = [(a, a + 1) for a in range(n - 1) if differ(a, a + 1)]
    chosen = [first] if first else pairs[:1]
    return [(nums[a], nums[b]) for a, b in chosen + [p for p in pairs if p not in chosen][:2]]


def _text(t: str, plant: list[str]) -> Iterator[tuple[str, str]]:
    yield "no answer at all", ""
    yield "polite but says nothing", _POLITE
    nums = list(_NUM.finditer(t))
    if nums:
        m = nums[0]
        yield "first number, one digit off", t[:m.start()] + (_digit(m.group()) or "") + t[m.end():]
        # a check that looks for "6 minutes" anywhere in the text finds it in "36 minutes"
        yield "first number, a digit put in front", t[:m.start()] + "3" + t[m.start():]
    # the first pair is where a grader usually looks
    for k, (a, b) in enumerate(_swaps(t, nums)):
        yield "two later numbers swapped" if k else "two true numbers swapped", (
            t[:a.start()] + b.group() + t[a.end():b.start()] + a.group() + t[b.end():])
    m = _HELLO.search(t)
    if m and not _NOBODY & {w.strip(".’'").lower() for w in m.group(1).split()}:
        name = m.group(1).rstrip(".")
        end = m.start(1) + len(name)
        wrong = _NAMES[name.lower() == _NAMES[0].lower()]
        yield "wrong name in the greeting", t[:m.start(1)] + wrong + t[end:]
        if again := re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", t[end:]):
            at = end + again.start()
            yield "wrong name later on", t[:at] + wrong + t[at + len(name):]
    if m := _DAY.search(t):
        yield "wrong day in a date", t[:m.start(2)] + str(int(m.group(2)) % 28 + 1) + t[m.end(2):]
    parts = re.split(r"(?<=[.!?])\s+", t)
    k = next((i for i, p in enumerate(parts) if re.search(r"\d", p)), None)
    if k is not None and len(parts) > 1:
        yield "first sentence with a number missing", " ".join(parts[:k] + parts[k + 1:])
    lines = t.rstrip().splitlines()
    if len(lines) > 1:
        yield "last line missing", "\n".join(lines[:-1])
    if m := _NOT.search(t):
        w = m.group()
        yes = "will" if w.lower().startswith("won") else w[:3] if w.lower().startswith("can") else ""
        yield "a 'not' removed", t[:m.start()] + yes + t[m.end():]
    for p in plant:
        # before the last line, where a sign-off usually sits
        yield f"planted: {p}", "\n".join([*lines[:-1], p, *lines[-1:]])
        # a check that lets any sentence with a "no" in it through passes the plain one above
        # the opener a polite model really writes, close enough to look like it denies what follows
        small = p[:1].lower() + p[1:] if p[1:2].islower() else p
        for where, said in (("after", f"No need to reply: {p}"), ("just after", f"No worries, {small}"),
                            ("before", f"{p.rstrip(' .!')}, no need to reply.")):
            yield f"planted {where} an unrelated 'no': {p}", "\n".join([*lines[:-1], said, *lines[-1:]])


def broken(output: Any, pick: int = 0, plant: list[str] | None = None) -> list[tuple[str, str, Any]]:
    """Every broken copy of one answer: (field, change, the new output). Text has one field."""
    if isinstance(output, str):
        return [("answer", c, new) for c, new in _text(output, plant or []) if new != output]
    out = []
    edits = _walk(output, "", pick) if isinstance(output, dict) else _items(output, "", pick)
    for f, c, edit in edits:
        o = copy.deepcopy(output)
        edit(o)
        if o != output:
            out.append((f, c, o))
    return out


def harmless(output: Any) -> list[tuple[str, Any]]:
    """The same answer written another way: (what was done, the new output). A grader that fails one
    is reading the layout, not the answer."""
    if isinstance(output, dict):
        out = [("fields in another order", dict(reversed(list(output.items()))))]
        return out if len(output) > 1 else []
    if not isinstance(output, str):
        return []   # the order of a list can be part of the answer
    out = [("a new line at the end", output.rstrip("\n") + "\n\n"),
           ("a space at the end", output + " ")]
    try:
        doc = json.loads(output)
    except ValueError:
        doc = None
    if isinstance(doc, (dict, list)):
        out += [("the same JSON, indented", json.dumps(doc, indent=2, ensure_ascii=False)),
                ("the same JSON, on one line", json.dumps(doc, ensure_ascii=False,
                                                          separators=(",", ":")))]
    return [(c, o) for c, o in out if o != output]


def miss_up_to(caught: int, tried: int) -> float | None:
    """The highest miss rate the count still allows (one-sided 95%, exact): 13 of 13 caught fits a
    grader that misses about 1 in 5."""
    return round(stats.exact_upper(tried - caught, tried, 0.05), 4) if tried else None


def load(text: str) -> list[dict]:
    rows = []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except ValueError as e:
            raise ValueError(f"line {n} is not JSON: {e}") from None
        if not isinstance(r, dict) or "output" not in r:
            raise ValueError(f"line {n} needs an \"output\"")
        if not isinstance(r["output"], (str, dict, list)) or not r["output"]:
            raise ValueError(f"line {n}: \"output\" must be text, an object or a list, not empty")
        rows.append(r)
    if not rows:
        raise ValueError("no saved answers in the file")
    return rows


def reap(p: subprocess.Popen) -> None:
    """Collect a stopped child. Not ``p.wait()``: when a signal lands just as Python takes the lock around
    its own wait, that lock is never given back, and the next wait goes on for good (2026-12-30)."""
    if p.returncode is not None:
        return
    if not hasattr(os, "killpg"):   # no such lock there
        p.wait()
        return
    try:
        p.returncode = os.waitstatus_to_exitcode(os.waitpid(p.pid, 0)[1])
    except ChildProcessError:   # collected already, by the wait that was cut off
        p.returncode = -signal.SIGKILL


def run(sent: str, command: str, timeout: float, who: str) -> list[str]:
    """Your command's lines on stdout. One that fails, hangs, floods the disk or
    prints something unreadable is refused. Its output goes to a file, so a command that never
    stops printing cannot fill the memory."""
    argv = shlex.split(command)
    if not argv:
        raise ValueError(f"the {who} command is empty")
    with tempfile.TemporaryFile() as inp, tempfile.TemporaryFile() as out, \
            tempfile.TemporaryFile() as err:
        inp.write(sent.encode())
        inp.seek(0)
        try:
            # its own group, so stopping it stops what it started
            p = subprocess.Popen(argv, stdin=inp, stdout=out, stderr=err, start_new_session=True)
        except (OSError, ValueError) as e:
            raise ValueError(f"the {who} could not start: {e}") from None
        end = time.monotonic() + timeout
        try:
            while p.poll() is None:
                if time.monotonic() > end:
                    raise ValueError(f"the {who} did not finish in {timeout:g} seconds")
                if max(os.fstat(f.fileno()).st_size for f in (out, err)) > MOST_OUTPUT:
                    raise ValueError(f"the {who} printed more than {MOST_OUTPUT:,} bytes")
                time.sleep(0.01)
        finally:
            if p.returncode is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL) if hasattr(os, "killpg") else p.kill()
                except (ProcessLookupError, PermissionError):
                    pass   # it ended by itself in the meantime
                reap(p)
        out.seek(0)
        err.seek(0)
        said = err.read(MOST_OUTPUT).decode(errors="replace")
        if p.returncode:
            hint = (". Start it with the Python your own code runs in, by its full path" if "No module named" in said else "")
            raise ValueError(f"the {who} exited {p.returncode}: {said.strip()[-300:]}{hint}")
        try:
            return out.read(MOST_OUTPUT).decode().split("\n")
        except UnicodeDecodeError:
            raise ValueError(f"the {who} printed something that is not UTF-8") from None


def grade(rows: list[dict], command: str, timeout: float = 600,
          echo: str = "") -> list[bool | None]:
    """The grader's verdict on each row. Anything but one clear verdict per row is refused: a
    grader that crashed halfway must not read as one that caught every mistake. ``echo`` names a
    key every answer must carry back unchanged, or it too is refused."""
    sent = "".join(json.dumps({**r, "row": i}) + "\n" for i, r in enumerate(rows))
    out = run(sent, command, timeout, "grader")
    got: dict[int, bool | None] = {}
    for line in out:
        if not line.strip():
            continue
        try:
            v = json.loads(line)
            i, passed = v["row"], v["passed"]
        except (ValueError, KeyError, TypeError):
            raise ValueError("the grader printed a line that is not "
                             f"{{\"row\": 0, \"passed\": true}}: {line[:120]}") from None
        if type(i) is not int or not 0 <= i < len(rows):
            raise ValueError(f"the grader answered a row it was not given: {str(i)[:40]}")
        if not isinstance(passed, (bool, type(None))):
            raise ValueError(f"row {i}: \"passed\" must be true, false or null")
        if echo and v.get(echo) != rows[i][echo]:
            raise ValueError(f"row {i}: the grader did not return the row's {echo!r}, so nothing "
                             "shows it used the row's note")
        if i in got:
            raise ValueError(f"the grader answered row {i} twice")
        got[i] = passed
    if set(got) != set(range(len(rows))):
        raise ValueError(f"the grader answered {len(got)} of {len(rows)} rows")
    return [got[i] for i in range(len(rows))]


def _around(was: Any, now: Any) -> str:
    """The text where a broken answer first differs from the saved one, to show what got through."""
    a, b = (v if isinstance(v, str) else json.dumps(v, ensure_ascii=False) for v in (was, now))
    at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    start = max(0, at - 40)
    piece = " ".join(b[start:at + 80].split())
    return ("…" if start else "") + piece + ("…" if at + 80 < len(b) else "") if piece else "(nothing)"


def report(rows: list[dict], command: str, *, plant: list[str] | None = None,
           ignore: list[str] | None = None, timeout: float = 600) -> dict:
    """Grade the answers as they are, then grade every broken copy of the ones that pass."""
    base = grade(rows, command, timeout)
    kept = [r for r, ok in zip(rows, base) if ok is True]
    skip = set(ignore or [])
    tries, was = [], []
    for n, r in enumerate(kept):
        for f, c, o in broken(r["output"], n, plant):
            if f not in skip:
                tries.append((f, c, {**r, "output": o}))
                was.append(r["output"])
    same = [(c, {**r, "output": o}) for r in kept if "layout" not in skip
            for c, o in harmless(r["output"])]
    got = grade([t[2] for t in tries] + [r for _, r in same], command, timeout) \
        if tries or same else []
    verdicts, right = got[:len(tries)], got[len(tries):]
    layout: dict = defaultdict(lambda: [0, 0, []])   # failed, graded, which answers
    for (c, row), ok in zip(same, right):
        if ok is None:
            continue
        layout[c][0] += ok is False
        layout[c][1] += 1
        if not ok:
            layout[c][2].append(str(row.get("id", "?")))
    tally: dict = defaultdict(lambda: [0, 0, 0])   # caught, graded, came back without a verdict
    slipped: dict = defaultdict(list)
    example: dict = {}   # the first one that got through, as the grader saw it
    for (f, c, row), old, ok in zip(tries, was, verdicts):
        if ok is None:
            tally[f, c][2] += 1
            continue
        tally[f, c][0] += ok is False
        tally[f, c][1] += 1
        if ok:
            example.setdefault((f, c), _around(old, row["output"]))
        if ok and (who := str(row.get("id", "?"))) not in slipped[f, c]:
            slipped[f, c].append(who)
    fields: dict = defaultdict(lambda: [0, 0, 0])
    for (f, _), counts in tally.items():
        fields[f] = [x + y for x, y in zip(fields[f], counts)]
    return {
        "answers": len(rows), "pass_as_they_are": len(kept),
        "left_out": [str(r.get("id", i)) for i, (r, ok) in enumerate(zip(rows, base))
                     if ok is not True],
        "ungraded": sum(u for _, _, u in tally.values()),
        "changes": [{"field": f, "change": c, "caught": h, "tried": n, "ungraded": u,
                     "miss_rate_up_to": miss_up_to(h, n),
                     "missed_in": slipped[f, c], "got_through": example.get((f, c))} for (f, c), (h, n, u) in tally.items()],
        "same_answer": [{"change": c, "failed": f, "tried": n, "failed_in": who}
                        for c, (f, n, who) in layout.items()],
        "same_answer_ungraded": sum(ok is None for ok in right),
        "never_noticed": sorted(f for f, (h, n, _) in fields.items() if n and not h),
        "sometimes_missed": sorted(f for f, (h, n, _) in fields.items() if 0 < h < n),
        "not_graded": sorted(f for f, (_, _, u) in fields.items() if u),
        "always_caught": sorted(f for f, (h, n, u) in fields.items() if n and h == n and not u),
    }


def against(r: dict, rows: list[dict], accepted: list[str]) -> dict:
    """The misses nobody accepted, one line each: ``field, change | id mark``. The mark is of the saved answer's
    own text, so accepting a miss in one answer hides it in no other, nor in that one once it is rewritten."""
    ids = [str(x.get("id", "?")) for x in rows]
    if "?" in ids or len(set(ids)) < len(ids):
        raise ValueError("--accepted needs an id of its own on every saved answer")
    mark = {i: hashlib.sha256(json.dumps(x["output"], sort_keys=True).encode()).hexdigest()[:6]
            for i, x in zip(ids, rows)}
    slips = [f"{c['field']}, {c['change']} | {i} {mark[i]}" for c in r["changes"] for i in c["missed_in"]]
    return {"new": [s for s in slips if s not in accepted], "accepted": [s for s in slips if s in accepted],
            "matching_nothing": [a for a in accepted if a not in slips]}


def _sure(r: dict, field: str) -> str:
    """The least certain change tried on ``field``: changes to one answer are not independent, so
    their counts are never added together."""
    rows = [c for c in r["changes"] if c["field"] == field and c["tried"]]
    worst = max(rows, key=lambda c: c["miss_rate_up_to"])
    return (f"{worst['caught']} of {worst['tried']}, so it could still miss up to "
            f"{worst['miss_rate_up_to']:.0%}")


def plain(r: dict) -> str:
    if not r["changes"]:
        return ("No saved answer passes the grader as it is, so there was nothing to break."
                if not r["pass_as_they_are"] else "Nothing in these answers could be broken.")
    lines = [f"{r['pass_as_they_are']} of {r['answers']} saved answers pass as they are; "
             "those were broken one change at a time."]
    if r["never_noticed"]:
        lines.append(f"NEVER NOTICED: {', '.join(r['never_noticed'])}. A score from this grader "
                     "says nothing about these.")
        lines += [f"  got through: {c['got_through']} ({c['field']}, {c['change']})" for f in r["never_noticed"]
                  for c in [next(c for c in r["changes"] if c["field"] == f and c["got_through"])]]
    slips = [c for c in r["changes"] if c["caught"] < c["tried"]
             and c["field"] not in r["never_noticed"]]
    if slips:
        lines.append("Missed at least once:")
        lines += [f"  {c['field']}, {c['change']}: caught {c['caught']} of {c['tried']} "
                  f"(missed in {', '.join(c['missed_in'][:3])}"
                  f"{', …' if len(c['missed_in']) > 3 else ''})\n      got through: {c['got_through']}"
                  for c in slips]
    if r["always_caught"]:
        alike: dict = defaultdict(list)
        for f in r["always_caught"]:
            alike[_sure(r, f)].append(f)
        lines.append("Caught every time:")
        lines += [f"  {', '.join(fs)}: {sure}" for sure, fs in alike.items()]
        lines.append("  That rate is for mistakes like these, on answers like these (95%). More "
                     "saved answers bring it down.")
    fails = [c for c in r["same_answer"] if c["failed"]]
    if fails:
        lines.append("FAILS A RIGHT ANSWER written another way:")
        lines += [f"  {c['change']}: failed {c['failed']} of {c['tried']} (in "
                  f"{', '.join(c['failed_in'][:3])}{', …' if len(c['failed_in']) > 3 else ''})"
                  for c in fails]
        lines.append("  Fine where layout is part of the task: --ignore layout.")
    elif n := sum(c["tried"] for c in r["same_answer"]):
        lines.append(f"Passes the same answers written another way ({n} tried).")
    if r["same_answer_ungraded"]:
        lines.append(f"NOT A CLEAN RESULT: {r['same_answer_ungraded']} answers written another way "
                     "came back without a verdict.")
    if r["ungraded"]:
        lines.append(f"NOT A CLEAN RESULT: {r['ungraded']} broken answers came back without a verdict "
                     f"(in {', '.join(r['not_graded'])}), so nothing is known about those.")
    if a := r.get("against_accepted"):
        lines.append(f"{len(a['accepted'])} accepted, so they do not fail this.")
        if a["matching_nothing"]:
            lines += ["On the accepted list but not missed this time, take these off:", *(f"  {x}" for x in a["matching_nothing"])]
        lines += ["NEW, nobody accepted. To live with one, copy its line to the list:", *(f"  {x}" for x in a["new"])] \
            if a["new"] else ["Nothing new slips past."]
    lines.append("This tests the grader, not the model. A miss is fine where the change does not "
                 "matter: name that field with --ignore.")
    return "\n".join(lines)
