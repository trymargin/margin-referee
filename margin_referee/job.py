"""Does a mistake reach a person with nothing said? Put known mistakes through a whole job.

``break`` tests a grader. This tests the job around it: a job can say "all done" while it dropped a
row, and no grader sees that. You give a file of cases and a command that puts each one through
your real path and says what a person would see.

The case file is JSON lines, kept in your repo:

* a correct input: ``{"id", "output"}``. ``output`` is what the job is handed: one item as your
  reader returned it (an object or text), or a list of raw rows. It must go through with nothing
  said.
* your own planted case: the same, plus ``should`` (what a person should see), ``input_was``
  (``correct``, or ``misread`` when an earlier reader has to slip first), ``item`` (which row, when
  ``output`` is a list) and, if you like, ``note``.

The command reads the cases as JSON lines on stdin, each with a ``row`` number, and prints one line
for each one, ``{"row": 1000, "seen": "warned"}``, with ``"item": 0`` for each row of a list. Its
last line is ``{"done": <cases read>}``. ``seen`` is what a person would see of that row: ``nothing`` (it went
through and nothing was said, which is right for a correct row), ``warned``, ``stopped``, ``left out`` (and somebody
was told), or ``missing`` (it is nowhere and nobody was told). A row sent twice, or a date written another way, only
has to be somewhere: ``nothing`` is a pass for those. After that line, a row it never named is missing without a
word. Without that line nothing is known. ``"seen": null`` says the job failed on that one.

No model is called and nothing leaves the machine, unless your command does that itself. It changes
nothing in your job and approves nothing.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import shlex
import time
from collections import defaultdict
from datetime import date, datetime, timedelta
from typing import Any, Iterator

from margin_referee import breaks

#: What a person would see. The first three tell them something; the last two do not.
TOLD = ("warned", "stopped", "left out")
QUIET, MISSING = "nothing", "missing"
UNSAID = "your command never named this row"
SEEN = (*TOLD, QUIET, MISSING)
ANY = (*TOLD, QUIET)   # accounted for: anything but missing
#: How bad each is, to tell a miss that got worse from one that is only still there.
_RANK = {**dict.fromkeys(TOLD, 0), QUIET: 1, MISSING: 2}
STATUSES = ("new", "still missed", "accepted")
#: Seconds for every job in a jobs file together.
ALL_JOBS = 300
#: Days before an accepted miss is due for another look.
LOOK_AGAIN = 90
#: The most of any one list the plain answer prints. --json has all of them.
SHOWN = 5
#: What a case line may say about itself. None of it is sent to the job.
_ABOUT = ("id", "should", "input_was", "item", "note", "_kind", "_turn", "_rows")

_ID = re.compile(r"(?i:(?<![a-z])(?:id|no|number|num|code|sku|ref)(?![a-z]))|#|(?:Id|No|Number)$")
_NAMED = re.compile(r"name|customer|client|supplier|vendor|item|product|description", re.I)
_COUNT = re.compile(r"(?<![a-z])(?:qty|quantity|count|on.?hand|stock|hours)", re.I)
_MONEY = re.compile(r"amount|total|price|cost|balance", re.I)
_STATUS = re.compile(r"status|stage", re.I)
#: The mistakes a reader makes on a real document. A price replaced with a sentence is not one.
_SLIPS = frozenset((
    "one digit off", "slightly off", "ten times too big", "one day off", "day and month swapped",
    "left empty", "one item dropped", "first number, one digit off", "two true numbers swapped",
    "two later numbers swapped", "wrong name in the greeting", "wrong name later on",
    "wrong day in a date", "first sentence with a number missing", "last line missing",
    "a 'not' removed"))


def _sha(v: Any) -> str:
    return hashlib.sha256(json.dumps(v).encode()).hexdigest()


def _number(v: Any) -> bool:
    if isinstance(v, str):
        return bool(re.fullmatch(r"\$?\d[\d,]*(?:\.\d+)?", v.strip())) and bool(re.search("[1-9]", v))
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0


def _day(v: Any) -> date | None:
    for form in ("%Y-%m-%d", "%m/%d/%Y"):
        try:
            return datetime.strptime(v, form).date()
        except (TypeError, ValueError):
            pass
    return None


def _odd(k: str, v: Any) -> Iterator[tuple[str, Any, tuple]]:
    """What a real export does to one cell: (the problem, the new cell, what a person may see). A
    cell still readable another way may go through, but its row may not vanish."""
    if _STATUS.search(k) and isinstance(v, str) and v:
        yield "a status it may not know", "Waiting" if v == "Needs review" else "Needs review", TOLD
    elif d := _day(v):
        yield "the date written another way", (
            f"{d:%b} {d.day}, {d.year}" if "-" in v else d.isoformat()), ANY
    elif _ID.search(k):
        return
    elif _number(v) and _COUNT.search(k):
        yield "the count left blank", "" if isinstance(v, str) else None, TOLD
        yield "a word after the count", f"{v} ea", ANY
    elif _number(v) and _MONEY.search(k):
        yield "an amount below zero", f"-{v}" if isinstance(v, str) else -v, TOLD
    elif _NAMED.search(k) and isinstance(v, str) and v.strip() and not _number(v):
        yield "the name left blank", "", TOLD


def _list_problems(rows: list[dict], pick: int) -> Iterator[tuple[str, str, list, int, tuple]]:
    """Each problem once on one row, then once on two rows: (field, change, the new list, which row,
    may see). A job that names the first row it left out and stops there passes every case with one."""
    found: dict = defaultdict(list)
    for i, row in enumerate(rows):
        for k, v in row.items():
            for change, new, may in _odd(k, v):
                found[change].append((i, k, new, may))
    for n, (change, spots) in enumerate(found.items()):
        i, k, new, may = spots[(pick + n) % len(spots)]
        yield k, change, [*rows[:i], {**rows[i], k: new}, *rows[i + 1:]], i, may
        if other := next((s for s in [*spots[(pick + n) % len(spots):], *spots] if s[0] != i), None):
            j, k2, new2, _ = other
            both = {i: {**rows[i], k: new}, j: {**rows[j], k2: new2}}
            yield k, f"{change}, in two rows", [both.get(x, r) for x, r in enumerate(rows)], (
                min(i, j), max(i, j)), may
    yield "row", "the same row twice", [*rows, dict(rows[pick % len(rows)])], len(rows), ANY


def generated(case: dict) -> list[dict]:
    """The planted cases made from one correct input, in an order that spreads over the kinds of
    mistake. Ids and order come from the content, so moving lines in the file changes neither."""
    out, pick = case["output"], int(_sha(case["output"])[:12], 16)
    made = _list_problems(out, pick) if isinstance(out, list) else (
        (f, c, o, None, TOLD) for f, c, o in breaks.broken(out, pick) if c in _SLIPS)
    cases = []
    for field, change, new, item, may in made:
        name = re.sub(r"[^\w.\[\]]+", "-", f"{field}-{change}")
        both = item if isinstance(item, tuple) else (item,)
        cases.append({**case, "output": new, "item": both[-1], "_rows": both, "should": may,
                      "input_was": "correct" if isinstance(out, list) else "misread",
                      "note": f"{field}: {change}", "_kind": change,
                      "id": f"{case['id']}/{name}/{_sha(new)[:6]}"})
    cases.sort(key=lambda c: _sha(c["id"]))
    nth: dict = defaultdict(int)
    for c in cases:
        c["_turn"] = nth[c["_kind"]]
        nth[c["_kind"]] += 1
    cases.sort(key=lambda c: c["_turn"])
    for n, c in enumerate(cases):
        c["_turn"] = n
    return cases


def cases(text: str) -> tuple[list[dict], list[dict]]:
    """(correct inputs, your planted cases). A line that is neither, plainly, is refused."""
    rows, ids = breaks.load(text), set()
    for r in rows:
        who = r.get("id")
        if not isinstance(who, str) or not who.strip():
            raise ValueError('every case needs an "id", as text')
        if who in ids:
            raise ValueError(f"two cases have the id {who!r}")
        ids.add(who)
        many = isinstance(r["output"], list)
        if many and not all(isinstance(x, dict) and x for x in r["output"]):
            raise ValueError(f"{who}: every row of a list must be an object")
        if "should" not in r:
            if about := [k for k in ("input_was", "item") if k in r]:
                raise ValueError(f'{who}: has "{about[0]}" but no "should"')
            continue
        may = [r["should"]] if isinstance(r["should"], str) else r["should"]
        if not isinstance(may, list) or not may or any(m not in SEEN for m in may):
            raise ValueError(f'{who}: "should" must be one or more of {", ".join(SEEN)}')
        r["should"] = tuple(may)
        if r.get("input_was") not in ("correct", "misread"):
            raise ValueError(f'{who}: "input_was" must be "correct" or "misread"')
        i = r.setdefault("item", None)
        if (type(i) is not int or not 0 <= i < len(r["output"])) if many else i is not None:
            raise ValueError(f'{who}: "item" must say which row of the list, from 0' if many
                             else f'{who}: "item" is only for a list')
    return [r for r in rows if "should" not in r], [r for r in rows if "should" in r]


def accepted(text: str) -> dict[str, dict]:
    """The misses you have decided to live with: ``{"id", "miss", "reason", "date"}`` a line. "miss" is
    copied from the report and stands for exactly what was seen, so an entry cannot hide more."""
    out: dict = {}
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            e = json.loads(line)
            who, miss, why, day = e["id"], e["miss"], e["reason"], e["date"]
            # a day's grace for a colleague further east; a later date would never come due
            if date.fromisoformat(day) > date.today() + timedelta(days=1):
                raise ValueError
            if not all(isinstance(x, str) and x.strip() for x in (who, miss, why)):
                raise ValueError
        except (ValueError, KeyError, TypeError):
            raise ValueError(f"accepted list, line {n}: needs an \"id\", its \"miss\" from the "
                             "report, a \"reason\" and a \"date\" like 2026-01-31, not in the future") from None
        if who in out:
            raise ValueError(f"accepted list, line {n}: {who!r} is there twice")
        out[who] = {"id": who, "miss": miss, "reason": why, "date": day}
    return out


def saved(text: str, name: str) -> dict:
    """What a report saved with --json said of this job: every result by id, the correct inputs it
    flagged, and the accepted list. A report on every job holds one for each."""
    try:
        r = json.loads(text)
        r = next((j["report"] for j in r["jobs"] if j["name"] == name), None) if "jobs" in r else r
        job = r["job"]
        old = {"results": {x["id"]: {"sha": x["sha"], "result": x["result"],
                                       "wrong": {i: _RANK[s] for i, s in x["wrong"]}} for x in r["results"]},
               "flagged": sorted(a["id"] for a in r["false_alarms"]["now"]),
               "accepted": {e["id"] for e in r["accepted_list"]["entries"]}}
    except (ValueError, KeyError, TypeError):
        raise ValueError("--against is not a report on this job saved by this command with "
                         "--json") from None
    if job != name:
        raise ValueError(f"--against is a report on the job {job!r}, not {name!r}")
    return old


def _sent(case: dict) -> dict:
    return {k: v for k, v in case.items() if k not in _ABOUT}


def watch(todo: list[dict], command: str, timeout: float) -> list[list[dict]]:
    """What a person would see of each case: one entry, or one for each row of a list."""
    if not todo:
        return []
    # not 0, 1, 2: a command that counts its lines, not reading "row", names the wrong case after
    # its first drop. These numbers make that a refusal.
    number = {1000 + 7 * n: n for n in range(len(todo))}
    sent = "".join(json.dumps({**_sent(c), "row": k}) + "\n" for k, c in zip(number, todo))
    out = breaks.run(sent, command, timeout, "job")
    slots = {(k, i): None for k, n in number.items() for i in (
        range(len(todo[n]["output"])) if isinstance(todo[n]["output"], list) else [None])}
    done = False
    for line in out:
        if not line.strip():
            continue
        try:
            v = json.loads(line)
        except (ValueError, RecursionError):
            v = None
        if done:
            raise ValueError(f"the job printed a line after \"done\": {line[:120]}")
        if isinstance(v, dict) and "done" in v:
            if type(v["done"]) is not int or v["done"] != len(todo):
                raise ValueError(f"the job says it read {str(v['done'])[:40]} cases of {len(todo)}. \"done\" is how "
                                 "many cases it read from stdin, one a line, not how many it finished")
            done = True
            continue
        if not isinstance(v, dict) or "row" not in v or "seen" not in v:
            raise ValueError("the job printed a line that is not "
                             f"{{\"row\": 1000, \"seen\": \"warned\"}}: {line[:120]}")
        k, i, seen, text = v["row"], v.get("item"), v["seen"], v.get("text", "")
        if type(k) is int and k in number and "item" not in v and (k, None) not in slots:
            if seen is not None:
                raise ValueError("the job answered a row or item it was not given: this case is a list, so "
                                 f'say which row of it, from 0, as "item": {line[:120]}')
            for spot in [s for s in slots if s[0] == k and not slots[s]]:   # the job failed on the whole list
                slots[spot] = {"item": spot[1], "seen": None, "text": ""}
            continue
        if type(k) is not int or type(i) not in (int, type(None)) or (k, i) not in slots:
            raise ValueError(f"the job answered a row or item it was not given: {line[:120]}")
        if slots[k, i]:
            raise ValueError(f"the job answered this one twice: {line[:120]}")
        if seen is not None and seen not in SEEN:
            raise ValueError(f"\"seen\" must be null or one of {', '.join(SEEN)}: {line[:120]}")
        if not isinstance(text, str):
            raise ValueError(f"\"text\" must be text: {line[:120]}")
        slots[k, i] = {"item": i, "seen": seen, "text": text[:500]}
    if not done:
        raise ValueError("the job never printed {\"done\": <cases read>}, so it may have stopped early")
    got: list[list[dict]] = [[] for _ in todo]
    for (k, i), s in slots.items():
        got[number[k]].append(s or {"item": i, "seen": MISSING, "text": "", "unsaid": True})
    return got


def _verdict(case: dict, slots: list[dict]) -> tuple[str, list[dict]]:
    """(result, what was wrong). The other rows of a list may be flagged, but not vanish. A case may say a
    row can drop out quietly (``missing``); a row the command never named is a fault all the same, or a
    command that has stopped looking would pass."""
    may = case.get("should")
    unsaid = [s.get("unsaid", False) for s in slots]
    slots = [{k: v for k, v in s.items() if k != "unsaid"} for s in slots]
    if may is None:
        gone = [s for s in slots if s["seen"] == MISSING]
        said = [s for s in slots if s["seen"] in TOLD]
        ran = all(s["seen"] is not None for s in slots)
        return "missed" if gone else "not run" if not ran else "flagged" if said else "clean", gone
    bad = []
    for s, never in zip(slots, unsaid):
        mine = s["item"] in case.get("_rows", (case["item"],))   # each row that went wrong must be told
        if never and mine and MISSING in may:
            bad.append({**s, "text": UNSAID})
        elif s["seen"] is not None and s["seen"] not in (may if mine else ANY):
            bad.append(s)
    return ("missed" if bad else "not run" if any(s["seen"] is None for s in slots)
            else "caught"), bad


def _entry(c: dict, name: str, replay: str) -> dict:
    return {"id": c["id"], "job": name, "input": _sent(c), "item": c.get("item"), "change": c.get("note"),
            "input_was": c.get("input_was", "correct"), "yours": "_kind" not in c,
            "should_see": list(c.get("should", (QUIET,))), "replay": replay + shlex.quote(c["id"])}


def _badness(m: dict) -> tuple:
    """Worst first: wrong on a correct input, then a row that vanished. Your own cases run before the
    ones made here, and a sort keeps ties in that order."""
    return m["input_was"] != "correct", all(s["seen"] != MISSING for s in m["saw"])


def proposed(text: str, taken: set, name: str, command: str, replay: str, timeout: float) -> dict:
    """Cases somebody suggested and you have not taken yet. They run apart from the rest, so nothing
    in them, not even a crash, can change the answer."""
    out: dict = {"cases": 0, "caught": [], "misses": [], "false_alarms": [], "not_run": [], "error": None}
    try:
        right, mine = cases(text)
        out["cases"] = len(right) + len(mine)
        if both := sorted(taken & {c["id"] for c in [*right, *mine]}):
            raise ValueError(f"{both[0]!r} is already the id of one of your cases")
        for c, slots in zip([*right, *mine], watch([*right, *mine], command, timeout)):
            result, bad = _verdict(c, slots)
            if result in ("missed", "flagged"):
                out["misses" if result == "missed" else "false_alarms"].append({
                    **_entry(c, name, replay), "saw": bad or [s for s in slots if s["seen"] in TOLD]})
            else:
                out["not_run" if result == "not run" else "caught"].append(c["id"])
    except (ValueError, RecursionError) as e:
        out["error"] = str(e)
    out["misses"].sort(key=_badness)
    return out


def report(name: str, right: list[dict], mine: list[dict], command: str, *, generate: int = 20,
           accept: dict | None = None, before: dict | None = None, only: str | None = None,
           replay: str = "", timeout: float = 60) -> dict:
    """Correct inputs first, then your planted cases, then some made from the correct ones."""
    accept, sources, end = accept or {}, right, time.monotonic() + timeout
    past = before["results"] if before else {}
    def left():
        return max(end - time.monotonic(), 0.01)   # one limit for the whole check
    if only is not None:
        sources = [c for c in right if only.startswith(c["id"] + "/")]
        right = [c for c in right if c["id"] == only] or sources
        mine = [c for c in mine if c["id"] == only]
        if not right and not mine:
            raise ValueError(f"no case has the id {only!r}")
    elif not right:
        raise ValueError("the file has no correct input. Add one: a job that flags everything "
                         "would look perfect without it")
    tested = list(zip(right, watch(right, command, left())))
    clean = [c for c, slots in tested if _verdict(c, slots)[0] == "clean"]
    pool = [g for c in clean if c in sources for g in generated(c)]
    if only is not None:
        made = [g for g in pool if g["id"] == only]
        if not mine and not made and only not in {c["id"] for c in right}:
            raise ValueError(f"nothing was replayed: {only!r} is no longer made from its correct "
                             "input, or that input does not go through clean")
    else:
        # Everything tried last time goes again, or the two runs could not be compared. Then new ones up to the
        # limit, one of each kind first: a kind left out now would look like news in the next, unchanged run.
        # A newer version makes kinds the last report never saw, and you add inputs: one of each such kind, and
        # one from each new input, goes on top of a full list.
        turn, kinds = sorted(pool, key=lambda g: (g["_turn"], _sha(g["id"]))), {}
        if generate >= len({g["_kind"] for g in turn}):   # a smaller limit was asked for: it holds
            for g in turn:
                kinds.setdefault(g["_kind"], g["id"])
            turn.sort(key=lambda g: g["id"] not in kinds.values())
        made = [g for g in turn if g["id"] in past or g["id"] in accept] if generate > 0 else []
        room = max(generate - len(made), 0)
        had = {g["_kind"] for g in made}
        new = [g for g in turn if g not in made]
        made += new[:room] + ([g for g in new[room:] if g["id"] == kinds.get(g["_kind"]) and g["_kind"] not in had]
                              if past else [])
        for c in clean if past and kinds else []:   # kinds is empty when a small limit was asked for
            if c["id"] not in past and not any(g["id"].startswith(c["id"] + "/") for g in made):
                made += [g for g in turn if g["id"].startswith(c["id"] + "/")][:1]
    if clash := {c["id"] for c in made} & {c["id"] for c in [*right, *mine]}:
        raise ValueError(f"two cases have the id {min(clash)!r}")
    planted = [*mine, *made]
    # the clean ones go again, last: a job that remembers earlier rows would flag every planted
    # copy as a repeat, and look as if it caught them
    got = watch([*planted, *clean], command, left()) if planted else []
    if odd := [c["id"] for c, s in zip(clean, got[len(planted):]) if _verdict(c, s)[0] != "clean"]:
        raise ValueError(f"the same correct input ({odd[0]}) went through clean, then did not. The "
                         "job remembers earlier rows or changes its mind, so a catch shows nothing")
    tested += zip(planted, got)

    results, misses, alarms, not_run = [], [], [], []
    for c, slots in tested:
        who, (result, bad) = c["id"], _verdict(c, slots)
        sha = _sha([_sent(c), c.get("should"), c.get("item")])[:16]
        wrong = [[s["item"], s["seen"]] for s in bad] if result == "missed" else []
        results.append({"id": who, "sha": sha, "result": result, "wrong": wrong})
        base = _entry(c, name, replay)
        if "should" not in c and (said := [s for s in slots if s["seen"] in TOLD]):
            alarms.append({**base, "saw": said})
        if result == "not run":
            not_run.append({"id": who, "why": "the job gave no verdict on it"})
        if result != "missed":
            continue
        old = past.get(who)
        last = old["result"] if old and old["sha"] == sha else None
        # a second row lost in a case that already lost one is new, not "still missed"
        worse = last == "missed" and any(_RANK[s] > old["wrong"].get(i, -1) for i, s in wrong)
        miss = _sha([sha, wrong])[:12]
        ok = who in accept and accept[who]["miss"] == miss
        misses.append({**base, "miss": miss, "saw": bad, "status":
                       "accepted" if ok else "still missed" if last == "missed" and not worse else "new",
                       **({"accepted": accept[who]} if ok else {}), **({"got_worse": True} if worse else {}),
                       **({"last_time": last or "not tried"} if before is not None else {})})
    now = {r["id"]: r for r in results}
    caught = {r["id"] for r in results if r["result"] in ("caught", "clean")}
    lost, apart = [], []
    for who, o in past.items():
        why = ("not tried this time" if who not in now else
               "no verdict this time" if now[who]["result"] == "not run" else
               "no verdict last time" if o["result"] == "not run" else
               "the case changed" if now[who]["sha"] != o["sha"] else None)
        if why:
            apart.append({"id": who, "why": why, "last_time": o["result"]})
            if o["result"] in ("caught", "clean") and why.endswith("this time"):
                lost.append(who)
    missed = {m["id"] for m in misses}
    excused = {m["id"] for m in misses if m["status"] == "accepted"}
    ids = {c["id"] for c in planted}
    def count(was, among):
        return sum(c["input_was"] == was and c["id"] in among for c in planted)
    ran = ids - {x["id"] for x in not_run}
    return {
        "job": name, "date": date.today().isoformat(), "replayed": only,
        "counts": {
            "correct_inputs": len(right), "correct_inputs_clean": len(clean),
            "correct_inputs_flagged": len(alarms),
            "correct_inputs_missing": len(missed - ids),
            "planted": len(planted), "ran": len(ran), "yours": len(mine), "made": len(made),
            "could_be_made": len(pool), "caught": len(ids & caught), "missed": len(ids & missed),
            "accepted": sum(m["status"] == "accepted" for m in misses),
            "by_input": {was: {"ran": count(was, ran), "missed": count(was, missed)}
                         for was in ("correct", "misread")}},
        "misses": sorted(misses, key=lambda m: (STATUSES.index(m["status"]), *_badness(m))),
        "false_alarms": {"now": alarms, "before": before and before["flagged"]},
        "not_run": not_run,
        "against": None if before is None else {
            "newly_missed": [m["id"] for m in misses if m["status"] == "new"],
            "newly_caught": sorted(w for w in caught if w in past and past[w]["result"] == "missed"
                                   and past[w]["sha"] == now[w]["sha"]),
            "still_missed": [m["id"] for m in misses if m["last_time"] == "missed" and "got_worse" not in m],
            "not_compared": apart, "caught_before_not_run_now": lost},
        "accepted_list": {
            "size": len(accept), "entries": list(accept.values()),
            "added_since_last_time": before and [w for w in accept if w not in before["accepted"]],
            "due_for_another_look": [w for w, e in accept.items() if w in excused and
                                     (date.today() - date.fromisoformat(e["date"])).days > LOOK_AGAIN]},
        "accepted_matching_nothing": [
            {**e, "why": "it is caught now" if w in caught else "the case or what a person sees has changed"
             if w in missed else "no case that ran has this id"}
            for w, e in accept.items() if w not in excused],
        "proposed": None,
        "results": results,
    }


def exit_code(r: dict) -> int:
    """1 something new gets through, 2 not enough ran to say, 0 clean."""
    if any(m["status"] == "new" for m in r["misses"]):
        return 1
    c = r["counts"]
    useless = (not c["planted"] and r["replayed"] is None
               or c["correct_inputs"] and not c["correct_inputs_clean"])
    lost = r["against"] and r["against"]["caught_before_not_run_now"]
    return 2 if useless or r["not_run"] or lost else 0


def one(spec: dict, *, last: str | None = None, only: str | None = None, generate: int = 20,
        timeout: float = 60, listed: str | None = None) -> dict:
    """One job from its files: ``{"name", "cases", "run"}``, and ``accepted`` and ``proposed`` if any.
    ``listed`` is the jobs file it came from."""
    end = time.monotonic() + timeout
    if not spec.get("cases"):
        raise ValueError("it has no cases, so it is not tested")
    if not spec.get("run"):
        raise ValueError("it has no command to run")
    name, command = spec["name"], spec["run"]
    def read(k):
        return pathlib.Path(spec[k]).read_text()
    def again(file):
        # never the command itself: it may hold a key, and this line is printed and saved
        return (shlex.join(["margin-referee", "job", name, file]) + " "
                + (shlex.join(["--jobs", listed]) if listed else '--run "$JOB"')
                + f" --timeout {timeout:g} --only ")
    right, mine = cases(read("cases"))
    r = report(name, right, mine, command, generate=generate, only=only, timeout=timeout,
               accept=accepted(read("accepted")) if spec.get("accepted") else None,
               before=saved(last, name) if last is not None else None, replay=again(spec["cases"]))
    if spec.get("proposed"):
        try:
            text = read("proposed")
        except (OSError, ValueError) as e:
            r["proposed"] = {"cases": 0, "caught": [], "misses": [], "false_alarms": [], "not_run": [], "error": str(e)}
        else:
            r["proposed"] = proposed(text, {x["id"] for x in r["results"]} | {c["id"] for c in [*right, *mine]},
                                     name, command, again(spec["proposed"]), max(end - time.monotonic(), 0.01))
    return r


def jobs(text: str) -> list[dict]:
    """A jobs file: ``{"name", "cases", "run"}`` a line, and ``accepted`` and ``proposed`` if any."""
    out: list = []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            j = json.loads(line)
        except (ValueError, RecursionError):
            j = None
        if not isinstance(j, dict) or not j.get("name") or not all(isinstance(v, str) for v in j.values()):
            raise ValueError(f"jobs file, line {n}: needs a \"name\", \"cases\" and \"run\", all text")
        if odd := j.keys() - {"name", "cases", "run", "accepted", "proposed"}:
            raise ValueError(f"jobs file, line {n}: does not know {min(odd)!r}")
        if j["name"] in [x["name"] for x in out]:
            raise ValueError(f"jobs file, line {n}: {j['name']!r} is there twice")
        out.append(j)
    if not out:
        raise ValueError("the jobs file names no job")
    return out


def every(specs: list[dict], *, listed: str | None = None, last: str | None = None, generate: int = 20, timeout: float = 60) -> dict:
    """Every job, one after another. One that could not run is listed with the day it last did."""
    end, past = time.monotonic() + ALL_JOBS, {}
    if last is not None:
        try:
            past = {j["name"]: (j["last_ran"], j["report"]) for j in json.loads(last)["jobs"]}
        except (ValueError, KeyError, TypeError):
            raise ValueError("--against is not a report on every job saved with --json") from None
    out = []
    for spec in specs:
        ran, old = past.get(spec["name"], (None, None))
        try:
            if (left := end - time.monotonic()) <= 0:
                raise ValueError(f"the {ALL_JOBS} seconds for all jobs ran out before it")
            r = one(spec, last=json.dumps(old) if old else None, generate=generate, timeout=min(timeout, left),
                    listed=listed)
            out.append({"name": spec["name"], "exit": exit_code(r), "last_ran": r["date"], "error": None, "report": r})
        except (OSError, ValueError, RecursionError) as e:
            out.append({"name": spec["name"], "exit": 2, "last_ran": ran, "error": str(e), "report": None})
    gone = sorted(past.keys() - {j["name"] for j in out})
    codes = {j["exit"] for j in out} | ({2} if gone else set())
    return {"date": date.today().isoformat(), "exit": 1 if 1 in codes else 2 if 2 in codes else 0,
            "jobs": out, "no_longer_listed": gone}


def _few(lines: list[str]) -> list[str]:
    more = len(lines) - SHOWN
    return lines[:SHOWN] + ([f"  and {more} more (--json has all)"] if more > 0 else [])


def _lines(entries: list[dict]) -> list[str]:
    out = []
    for m in entries:
        saw = ", ".join(sorted({(f"row {s['item']} " if s["item"] is not None else "") + s["seen"]
                                + (f" ({UNSAID})" if s["text"] == UNSAID else "") for s in m["saw"]}))
        out += [f"  {m['id']}" + (f" ({m['change']})" if m["change"] else "")
                + (" WORSE THAN LAST TIME" if m.get("got_worse") else "")
                + (f" [miss {m['miss']}]" if "miss" in m else ""),
                f"    a person sees: {saw}. Should see: {' or '.join(m['should_see'])}.",
                f"    {m['replay']}"]
    return out


def plain(r: dict) -> str:
    c, code = r["counts"], exit_code(r)
    out = [f"{r['job']}: " + ("NOTHING NEW GETS THROUGH"
                              + (", but it flags correct inputs." if r["false_alarms"]["now"] else ".")
                              if code == 0 else
                              "SOMETHING NEW GETS THROUGH." if code == 1 else
                              "NOT ENOUGH RAN TO SAY. This is not a pass."),
           f"Correct inputs: {c['correct_inputs']}. Went through clean: {c['correct_inputs_clean']}. "
           f"Flagged for no reason: {c['correct_inputs_flagged']}"
           + ("" if r["false_alarms"]["before"] is None else
              f" (last time {len(r['false_alarms']['before'])})") + ".",
           f"Planted {c['planted']} ({c['yours']} yours, {c['made']} made from your correct inputs, of "
           f"{c['could_be_made']} possible). Ran {c['ran']}. Caught {c['caught']}, missed "
           f"{c['missed']}. {c['accepted']} accepted."]
    if c["correct_inputs"] and not c["correct_inputs_clean"]:
        out.append("No correct input went through clean, so a catch shows nothing.")
    if not c["planted"] and r["replayed"] is None:
        out.append("No mistake was planted, so nothing was tested.")
    if alarms := r["false_alarms"]["now"]:
        out += ["CORRECT INPUTS IT FLAGGED:", *_lines(alarms[:SHOWN])]
        if len(alarms) > SHOWN:
            out.append(f"  and {len(alarms) - SHOWN} more (--json has all)")
    top, rest = r["misses"][:SHOWN], r["misses"][SHOWN:]
    for status in STATUSES:
        for was, said in (("correct", "the input was correct"),
                          ("misread", "a reader had to slip first")):
            if some := [m for m in top if (m["status"], m["input_was"]) == (status, was)]:
                out += [f"{status.upper()}, {said}:", *_lines(some)]
    if rest:
        behind = ", ".join(f"{n} {s}" for s in STATUSES if (n := sum(m["status"] == s for m in rest)))
        out.append(f"BEHIND THESE: {len(rest)} more ({behind}). --json has all.")
    if r["not_run"]:
        out += ["DID NOT RUN:", *_few([f"  {x['id']}: {x['why']}" for x in r["not_run"]])]
    if a := r["against"]:
        out.append(f"Against last time: {len(a['newly_missed'])} newly missed, "
                   f"{len(a['newly_caught'])} newly caught, {len(a['still_missed'])} still missed, "
                   f"{len(a['not_compared'])} not compared.")
        out += _few([f"  now caught: {w}" for w in a["newly_caught"]])
        out += _few([f"  not compared: {x['id']} ({x['why']}, {x['last_time']} last time)"
                     for x in a["not_compared"]])
    k = r["accepted_list"]
    new = k["added_since_last_time"]
    out.append(f"Accepted list: {k['size']} long, " + (
        "no earlier report to compare." if new is None else f"{len(new)} added since last time"
        + (f": {', '.join(new)}." if new else ".")))
    out += [f"  {w} was accepted {next(e['date'] for e in k['entries'] if e['id'] == w)}: due for another look."
            for w in k["due_for_another_look"]]
    out += [f"  {e['id']} matches no miss ({e['why']}). Take it off the list."
            for e in r["accepted_matching_nothing"]]
    if p := r["proposed"]:
        out.append(f"Proposed cases, not yours yet, never change the answer: {p['cases']}. Caught "
                   f"{len(p['caught'])}, missed {len(p['misses'])}, flagged {len(p['false_alarms'])}, "
                   f"did not run {len(p['not_run'])}." + (f" Could not run: {p['error']}" if p["error"] else ""))
        out += _lines(p["misses"][:SHOWN])
    return "\n".join(out)


def known(reports: list[dict]) -> str:
    """What a pass leaves unsaid: with ``--against``, exit 0 means nothing NEW gets through. A first saved report that
    held misses made every later run pass in silence (cold trial, 2026-12-26). Empty when nothing is left."""
    left = [m for r in reports for m in r["misses"]]
    still = sum(m["status"] == "still missed" for m in left)
    ok = sum(m["status"] == "accepted" for m in left)
    tried = sum(len(r["proposed"]["misses"]) for r in reports if r["proposed"])
    said = [f"{still} known mistake(s) still do: fix each one, or accept it with a reason and a date"] if still else []
    said += [f"{ok} you accepted still do"] if ok else []
    said += [f"{tried} proposed case(s) do, and are not yours yet"] if tried else []
    return "nothing new gets through, but " + "; ".join(said) + "." if said else ""


def plain_all(r: dict) -> str:
    out = []
    for j in r["jobs"]:
        out += [plain(j["report"]) if j["report"] else f"{j['name']}: COULD NOT RUN. {j['error']}", ""]
    out += [f"{j['name']}: exit {j['exit']}, last ran {j['last_ran'] or 'never, as far as this knows'}"
            for j in r["jobs"]]
    out += [f"{w}: was in the last report and is not in the jobs file now" for w in r["no_longer_listed"]]
    return "\n".join(out)
