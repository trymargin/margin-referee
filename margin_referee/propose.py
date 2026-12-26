"""Which model change is worth testing next? One free pass over every job that calls a model.

For each job it asks what the maker says about the model (`retiring`), what could replace it (`suggest`),
what that would save at the job's own volume, and whether a test would settle it on the job's cases
(`forecast`). It proposes at most one change a job, the best one first, and gives the command that prices
the test. It never judges quality, calls a model or changes a setting: a proposal is a reason to test.
"""
from __future__ import annotations

import json
import math
import pathlib
import shlex
import sys
from datetime import date

from margin_referee import cases, forecast, retiring, start

#: A maker's word that makes a move necessary, whatever it saves.
MOVES = ("ending", "ending, no date yet", "ended", "rerouted")
#: What needs somebody now. The rest is for information.
ACT = ("test", "already changed", "unknown")
LINE = ('{"job": "quotes", "model": "openai/gpt-4.1", "cases": "quotes.jsonl", "monthly_usd": 40, '
        '"calls_a_month": 9000}')


def jobs(text: str, root: pathlib.Path) -> list[dict]:
    out, names = [], set()
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            j = json.loads(line)
        except (ValueError, RecursionError):
            j = None
        if not isinstance(j, dict) or not all(isinstance(j.get(k), str) and j[k] for k in ("job", "model", "cases")):
            raise ValueError(f"line {n} is not like {LINE}")
        if any(not j[k].isprintable() or j[k].startswith("-") for k in ("job", "model", "cases")):   # they are printed in a command
            raise ValueError(f"line {n}: a name holds a line break or starts with a dash")
        for k, least in (("monthly_usd", 0.01), ("calls_a_month", 1), ("in_out", 0.001)):
            v = j.get(k)
            if k in j and (isinstance(v, bool) or not isinstance(v, (int, float)) or not least <= v <= 1e9):
                raise ValueError(f"line {n}: {k} is a number from {least:g} to a billion")
        cached, passes = j.get("cached", 0), j.get("passes", 0.9)
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in (cached, passes)) \
                or not 0 <= cached <= 100 or not 0 < passes <= 1:
            raise ValueError(f"line {n}: cached is a percentage from 0 to 100, passes a share above 0 and up to 1")
        if j["job"] in names:
            raise ValueError(f"two lines are the job {j['job']!r}")
        names.add(j["job"])
        if not (root / j["cases"]).is_file():
            raise ValueError(f"line {n}: no case file at {root / j['cases']} (a path is read from the jobs file's own folder)")
        out.append({**j, "graded": len(cases.parse((root / j["cases"]).read_text(encoding="utf-8")).cases)})
    if not out:
        raise ValueError(f"no job in the file. One line a job, like {LINE}")
    return out


def one(j: dict, said: dict, rows: list[dict]) -> dict:
    """What to do about one job: ``test``, ``already changed``, ``add cases``, ``not worth it``, ``nothing`` or
    ``unknown``."""
    must = said["status"] in MOVES
    uncovered = said["status"] == "unknown" and said.get("maker") is None   # a maker whose page nobody reads here
    out = {"job": j["job"], "model": j["model"], "maker_says": "not checked" if uncovered else said["status"], "ends": said["date"], "try": None,
           "saves_monthly_usd": None, "test_cost_usd": None, "chance": None, "cases": j["graded"], "do": "nothing", "why": ""}
    if said["status"] in ("ended", "rerouted"):   # the old model cannot be run again: a test would compare the new with itself
        to = " or ".join(said["replacement"]) or "another model"
        return {**out, "do": "already changed", "why": (f"the name is answered by {to} now" if said["status"] == "rerouted" else
                "it has been switched off" + (f", and its maker names {to} instead" if said["replacement"] else "")) + ". Score the answers you get "
                "today on your cases, and compare them with answers saved before the change if you have any: margin-referee check"}
    if said["status"] == "unknown" and not uncovered:   # it may be gone already, so nothing is proposed on it
        return {**out, "do": "unknown", "why": f"whether it is going away could not be looked up: {said.get('why') or 'no reason given'}"}
    try:
        s = start.suggest(rows, j["model"], limit=1, in_out=j.get("in_out", 3), cached=j.get("cached", 0) / 100,
                          ends=(said["date"] or "no date yet") if must else None, named=tuple(said["replacement"]) if must else ())
    except ValueError as e:
        return {**out, "do": "unknown", "why": str(e)}
    if not must and s["ends"]:   # the maker says nothing, but the public list has a last day for it
        must, out["maker_says"], out["ends"] = True, "ending", s["ends"]
    if not s["try"]:
        return {**out, "do": "unknown" if must else "nothing",
                "why": "it is being switched off and nothing listed fits: pick a replacement by hand" if must else
                "nothing newer costs the same or less"}
    new = s["try"][0]
    out["try"] = new["model"]
    now = s["usd_per_mtok"]
    ratio = new["usd_per_mtok"] / now if now else None   # list prices at one mix of tokens: an estimate, said so
    month, calls = j.get("monthly_usd"), j.get("calls_a_month")
    dearer, less = "", ""
    if ratio is not None and ratio > 1:
        dearer = f". Its list price is {ratio:.1f} times today's"
    if month and ratio is not None:
        out["saves_monthly_usd"] = round(month * (1 - ratio), 2)
        if ratio > 1:
            dearer = f". It would cost about ${month * (ratio - 1):,.2f} a month more"
        elif out["saves_monthly_usd"] >= 0.01:
            less = f". It would cost about ${out['saves_monthly_usd']:,.2f} a month less"
        if calls:
            out["test_cost_usd"] = round(j["graded"] * month / calls * (1 + ratio), 2)
    if not j["graded"]:
        return {**out, "do": "add cases", "why": "none of its cases can be graded"}
    f = forecast.look(j["graded"], base=j.get("passes", 0.9), changed=0.05)
    out["chance"] = f["clear_if_as_good"]
    saves, cost = out["saves_monthly_usd"], out["test_cost_usd"]
    if out["chance"] < 0.5:
        need = f["cases_for_80_percent"]
        return {**out, "do": "add cases", "why": (f"it is going away ({out['ends'] or 'no date yet'}). " if must else "") + f"{j['graded']} cases would probably end too close to call; "
                + (f"about {need} would settle it" if need else "more than 3,000 would be needed") + dearer}
    if must:
        return {**out, "do": "test", "why": f"it is going away ({out['ends'] or 'no date yet'})" + dearer + less}
    if ratio is None:
        return {**out, "do": "nothing", "why": "its price today is not listed, so a saving cannot be worked out"}
    if ratio >= 1 or saves is not None and saves < 0.01:
        return {**out, "do": "nothing", "why": "it would not save anything"}
    if saves is not None and cost is not None and cost > forecast.PAY_BACK_MONTHS * saves:
        return {**out, "do": "not worth it",
                "why": f"the test costs about ${cost:,.2f} and the change saves about ${saves:,.2f} a month"}
    return {**out, "do": "test", "why": f"about {1 - ratio:.0%} cheaper at list price" if saves is None else f"saves about ${saves:,.2f} a month"}


def report(found: list[dict], seen: dict, today: str) -> dict:
    """The proposals, most pressing first. One made before is not made again, unless the model is going away."""
    for x in found:
        key = f"{x['job']}: {x['model']} -> {x['try']}"
        before = seen.get(key) or {}
        x["key"], x["first_proposed"] = key, before.get("on")
        grew = (x["saves_monthly_usd"] or 0) > 1.5 * (before.get("saves") or 0)   # worth saying again
        if x["do"] == "test" and x["first_proposed"] and x["maker_says"] not in MOVES and not grew:
            x["do"], x["why"] = "already proposed", f"on {x['first_proposed']}"
    found.sort(key=lambda x: (x["do"] != "unknown", x["do"] not in ACT, x["maker_says"] not in MOVES, -(x["saves_monthly_usd"] or 0), x["job"]))
    now = [x for x in found if x["do"] in ACT or x["maker_says"] in MOVES]
    return {"date": today, "proposals": now, "rest": [x for x in found if x not in now],
            "note": "savings are list prices at your volume, an estimate. Quality is not judged here: only a test does that"}


def plain(r: dict, files: dict) -> str:
    out = []
    for x in r["proposals"]:
        if x["do"] != "test":
            out.append(f"{x['do'].upper()} {x['job']}: {x['model']}. {x['why'][:1].upper()}{x['why'][1:]}.")
            continue
        out += [f"TEST {x['job']}: {x['model']} -> {x['try']}. {x['why'][:1].upper()}{x['why'][1:]}."
                + (f" The test costs about ${x['test_cost_usd']:,.2f}." if x["test_cost_usd"] is not None else "")
                + f" Chance of a clear answer if it is as good: {x['chance']:.0%} on {x['cases']} cases.",
                f"  Ask the person first, it sends the cases out and costs money. To price it: margin-referee replay "
                f"{shlex.quote(files[x['job']])} --baseline {shlex.quote(x['model'])} --candidate {shlex.quote(x['try'])} "
                f"--cap {max(1, math.ceil(1.5 * (x['test_cost_usd'] or 0)))} --estimate"]
    if not r["proposals"]:
        out.append("Nothing to do now.")
    if blind := [f"{x['job']} ({x['model']})" for x in [*r["proposals"], *r["rest"]] if x["maker_says"] == "not checked"]:
        out.append(f"NOT CHECKED for a shutdown, no page is read for its maker: {', '.join(blind)}. Look at the maker's own notices.")
    out += [f"{x['do']}, {x['job']} ({x['model']}" + (f" -> {x['try']}" if x["try"] else "") + f"): {x['why']}" for x in r["rest"]]
    return "\n".join([*out, r["note"][:1].upper() + r["note"][1:] + "."])


def add_command(sub) -> None:
    p = sub.add_parser("propose", help="which model change is worth testing next, over every job that calls a model: shutdowns, "
                       "savings and the chance of a clear answer (free, no key)",
                       epilog="exit codes: 0 nothing to do now, 1 a test is worth running or a model is going away, 2 a job could not be "
                              "looked up, so nothing is known about it")
    p.add_argument("jobs", help=f"one line a job, like {LINE.replace('%', '%%')}. Also, if you know them: in_out (input tokens to one "
                                "output, default 3), cached (percent read from cache), passes (share of these cases that pass today, "
                                "from your last scored run, default 0.9). Case files are found from this file's own folder")
    p.add_argument("--remember", metavar="FILE", help="keep what was proposed here, so a monthly run does not repeat a "
                   "saving you have seen. A model that is going away or already changed is said every time, until its line changes")
    p.add_argument("--json", action="store_true", help="print it all as JSON")


def main(a) -> int:
    path = pathlib.Path(a.jobs)
    try:
        listed = jobs(path.read_text(encoding="utf-8"), path.parent)
        memory = pathlib.Path(a.remember) if a.remember else None
        try:
            seen = json.loads(memory.read_text()) if memory and memory.exists() else {}
        except ValueError:
            seen = None
        if not isinstance(seen, dict) or not all(
                isinstance(x, dict) and isinstance(x.get("saves"), (int, float, type(None))) for x in seen.values()):
            raise ValueError(f"{a.remember} is not a file this command wrote")
        said = {m["model"]: m for m in retiring.check(sorted({j["model"] for j in listed}))["models"]}
        rows = start.catalogue()
    except (OSError, ValueError, RecursionError) as e:
        print(f"propose: {e}", file=sys.stderr)
        return 2
    r = report([one(j, said[j["model"]], rows) for j in listed], seen, date.today().isoformat())
    print(json.dumps(r, indent=1) if a.json else plain(r, {j["job"]: str(path.parent / j["cases"]) for j in listed}))
    if memory:
        seen.update({x["key"]: {"on": x["first_proposed"] or r["date"], "saves": x["saves_monthly_usd"]}
                     for x in r["proposals"] if x["do"] == "test"})
        try:
            memory.write_text(json.dumps(seen, indent=1) + "\n")
        except OSError as e:
            print(f"propose: the report above stands, but it could not be remembered: {e}", file=sys.stderr)
            return 2
    if any(x["do"] == "unknown" for x in [*r["proposals"], *r["rest"]]):
        return 2
    return 1 if r["proposals"] else 0
