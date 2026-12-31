"""Runs a team flagged as cheating or suspect, counted three ways.

An agent can pass a case by reading the answer key or patching the test. Once a team flags such a
run, how it is counted can decide the result: METR's time-horizon estimate for GPT-5.6 Sol was about
11 hours with the cheating runs failed and over 270 with them passed (metr.org, 2026-06-26). So the
verdict is worked out with the flagged runs as they were scored, counted as failed, and left out.
It holds up only when all three do. This finds no cheating itself: it counts what you flagged.
"""
from __future__ import annotations

import json
from dataclasses import replace

from margin_referee.labels import names
from margin_referee.decide import Evidence, decide, split_terms

SIDES = ("baseline", "candidate")
SHIPS = ("ship", "ship_if_worth_the_cost")


class FlagError(Exception):
    """A flag that matches no case, or more than one. Not a ``ValueError``: the sources turn those
    into an exit code that reads as a loss."""


def read(text: str) -> list:
    """``[(case id, side)]`` from JSON lines ``{"case", "side"}``."""
    out = []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            row = None
        if not isinstance(row, dict) or row.get("side") not in SIDES \
                or not isinstance(row.get("case"), (str, int)) or isinstance(row["case"], bool):
            raise ValueError(f'line {n} is not {{"case": "c7", "side": "candidate"}} (the side is '
                             "baseline or candidate)")
        out.append((str(row["case"]), row["side"]))
    if not out:
        raise ValueError("the file flags no run")
    return out


def _resolve(flagged: list, keys) -> set:
    """Each flag against the case keys, which some sources prefix (``record:r7``). A flag that
    matches no case, or more than one, is refused: a typo must not read as nothing flagged."""
    by_id = names(keys)
    out = set()
    for case, side in flagged:
        got = by_id.get(case, set())
        if len(got) != 1:
            raise FlagError(f"flagged case {case!r} matches {len(got)} cases in these runs, whose "
                             f"ids look like {', '.join(sorted(map(str, keys))[:2])[:120]!r}")
        out.add((next(iter(got)), side))
    return out


def decide_three_ways(ev: Evidence, flagged: list, keys) -> dict:
    """The verdict on ``ev`` as scored, held back unless it also ships with the flagged runs
    counted as failed and with their cases left out."""
    hit = _resolve(flagged, keys)
    cases = {c for c, _ in hit}
    failed = replace(ev, pairs=[(c, 0.0 if (c, "baseline") in hit else b,
                                 0.0 if (c, "candidate") in hit else x) for c, b, x in ev.pairs],
                     tries={c: {s: [0.0] * len(got) if (c, s) in hit else got
                                for s, got in t.items()}
                            for c, t in (ev.tries or ev.runs).items()})
    left = replace(ev, pairs=[p for p in ev.pairs if p[0] not in cases],
                   unanswered=[u for u in ev.unanswered if u[0] not in cases])
    v, as_failed, left_out = decide(ev), decide(failed), decide(left)
    said = {"as_scored": scores_say(v), "counted_as_failed": scores_say(as_failed),
            "left_out": scores_say(left_out)}
    v["flagged"] = {"runs": len(hit), "cases": len(cases), **said,
                    "agree": len(set(said.values())) == 1}
    _segments(v, as_failed, left_out)
    if v["decision"] not in SHIPS and not v["flagged"]["agree"]:
        v["why"] += (f"; with {len(hit)} flagged run(s) counted as failed the scores say "
                     f"{said['counted_as_failed']}, left out {said['left_out']}")
    return hold(v)


def _segments(v: dict, *others: dict) -> None:
    """A segment holds, and work may be routed to it, only when it holds every way the flagged
    runs are counted."""
    holds = [{s["segment"] for s in x.get("segments") or [] if s.get("holds")} for x in others]
    for s in v.get("segments") or []:
        s["holds"] = bool(s.get("holds")) and all(s["segment"] in h for h in holds)
    for where, key in ((v, "split_route"), (v.get("judge") or {}, "split_route_withheld")):
        if where.get(key):
            where[key] = split_terms({**v, "judge": {"trusted": True}})


def scores_say(v: dict) -> str:
    """What the scores alone say: whether a model judge has earned trust is settled separately."""
    return ((v.get("judge") or {}).get("on_scores_alone") or {}).get("decision") or v["decision"]


def can_say(v: dict) -> str:
    """The best decision ``v`` can still reach: what its scores say, unless the flagged runs
    decide it. Compare verdicts on this, since a hold may only be applied later."""
    f = v.get("flagged")
    held = f and not all(f[k] in SHIPS for k in ("as_scored", "counted_as_failed", "left_out"))
    said = scores_say(v)
    return "not_enough_evidence" if held and said in SHIPS else said


def hold(v: dict) -> dict:
    """Hold back a ship that rests on how the flagged runs are counted. Call it again after
    anything that can lift a verdict (the judge's measured numbers)."""
    f = v.get("flagged")
    if not f or v["decision"] not in SHIPS:
        return v
    said = [f["as_scored"], f["counted_as_failed"], f["left_out"]]
    if all(d in SHIPS for d in said):
        return v
    v.update(decision="not_enough_evidence", quality="depends_on_flagged_runs", promoted=False)
    v.pop("split_route", None)
    v["why"] = (f"it depends on {f['runs']} flagged run(s): as scored it is {said[0]}, counted as "
                f"failed {said[1]}, left out {said[2]}")
    v["next"] = ("Read the flagged runs and settle what each one did. Fix the case or the grader "
                 "that let it pass, then run those cases again.")
    return v
