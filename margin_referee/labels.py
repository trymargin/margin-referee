"""Labels another tool already gave your cases, used to split the verdict.

Many teams have a model label every run (what was asked, which policy applied) to monitor or search
it. Those labels cost nothing to use again: a change that holds on the whole suite can be proven
worse on one kind of request. A row is ``{"case": "c7", "label": "send_email"}``.

A label must describe the QUESTION, never the answer. Split by "completed" or "failed" and each part
is chosen by the result being measured, so its comparison means nothing. Nothing here can see which
kind a label is, but one case with two labels usually came from labelling each run's answer, so that
is refused.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import replace
from typing import Callable, NamedTuple, Optional


class Labels(NamedTuple):
    """``of`` is ``{case id: label}``; ``traffic`` is how much real traffic each label carries."""
    of: dict
    traffic: Optional[dict] = None


def read_traffic(text: str) -> dict:
    """``{label: share}`` from ``{"send_email": 5400, "look_up": 1200}``: counts or shares, in any
    unit, scaled to add up to 1."""
    try:
        got = json.loads(text)
    except ValueError:
        got = None
    ok = isinstance(got, dict) and got and all(
        isinstance(n, (int, float)) and not isinstance(n, bool) and math.isfinite(n) and n >= 0
        for n in got.values())
    if not ok or sum(got.values()) <= 0:
        raise ValueError('it is one JSON object of how often each label happens, such as '
                         '{"send_email": 5400, "look_up": 1200}')
    total = sum(got.values())
    if not math.isfinite(total):
        raise ValueError("the counts are too large to add up")
    return {str(k).strip()[:64]: n / total for k, n in got.items()}


#: A label with at least this share of traffic is named when the suite barely tests it.
MATTERS = 0.05


def against_traffic(seg_of: dict, traffic: dict, paired, min_cases: int) -> tuple:
    """``(weight of each case, how the suite compares with real traffic)``. Each label's share of
    traffic is split evenly over its paired cases."""
    n = Counter(seg_of[c] for c in paired if c in seg_of)
    total = sum(n.values())
    weight = {c: traffic[seg_of[c]] / n[seg_of[c]] for c in paired
              if traffic.get(seg_of.get(c, ""), 0) > 0}
    rows = [{"label": k, "cases": n[k], "suite_share": round(n[k] / total, 4) if total else 0.0,
             "traffic_share": round(traffic.get(k, 0.0), 4)}
            for k in sorted(n.keys() | traffic.keys(), key=lambda k: (-traffic.get(k, 0.0), k))]
    thin = [r for r in rows if r["traffic_share"] >= MATTERS and r["cases"] < min_cases]
    off = sum(abs(r["suite_share"] - r["traffic_share"]) for r in rows) / 2
    covered = sum(traffic.get(k, 0.0) for k in n)
    covers = "your traffic" if covered > 0.995 else \
        f"the {covered:.0%} of your traffic this suite tests"
    said = (f"{off:.0%} of the suite would have to be other kinds of case to match your traffic"
            + ("".join(f"; {r['label']} is {r['traffic_share']:.0%} of traffic and has {r['cases']} "
                       f"case(s)" for r in thin[:5])))
    return weight, {"labels": rows, "barely_tested": [r["label"] for r in thin],
                    "covered_share": round(covered, 4), "covers": covers,
                    "mismatch_share": round(off, 4), "summary": said}


_WORST = ("do_not_ship", "not_enough_evidence", "ship_if_worth_the_cost", "ship")


def both_ways(ev, seg_of: dict, verdict: Callable) -> dict:
    """The verdict split by the source's own segments, and split by ``seg_of``. The worse of the
    two stands, so labels can hold a change back and can never clear a segment the source already
    proves worse. A release-critical name is looked for where it exists."""
    from margin_referee.flags import can_say
    named, own = set(seg_of.values()), set((ev.seg_of or {}).values())
    mine = tuple(c for c in ev.critical if c in named)
    base = verdict(replace(ev, critical=tuple(c for c in ev.critical
                                              if c in own or c not in named)))
    split = verdict(replace(ev, seg_of=seg_of, critical=mine))

    def rank(v):
        # what it can still become counts, not only what it says now: a model judge's numbers may
        # lift it later, and then only the split kept here can hold it for its flagged runs
        return _WORST.index(can_say(v)), _WORST.index(v["decision"])
    first, second = (base, split) if own else (split, base)
    v, other = (first, second) if rank(first) <= rank(second) else (second, first)
    if v.get("split_route") and any(s["worse"] for s in other["segments"] or []):
        v.pop("split_route")   # what one split would route, the other proves worse somewhere
    v["segments"] = (base["segments"] or []) + [{**s, "from": "labels"} for s in split["segments"] or []]
    return v


def read(text: str) -> dict:
    """``{case id: label}`` from JSON lines ``{"case", "label"}``."""
    out: dict = {}
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            row = None
        ok = isinstance(row, dict) and all(
            isinstance(row.get(k), (str, int)) and not isinstance(row.get(k), bool)
            and str(row[k]).strip() for k in ("case", "label"))
        if not ok:
            raise ValueError(f'line {n} is not {{"case": "c7", "label": "send_email"}}')
        case, label = str(row["case"]), str(row["label"]).strip()[:64]
        if out.setdefault(case, label) != label:
            raise ValueError(f"case {case!r} has two labels, {out[case]!r} and {label!r}. A label "
                             "describes the question, which is the same for both runs, not the "
                             "answer one of them gave")
    if not out:
        raise ValueError("the file labels no case")
    return out


def names(keys) -> dict:
    """``{name a person would use: {case keys}}``: a source's key (``record:r7``), and the part
    after its prefix."""
    out: dict = {}
    for k in keys:
        for name in {str(k), str(k).split(":", 1)[-1], str(k).split("@", 1)[0]}:
            out.setdefault(name, set()).add(k)
    return out


def segments(labels: dict, keys) -> tuple:
    """``({case key: label}, counts)``. Labels for cases these runs do not have are ignored and
    counted, since a label file usually covers far more. ``LookupError`` when none matches."""
    labels = labels.of if isinstance(labels, Labels) else labels
    by_name = names(keys)
    seg_of = {next(iter(got)): label for case, label in labels.items()
              if len(got := by_name.get(case, ())) == 1}
    if not seg_of:
        raise LookupError(f"none of the {len(labels)} labelled cases is in these runs, whose ids "
                          f"look like {', '.join(sorted(map(str, keys))[:2])[:120]!r}")
    return seg_of, {"labelled": len(seg_of), "unlabelled": len(set(keys)) - len(seg_of),
                    "labels_not_used": len(labels) - len(seg_of)}
