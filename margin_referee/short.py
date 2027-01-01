"""``check --short``: the same verdict as a few lines for a person who will not read a report.

Is it worse, on which job, how sure, why, and what to do. Nothing here decides anything: the words
come from the verdict that was already reached, and the exit code stays the same.
"""
from __future__ import annotations

import json
from math import comb


def luck(lost: int, won: int, looks: int = 1) -> float:
    """How often chance alone moves at least this many of the changed cases the wrong way, when the
    change does nothing; times the number of jobs looked at, because one of many always stands out."""
    n = lost + won
    return min(1.0, looks * sum(comb(n, k) for k in range(lost, n + 1)) / 2 ** n) if n else 1.0


def odds(p: float) -> str:
    return "fewer than 1 time in 1,000" if p < 0.001 else f"about 1 time in {round(1 / p):,}"


def some(cases: list, most: int = 5) -> str:
    more = len(cases) - most
    return ", ".join(cases[:most]) + (f" and {more} more" if more > 0 else "")


def worded(case: str) -> str:
    """The case as the person wrote it, not as our key for it."""
    try:
        return str(json.loads(case[6:])) if case.startswith("input:") else case
    except ValueError:
        return case


def count(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 's'}"


def plain(v: dict) -> str:
    jobs = v.get("segments") or []
    bad = [s for s in jobs if s.get("worse")]
    cases = [worded(str(c)) for c in v.get("worse_cases") or []]
    each = v.get("every_try") or {}
    def now_(by_rate):
        if by_rate:
            return "pass less often now"
        # with several tries, a lost case failed one of them; it may still pass the rest
        return "passed every try before and failed at least one now" if each else "passed before and fail now"
    now = now_(each.get("decided"))
    lost, won, n = v.get("lost") or 0, v.get("won") or 0, v.get("cases") or 0
    out, broken = [], (v.get("rules") or {}).get("vetoed_by")
    allows = abs((v.get("quality_gap") or {}).get("bar_allows_points") or 0)
    if v["answer"] == "blocked by your rule" or (v["answer"] == "got worse" and not bad and (broken or not lost)):
        out.append("STOPPED BY A RULE, not by the count of lost cases. Keep the old version until it is met.")
    elif not n:
        out.append("NOTHING WAS COMPARED. This is not a pass.")
    elif v["answer"] == "got worse":
        where = f", on {' and '.join(s['segment'] for s in bad)}" if bad else ""
        out.append(f"WORSE{where}. Keep the old version{' there' if bad else ''}.")
        for s in bad or [{"segment": None, "lost": lost, "won": won, "cases": n}]:
            name = f"{s['segment']}: " if s["segment"] else ""
            back = f", {s['won']} went the other way" if s["won"] else ""
            p = luck(s["lost"], s["won"], (len(jobs) or 1) * max(1, v.get("candidates_tried") or 1))
            # a must-pass case can stop a release over one loss, and cases that belong together are
            # fewer chances than they look: then no odds are claimed
            independent = "group" not in (v.get("basis") or "") and not v.get("judge") and not v.get("judge_false_pass_rate") and not each
            sure = f" Luck alone does that {odds(p)}." if p <= 0.05 and independent else ""
            out.append(f"{name}{s['lost']} of {count(s['cases'], 'case')} {now_(s.get('by_rate', each.get('decided') and s['segment'] is None))}{back}.{sure}")
    elif v["answer"].startswith("holds up"):
        out.append(f"NOT WORSE by more than the {allows:.3g} points your bar allows, as far as these cases can show.")
        out.append(f"{count(n, 'case')}: {lost} {now}, {won} the other way.")
    else:
        out.append("CANNOT SAY. This is not a pass.")
        out.append(f"{count(n, 'case')}: {lost} {now}, {won} the other way. "
                   "That can be luck, or a small loss.")
    if each:
        out.append(f"Over every try, cases passed {each['baseline_pass_rate']:.1%} of the time before and {each['candidate_pass_rate']:.1%} after.")
    if cases:
        out.append(f"Look at: {some(cases)}.")
    if bad:
        rest = [s for s in jobs if not s.get("worse")]
        if rest:
            out.append("Not shown to be worse, which is not the same as fine: "
                       + ", ".join(f"{s['segment']} ({s['lost']} {'pass less often' if s.get('by_rate') else 'lost'} of {s['cases']})" for s in rest) + ".")
    if v["answer"] != "got worse" and cases and not each:  # tried more than once, luck shows
        out.append("If the job and its check always answer the same for the same input, each of those is a real "
                   "mistake the new version makes, not luck: fix it, or write down why it is fine.")
    if v.get("unanswered"):
        out.append(f"{count(v['unanswered'], 'case')} had no answer to compare and count for nothing here.")
    # a verdict can rest on more than these counts: a rule, a critical case, a run cut short
    out.append(f"The check's own reason: {v['why']}.")
    return "\n".join(out)


def say(v: dict) -> bool:
    print(plain(v))
    return True
