"""Does the answer rest on the pass mark? The same runs scored at other marks.

It never changes the decision, which rests on the mark chosen before the result: picking the mark
that ships would be one more try.
"""
from __future__ import annotations

import math

from margin_referee.flags import scores_say


def read(text, used: float, source: str, pf: bool) -> list:
    """The other marks in ``--also-at``. ``SystemExit`` when there is nothing to move."""
    if not text:
        return []
    if pf or source in ("deepeval", "stream"):
        raise SystemExit(f"--also-at has nothing to move: {source} files say pass or fail")
    try:
        got = sorted({float(x) for x in text.split(",")} - {used})
        if got and all(math.isfinite(x) for x in got):
            return got
    except ValueError:
        pass
    raise SystemExit("--also-at takes other pass marks, such as 0.5,0.7,0.9")


#: A mark no score reaches, and one every score clears. Whatever passes the first or fails the
#: second was never compared with the mark.
OUT_OF_REACH, UNDER_ALL = 1e18, -1e18


def compare(v: dict, used: float, others: dict, none: dict, every: dict) -> dict:
    """What the runs say at each mark. ``others`` is ``{mark: verdict}``; ``none`` and ``every``
    are the verdicts at :data:`OUT_OF_REACH` and :data:`UNDER_ALL`. ``SystemExit`` when some scores ignore the mark: a file that
    says pass or fail itself would read as an answer that holds at every mark."""
    ignored = (none["baseline_passed"] + none["candidate_passed"]
               + 2 * every["cases"] - every["baseline_passed"] - every["candidate_passed"])
    if ignored:
        raise SystemExit(f"--also-at has nothing to move: {ignored} of these results say pass or "
                         "fail themselves, so the pass mark is not applied to them")
    rows = [{"pass_mark": m, "decision": scores_say(got), "cases": got["cases"],
             "baseline_passed": got["baseline_passed"], "candidate_passed": got["candidate_passed"]}
            for m, got in sorted({**others, used: v}.items())]
    differ = [r for r in rows if r["decision"] != scores_say(v)]
    return {"used": used, "at": rows, "agree": not differ}


def say(v: dict, table: dict, words: dict) -> dict:
    """Put the marks on the finished verdict, after anything that can rewrite its reason."""
    at = {r["pass_mark"]: r["decision"] for r in table["at"]}
    differ = [r for r in table["at"] if r["decision"] != at[table["used"]]]
    v["pass_marks"] = table
    v["why"] += ("; the scores give the same answer at every pass mark tried" if not differ else
                 "; it depends on the pass mark: " + ", ".join(
                     f"{words.get(r['decision'], r['decision'])} at {r['pass_mark']:g}"
                     for r in differ))
    return v
