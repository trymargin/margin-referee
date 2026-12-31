"""``accepted``: what an accepted answer cost, and how often a person changed one.

A bill for tokens says nothing about work somebody could use. This divides all of the money, wasted
answers included, by the answers a person took, and says how many of those they had to change first.
No model is called and nothing leaves the machine.

    margin-referee accepted decisions.jsonl

The input is the log ``corrections`` reads, one line for each decision a person made, plus the cost:

  {"id": "p1/total", "answer": "p1", "decision": "edited", "cost_usd": 0.012, "at": "2027-01-08"}

* ``decision``: ``approved``, ``edited`` or ``rejected``. ``"batch": true`` marks one tap that approved many.
* ``answer``: what the person took or refused as one thing, when it has several fields. Left out, each
  line is one answer. One field edited makes the answer edited; one rejected makes it rejected.
* ``cost_usd``: everything spent to make it, retries and checks too; put it all on one line of the answer,
  or its share on every line.

Two more, if you have them, say how long people took. Both work like ``cost_usd``: the total on one line of
the answer, or a share on every line.

* ``review_seconds``: how long a person looked at THIS answer. When several answers share a page, split the
  time between them: the page's time on each of ten answers counts it ten times. Leave out time nobody was
  there. Not known? Leave it out, and it is said to be missing, never counted as 0.
* ``help_minutes``: what your own side spent fixing or explaining it.

A line with the same ``id`` (and ``field``, if given) as an earlier one replaces it: somebody undid
a decision and decided again. The newest ``at`` counts, or the later line where the dates do not
say. Its cost and its times are the highest of them, so when the answer was made again, write the total so far.

An answer approved in a batch counts as accepted, but not as read: nobody looked, so it says nothing
about how often a person changes one. Leave out answers nobody has decided on yet, and their cost.
When any answer has no cost, the figure is a floor and says so.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from datetime import date, datetime

from margin_referee import files

DECISIONS = ("approved", "edited", "rejected")
# what a line may carry, and how it is described when it is wrong
AMOUNTS = {"cost_usd": "dollars", "review_seconds": "seconds", "help_minutes": "minutes"}
LONG = 15 * 60   # seconds on one answer: more than this and the page may just have been open


def between(k: int, n: int) -> tuple:
    """The Wilson interval, 95%: what the true share could be when n answers are a sample."""
    z, p = 1.96, k / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (mid - half) / (1 + z * z / n)), min(1.0, (mid + half) / (1 + z * z / n))


def when(at, n: int):
    """The ``at`` of line ``n``: a date, a time, or None when it has none."""
    if at in (None, ""):
        return None
    try:
        text = str(at).strip()
        return date.fromisoformat(text) if len(text) == 10 else datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        raise ValueError(f"line {n}: \"at\" must look like 2027-01-08 or 2027-01-08T14:30:00Z") from None


def replaces(new, old) -> bool:
    """Is the later line the newer decision? Unless the dates say otherwise: logs are written in order."""
    if new is None or old is None:
        return True
    if isinstance(new, datetime) and isinstance(old, datetime):
        if (new.tzinfo is None) == (old.tzinfo is None):
            return new >= old
    return new.isoformat()[:10] >= old.isoformat()[:10]   # as exact as the less exact of the two


def read(text: str) -> dict:
    """Answers by shop and name: their worst decision, whether anybody read them, and their cost."""
    out: dict = {}
    newest: dict = {}
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            raise ValueError(f"line {n} is not JSON") from None
        if not isinstance(row, dict) or row.get("decision") not in DECISIONS:
            raise ValueError(f"line {n}: \"decision\" must be approved, edited or rejected")
        name = row.get("answer") or row.get("id")
        if name in (None, ""):
            raise ValueError(f"line {n} has no \"answer\" and no \"id\"")
        for key, unit in AMOUNTS.items():
            x = row.get(key)
            if x is not None and (isinstance(x, bool) or not isinstance(x, (int, float)) or not 0 <= x < 1e9):
                raise ValueError(f"line {n}: \"{key}\" must be a number of {unit}, 0 or more")
        if row.get("batch") is True and row["decision"] != "approved":
            raise ValueError(f"line {n}: \"batch\" is one tap that approved many, so it cannot be {row['decision']}")
        at = when(row.get("at"), n)
        # decided, undone and decided again: the same line of the same answer counts once, as it ended
        same = (str(row.get("shop") or ""), str(name), str(row.get("id") or f"line {n}"), str(row.get("field") or ""))
        old = newest.get(same)
        most = {k: max((x[k] for x in (row, old) if x and x.get(k) is not None), default=None) for k in AMOUNTS}
        if old is None or replaces(at, old["at"]):
            newest[same] = old = {**row, "at": at}
        old.update(most)   # made again for more money: the total is what it cost
    for (shop, name, *_), row in newest.items():
        got = out.setdefault((shop, name),
                             {"decision": "approved", "read": False, "lines": 0, **{k: [] for k in AMOUNTS}})
        got["decision"] = max(got["decision"], row["decision"], key=DECISIONS.index)
        got["read"] |= row.get("batch") is not True
        got["lines"] += 1
        for k in AMOUNTS:
            got[k] += [] if row[k] is None else [row[k]]
    if not out:
        raise ValueError("no decisions in it")
    for x in out.values():
        # one line may carry the whole of it, or each its own share; anything between has a hole in it
        for k in AMOUNTS:
            x[k], x[k + " whole"] = math.fsum(x[k]) if x[k] else None, len(x[k]) in (1, x["lines"])
    return out


def count(answers: list) -> dict:
    by = {d: [x for x in answers if x["decision"] == d] for d in DECISIONS}
    taken = len(by["approved"]) + len(by["edited"])
    seen = [x for x in answers if x["read"]]
    changed = sum(x["decision"] != "approved" for x in seen)
    spent = math.fsum(x["cost_usd"] or 0 for x in answers)
    unknown = sum(not x["cost_usd whole"] for x in answers)
    none = all(x["cost_usd"] is None for x in answers)
    looked = [x["review_seconds"] for x in seen if x["review_seconds"] is not None and x["review_seconds whole"]]
    helped = [x["help_minutes"] for x in answers if x["help_minutes"] is not None]
    low, high = between(changed, len(seen)) if seen else (None, None)
    return {"answers": len(answers), "accepted": taken, "accepted_as_they_were": len(by["approved"]),
            "accepted_after_a_change": len(by["edited"]), "rejected": len(by["rejected"]),
            "read_by_a_person": len(seen), "changed_or_rejected": changed,
            "changed_share": changed / len(seen) if seen else None, "changed_share_between": [low, high],
            "spent_usd": None if none else spent, "answers_with_cost_missing": unknown,
            "cost_per_accepted_usd": spent / taken if taken and not none else None,
            "cost_is_a_floor": bool(unknown) and not none,
            "review_minutes": math.fsum(looked) / 60 if looked else None,
            "usual_review_seconds": statistics.median(looked) if looked else None,
            "answers_with_review_time": len(looked), "answers_over_15_minutes": sum(x > LONG for x in looked),
            "minutes_on_those": math.fsum(x for x in looked if x > LONG) / 60 if looked else None,
            "help_minutes": math.fsum(helped) if helped else None, "answers_with_help_time": len(helped),
            "help_is_a_floor": any(x["help_minutes"] is not None and not x["help_minutes whole"] for x in answers)}


def money(x: float) -> str:
    """Cents from a dollar up, two figures that matter below it: $4.16, $0.30, $0.018, $0.000012."""
    if x >= 0.995 or not x:
        return f"${x:,.2f}" if x else "$0"
    return f"${x:.{max(2, 1 - math.floor(math.log10(x)))}f}"


def spell(seconds: float) -> str:
    """12 seconds, 1 minute, 2.5 minutes, 125 minutes."""
    if seconds < 59.5:
        n, unit = f"{seconds:.0f}", "second"
    else:
        n, unit = f"{seconds / 60:.0f}" if seconds >= 597 else f"{seconds / 60:.1f}".replace(".0", ""), "minute"
    return f"{n} {unit}{'' if n == '1' else 's'}"


def plain(r: dict) -> str:
    out = [f"{r['accepted']:,} of {r['answers']:,} answers were accepted: {r['accepted_as_they_were']:,} as they "
           f"were, {r['accepted_after_a_change']:,} after a person changed them. {r['rejected']:,} rejected."]
    if r["cost_per_accepted_usd"] is None:
        out.append("What an accepted answer cost: not known, "
                   + ("no answer carries a cost." if r["accepted"] else "none was accepted."))
    else:
        least = "at least " if r["cost_is_a_floor"] else ""
        out.append(f"An accepted answer cost {least}{money(r['cost_per_accepted_usd'])}: {money(r['spent_usd'])} for "
                   f"everything, rejected answers too, over {r['accepted']:,} accepted."
                   + (f" Answers with a cost missing: {r['answers_with_cost_missing']:,}." if least else ""))
    n = r["read_by_a_person"]
    if n:
        low, high = r["changed_share_between"]
        out.append(f"A person changed or rejected {r['changed_or_rejected']:,} of the {n:,} they read "
                   f"({r['changed_share']:.0%}; going by these, the usual share is between {low:.0%} and {high:.0%}).")
    if r["answers_with_review_time"]:
        k, long = r["answers_with_review_time"], r["answers_over_15_minutes"]
        out.append(f"Reading usually took {spell(r['usual_review_seconds'])} an answer, {spell(r['review_minutes'] * 60)} "
                   f"in all, for the {k:,} of {n:,} with a time."
                   + (f" {long:,} took over 15 minutes, {spell(r['minutes_on_those'] * 60)} of that: was somebody "
                      "there all the time?" if long else ""))
    if r["help_minutes"] is not None:
        least = "at least " if r["help_is_a_floor"] else ""
        out.append(f"Your side spent {least}{spell(r['help_minutes'] * 60)} helping, written down for "
                   f"{r['answers_with_help_time']:,} of {r['answers']:,} answers.")
    if n < r["answers"]:
        out.append(f"{r['answers'] - n:,} went through in a tap that approved many: nobody read those, so they say "
                   "nothing about quality.")
    return "\n".join(out)


def main(a) -> int:
    try:
        got = read(files.text(a.file))
    except (OSError, ValueError) as exc:
        print(f"accepted: {exc}", file=sys.stderr)
        return 2
    shops = sorted({shop for shop, _ in got})
    if a.shop is not None and a.shop not in shops:
        print(f"accepted: no decisions for {a.shop!r} in it", file=sys.stderr)
        return 2
    if a.shop is None and len(shops) > 1:
        some = "some lines name no shop" if "" in shops else f"{len(shops)} shops in it"
        print(f"accepted: {some}. Name one with --shop: one number over different customers describes none",
              file=sys.stderr)
        return 2
    r = count([x for (shop, _), x in got.items() if a.shop in (None, shop)])
    print(json.dumps(r, indent=1) if a.json else plain(r))
    return 0


def add_command(sub) -> None:
    p = sub.add_parser("accepted", help="what an accepted answer cost, and how often a person changed one, "
                       "from your own log of decisions (free, no network)",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                       epilog="exit codes: 0 the numbers were made, 2 they could not be")
    p.add_argument("file", help="decisions, JSON lines (described above)")
    p.add_argument("--shop", help="the one customer to count, when the file holds several")
    p.add_argument("--json", action="store_true")
