"""Is a dip in a pass rate over time noise, or a regression?

A scorer that grades a sample of runs every day (an LLM judge, a code check) gives a pass-rate
chart with "a few failing runs every day". Read by eye, any low day looks like a regression.
This compares the most recent day(s) against the days before them with an exact one-sided
binomial test: given the earlier failure rate, how likely is at least this many failures in this
many runs? It flags single days the same way, with a Bonferroni correction for how many days
were looked at, since the worst of thirty days always looks bad.

Input rows carry a date and a result: ``{"date": "2026-12-08", "pass": true}``, a ``score``
read against ``threshold``, or a categorical ``label`` read against ``pass_values``. JSONL or
CSV. A timestamp is cut to its day.

A label in ``abstain_values`` ("insufficient_evidence", "not_applicable") leaves the run out of
the denominator. Some scorer rubrics give such runs a passing score so they never reach
self-improvement, which also counts every run the judge could not grade as a pass and props up
the pass rate the dashboard shows.
"""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict

ALPHA = 0.05
DATE_KEYS = ("date", "day", "ts", "timestamp", "created_at")


def _day(row: dict) -> str | None:
    for k in DATE_KEYS:
        if row.get(k):
            return str(row[k])[:10]
    return None


class Days(dict):
    """{day: [passes, runs]}, plus how many runs were left out as abstentions."""
    abstained = 0


def _passed(row: dict, threshold: float, pass_values=None) -> bool | None:
    if "pass" in row and row["pass"] not in ("", None):
        v = row["pass"]
        return v if isinstance(v, bool) else str(v).strip().lower() in ("1", "true", "pass", "yes")
    if row.get("label") not in ("", None):
        if not pass_values:
            raise ValueError(f"label {row['label']!r} is categorical; name the labels that "
                             "count as a pass with --pass-values")
        return str(row["label"]) in pass_values
    if row.get("score") not in ("", None):
        return float(row["score"]) >= threshold
    return None


def _langfuse_row(score: dict, scorer: str | None, pass_values) -> dict | None:
    """A Langfuse score (v2 or v3, trace or observation level) as ``{date, pass}``. A categorical
    score passes when its label is in ``pass_values``; a boolean or numeric one by value."""
    if scorer and score.get("name") != scorer:
        return None
    label = score.get("stringValue")
    if (score.get("dataType") == "CATEGORICAL" or score.get("value") is None) and label is not None:
        if not pass_values:
            raise ValueError(f"score {score.get('name')!r} is categorical ({label!r}); "
                             "name the labels that count as a pass with --pass-values")
        return {"date": score.get("timestamp"), "label": label}
    return {"date": score.get("timestamp"), "score": score.get("value")}


def read(path: str, threshold: float = 1.0, source: str = "results", scorer: str | None = None,
         pass_values=None, abstain_values=None) -> Days:
    """{day: [passes, runs]}; rows with no day or no result are skipped, and rows labelled with
    an ``abstain_values`` label are counted in ``.abstained`` instead. ``source="langfuse"``
    reads a scores export (a JSON list, ``{"data": [...]}`` pages, or JSONL)."""
    with open(path, newline="") as fh:
        if path.endswith(".csv"):
            rows = list(csv.DictReader(fh))
        else:
            text = fh.read()
            try:
                doc = json.loads(text)
                rows = (doc.get("data", [doc]) if isinstance(doc, dict) else doc)
            except json.JSONDecodeError:
                rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise ValueError(f"{path} holds no rows: expected a list of objects, one per result")
    if source == "langfuse":
        rows = [r for r in (_langfuse_row(s, scorer, pass_values) for s in rows) if r]
    days: dict = defaultdict(lambda: [0, 0])
    abstained = 0
    for row in rows:
        d = _day(row)
        if d is None:
            continue
        if abstain_values and str(row.get("label")) in abstain_values:
            abstained += 1
            continue
        ok = _passed(row, threshold, pass_values)
        if ok is None:
            continue
        days[d][0] += ok
        days[d][1] += 1
    out = Days(days)
    out.abstained = abstained
    return out


def tail_at_least(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p), exact."""
    if k <= 0:
        return 1.0
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    lp, lq = math.log(p), math.log1p(-p)
    return min(1.0, sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                                 + i * lp + (n - i) * lq) for i in range(k, n + 1)))


class NotEnoughData(ValueError):
    pass


def report(days: dict, recent: int = 1, alpha: float = ALPHA) -> dict:
    abstained = getattr(days, "abstained", 0)
    order = sorted(days)
    if len(order) <= recent:
        raise NotEnoughData(f"need more than {recent} day(s) to have a baseline; got {len(order)}")
    base, last = order[:-recent], order[-recent:]
    bp, bn = sum(days[d][0] for d in base), sum(days[d][1] for d in base)
    rp, rn = sum(days[d][0] for d in last), sum(days[d][1] for d in last)
    # A baseline with no failures would call any single failure impossible; use the rule-of-three
    # upper bound on its failure rate instead, so one failure is not a "regression".
    fail = (bn - bp) / bn if bp < bn else min(1.0, 3.0 / bn)
    p_recent = tail_at_least(rn - rp, rn, fail)
    flagged = []
    for d in order:
        ok, n = days[d]
        p = tail_at_least(n - ok, n, fail)
        if p < alpha / len(order):
            flagged.append({"day": d, "passed": ok, "runs": n, "p": round(p, 6)})
    regression = p_recent < alpha
    return {
        "baseline": {"days": len(base), "passed": bp, "runs": bn, "pass_rate": bp / bn},
        "recent": {"days": last, "passed": rp, "runs": rn, "pass_rate": rp / rn if rn else None,
                   "p": round(p_recent, 6)},
        "regression": regression,
        "days_out_of_band": flagged,
        "abstained": abstained,
        "summary": (f"recent {rp}/{rn} passed vs baseline {bp}/{bn} "
                    f"({100 * bp / bn:.1f}%): p={p_recent:.4f}, "
                    + ("a REGRESSION, more failures than the baseline explains"
                       if regression else "within noise for this many runs")
                    + (f"; {abstained} abstained runs left out of every count" if abstained
                       else "")),
    }
