"""Does the case set cover the risk? A review of the CASES, not a comparison of models.

A verified signature says the result was not edited. It does not say the cases cover what a
reviewer cares about. This lists what a reviewer would point at: cases that cannot fail,
inputs that repeat, segments too thin to decide anything, a suite that cannot tell two models
apart, and (given the clause) words the clause uses that no case mentions.

Pure and offline; it reads what ``fit`` reads and reuses ``checkup`` for every count it shares
with it. Report only: nothing here changes a verdict, and "never failed" is never "broken".
"""
from __future__ import annotations

import json
import re
from typing import Optional

from margin_referee import checkup, stats

#: Two inputs whose word sets overlap at least this much are near-duplicates.
NEAR = 0.85
#: The near-duplicate scan compares every pair, so it stops here and says so.
NEAR_MAX_CASES = 1000
#: A clause word shorter than this is a function word, not a requirement.
CLAUSE_MIN_CHARS = 5
#: Fewer failing trials than this and two models giving one answer is too easily chance.
KEY_REVIEW_MIN_FAILS = 3
#: "Most" failing trials: with three fails all must agree, with four, three.
KEY_REVIEW_SHARE = 0.75
_STOP = frozenset("""about above after again also another any are because been before being
between both can could does during each either every from have having into its may might more
most must need needs not only other our shall should such than that their them then there these
they this those through under until upon very were what when where which while will with within
without would your""".split())


def _words(text: str) -> list:
    return re.findall(r"[a-z0-9]+", text.lower())


def _input(case) -> str:
    return " ".join(m["content"] if isinstance(m.get("content"), str)
                    else json.dumps(m.get("content"), default=str) for m in case.messages)


def _issue(kind: str, says: str) -> dict:
    return {"kind": kind, "says": says}


def cannot_fail(results: list) -> tuple:
    """``(rows, issues)``: cases whose result never changed. A row is an issue only with evidence
    beyond one run of one model: at least the run floor, or two or more models each run on it."""
    vec: dict = {}
    for r in results:
        vec.setdefault(r.case, []).append(r.passed)
    models = len({r.model for r in results})
    rows = checkup.constant_checks(vec)
    firm = [r for r in rows if r["enough_runs"] or (models >= 2 and r["runs"] >= 2)]
    issues = [_issue(f"never {r['never']}", f"{r['name']}: {r['says']}") for r in firm]
    return rows, issues


def repeated_inputs(cases: list) -> dict:
    """Groups of case ids with the same input (exact) or word sets overlapping at least
    :data:`NEAR` (near). Only inputs of five or more words are compared for near copies."""
    words = {c.id: _words(_input(c)) for c in cases}
    same: dict = {}
    for cid, w in words.items():
        same.setdefault(" ".join(w), []).append(cid)
    exact = [ids for ids in same.values() if len(ids) > 1]
    near, skipped = [], len(cases) > NEAR_MAX_CASES
    if not skipped:
        keep = [(ids[0], set(words[ids[0]])) for ids in same.values()
                if len(ids) == 1 and len(words[ids[0]]) >= 5]
        for i, (a, sa) in enumerate(keep):
            for b, sb in keep[i + 1:]:
                if len(sa & sb) / len(sa | sb) >= NEAR:
                    near.append([a, b])
    return {"exact": exact, "near": near, "near_skipped": skipped, "distinct": len(same)}


def thin_segments(cases: list) -> dict:
    counts: dict = {}
    for c in cases:
        if c.segment:
            counts[c.segment] = counts.get(c.segment, 0) + 1
    return {"segments": counts,
            "thin": sorted(s for s, n in counts.items() if n < checkup.MIN_SEGMENT_CASES)}


def clause_words(clause: str, cases: list) -> dict:
    """The words of ``clause`` that no case input, id, segment, group or tag uses. A keyword
    match on the first six letters, so "refund" meets "refunds"; it cannot see meaning."""
    # ponytail: prefix match, no stemmer; add one if reviewers hit false gaps on verbs
    have = {w[:6] for c in cases for w in
            _words(" ".join([_input(c), c.id, c.segment, c.group, *c.tags]))}
    want = sorted({w for w in _words(clause) if len(w) >= CLAUSE_MIN_CHARS and w not in _STOP})
    return {"clause_words": len(want), "unmentioned": [w for w in want if w[:6] not in have]}


def _canon(x) -> str:
    """One answer in a form two models can be compared in: JSON with its keys sorted, else the
    text with case and spacing ignored."""
    if isinstance(x, str):
        try:
            x = json.loads(x)
        except ValueError:
            return " ".join(x.split()).casefold()
    return "" if x is None else json.dumps(x, sort_keys=True, default=str)


def _said(row: dict) -> Optional[tuple]:
    """What the model answered: its text and the tools it called (call ids left out, they differ
    every time). None when the row keeps neither."""
    calls = row.get("tool_calls")
    fns = [c.get("function") or {} for c in calls if isinstance(c, dict)] \
        if isinstance(calls, list) else []
    sig = (_canon(row.get("answer", row.get("output"))),
           tuple((str(f.get("name")), _canon(f.get("arguments"))) for f in fns))
    return sig if any(sig) else None


def key_review(rows: list, *, scorer: Optional[str] = None, threshold: float = 1.0,
               run_suffix: Optional[str] = None) -> Optional[list]:
    """Cases whose answer key may be wrong: most failing trials gave the SAME answer and at
    least two models gave it. A prompt for a person, never a verdict: models can share a blind
    spot. None when no failing row keeps an answer, or the whole file holds fewer than three
    different answers: with only yes and no, every wrong answer is the same one. Returns ids and
    counts, never answer text."""
    fails: dict = {}
    seen: set = set()
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or row.get("error"):
            continue
        if (said := _said(row)) is None:
            continue
        seen.add(said)
        if checkup._score(row, scorer, threshold)[0] is False:
            model = str(row.get("model") or checkup._meta(row).get("model")
                        or row.get("side") or "")
            fails.setdefault(checkup._case_key(row, i, run_suffix)[0], []).append((said, model))
    if not fails or len(seen) < 3:
        return None
    out = []
    for case, got in sorted(fails.items()):
        by: dict = {}
        for said, model in got:
            by.setdefault(said, []).append(model)
        same = max(by.values(), key=len)
        if (len(got) >= KEY_REVIEW_MIN_FAILS and len(same) >= KEY_REVIEW_SHARE * len(got)
                and len(set(same) - {""}) >= 2):
            out.append({"case": case, "same_answer": len(same), "failing": len(got),
                        "models": sorted(set(same) - {""})})
    return out


def audit(cases: list, results: list, *, clause: Optional[str] = None,
          candidates: int = 1, review: Optional[list] = None) -> dict:
    issues: list = []
    floor = stats.gate_floor(max(1, candidates))
    out: dict = {"cases": len(cases), "results": len(results), "gate_floor": floor}
    if len(cases) < floor:
        issues.append(_issue("suite too small", f"{len(cases)} cases, under the {floor} the "
                             "gate needs to decide anything"))
    if results:
        rows, found = cannot_fail(results)
        out["constant_cases"] = rows[:50]
        issues += found
    else:
        out["constant_cases"] = "not measured: supply scored runs (--results)"
    rep = repeated_inputs(cases)
    out["repeated_inputs"] = rep
    for ids in rep["exact"]:
        issues.append(_issue("repeated input", "same input: " + ", ".join(ids)))
    for ids in rep["near"]:
        issues.append(_issue("near-duplicate input", "near-identical input: " + ", ".join(ids)))
    seg = thin_segments(cases)
    out["segments"] = seg if seg["segments"] else "not measured: cases carry no segment label"
    for s in seg["thin"]:
        issues.append(_issue("thin segment", f"{s}: {seg['segments'][s]} cases, fewer than "
                             f"{checkup.MIN_SEGMENT_CASES}, too few to judge on its own"))
    by_model: dict = {}
    for r in results:
        by_model.setdefault(r.model, {}).setdefault(r.case, []).append(r)
    strict = {m: {c: v for c, rs in cs.items() if (v := checkup._strict(rs)) is not None}
              for m, cs in by_model.items()}
    disc = checkup.discrimination({m: v for m, v in strict.items() if v})
    out["tells_models_apart"] = disc
    if disc["kind"] != "not_measured" and disc["count"] == 0:
        issues.append(_issue("cannot tell models apart", disc["says"]))
    if clause is not None:
        gap = clause_words(clause, cases)
        out["clause"] = {**gap, "heuristic": "keyword match on words, not meaning; a word a case "
                         "mentions is not proof the case tests it"}
        if gap["unmentioned"]:
            issues.append(_issue("clause words no case mentions", ", ".join(gap["unmentioned"])))
    # Never an issue: it must not change the exit code.
    out["key_review"] = ("not measured: no failing result keeps its answer, "
                         "or there are only two different answers" if review is None
                         else review)
    out["issues"] = issues
    return out


def plain(v: dict) -> str:
    keys = v.get("key_review")
    note = ""
    if isinstance(keys, list) and keys:
        note = ("\nModels agree against the key: review the key. " + "; ".join(
            f"{k['case']} ({k['same_answer']} of {k['failing']} failing trials, "
            f"{len(k['models'])} models)" for k in keys[:10])
            + (f"; {len(keys) - 10} more" if len(keys) > 10 else ""))
    return _headline(v) + note


def _headline(v: dict) -> str:
    n = len(v["issues"])
    if not n:
        return (f"NO ISSUES FOUND in {v['cases']} cases (a review of the cases; it does not show "
                "they cover your risk)")
    kinds = sorted({i["kind"] for i in v["issues"]})
    return f"{n} ISSUE{'S' if n > 1 else ''} in {v['cases']} cases: " + "; ".join(kinds)
