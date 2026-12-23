"""Can the cases tell right from wrong? Score known answers before you trust a model's score.

A case set can pass a broken fix and fail a correct one, and no comparison of two models will
show it: both models are graded by the same broken case. So before a suite decides anything,
grade answers whose verdict you already know (RELAI's agent-eval-loop does this for every eval
it builds, with no model in the loop):

* MUST PASS: the reference answer, or a correct answer written a different way. A case that
  fails one is too strict, or checks the wording instead of the result.
* MUST FAIL: the unchanged starting output, or a plausible wrong answer. A case that passes
  one cannot catch that mistake.

Each file holds only answers whose verdict is known; a row's case id ties it to a case. This
reads scored results (the same formats ``fit`` and ``audit`` read) and runs nothing.
"""
from __future__ import annotations

from collections import defaultdict

from margin_referee.breaks import miss_up_to


def _by_case(results) -> dict:
    out = defaultdict(list)
    for r in results:
        out[r.case].append(r)
    return out


def report(must_pass: list, must_fail: list, case_ids=None) -> dict:
    """Which cases reject a known-good answer, which accept a known-bad one, and (given the
    case ids) which cases no known-bad answer was tried on."""
    good, bad = _by_case(must_pass), _by_case(must_fail)
    rejects = sorted(c for c, rs in good.items() if any(r.passed is False for r in rs))
    accepts = sorted(c for c, rs in bad.items() if any(r.passed is True for r in rs))
    errored = sorted({r.case for r in [*must_pass, *must_fail] if r.passed is None})
    graded = {r.case for r in [*must_pass, *must_fail] if r.passed is not None}
    good_graded = any(r.passed is not None for r in must_pass)
    tried = {r.case for r in must_fail if r.passed is not None}
    untried = sorted(set(case_ids) - tried) if case_ids is not None else []
    return {
        "controls": len(must_pass) + len(must_fail),
        "cases_checked": len(graded),
        "rejects_a_correct_answer": rejects,
        "accepts_a_wrong_answer": accepts,
        # taken over cases, not rows: two wrong answers to one case are not independent
        "wrong_answers_caught": {"cases": len(tried - set(accepts)), "of": len(tried),
                                 "miss_rate_up_to": miss_up_to(len(tried - set(accepts)),
                                                               len(tried))},
        "errored": errored,
        "no_wrong_answer_tried": untried,
        # Both halves must be graded: a run with no known-wrong answer never showed a case can
        # fail, and one with no known-correct answer never showed a case can pass.
        "missing": [h for h, ok in (("known-correct", good_graded), ("known-wrong", bool(tried)))
                    if not ok],
        "holds": good_graded and bool(tried) and not rejects and not accepts,
    }


def plain(r: dict) -> str:
    if not r["cases_checked"]:
        return "no control could be graded"
    lines = []
    if r["rejects_a_correct_answer"]:
        lines.append(f"{len(r['rejects_a_correct_answer'])} case(s) fail a known-correct "
                     f"answer: {', '.join(r['rejects_a_correct_answer'][:10])}")
    if r["accepts_a_wrong_answer"]:
        lines.append(f"{len(r['accepts_a_wrong_answer'])} case(s) pass a known-wrong answer: "
                     f"{', '.join(r['accepts_a_wrong_answer'][:10])}")
    if not lines and r["missing"]:
        lines.append(f"no {' or '.join(r['missing'])} answer was graded, so nothing is shown")
    elif not lines:
        w = r["wrong_answers_caught"]
        lines.append(f"every control held on {r['cases_checked']} case(s); wrong answers were "
                     f"caught on {w['cases']} of {w['of']}, so up to "
                     f"{w['miss_rate_up_to']:.0%} of wrong answers like these could still get "
                     "through (95%)")
    if r["no_wrong_answer_tried"]:
        lines.append(f"{len(r['no_wrong_answer_tried'])} case(s) had no wrong answer tried, so "
                     "nothing shows they can fail")
    if r["errored"]:
        lines.append(f"{len(r['errored'])} case(s) errored and were not graded")
    return "; ".join(lines)
