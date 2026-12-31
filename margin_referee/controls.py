"""Can the cases tell right from wrong? Score known answers before you trust a model's score.

A case set can pass a broken fix and fail a correct one, and no comparison of two models will
show it: both models are graded by the same broken case. So before a suite decides anything,
grade answers whose verdict you already know (RELAI's agent-eval-loop does this for every eval
it builds, with no model in the loop):

* MUST PASS: the reference answer, or a correct answer written a different way. A case that
  fails one is too strict, or checks the wording instead of the result.
* MUST FAIL: the unchanged starting output, or a plausible wrong answer. A case that passes
  one cannot catch that mistake.

A grader should meet six kinds before it decides anything: right, right said another way, wrong, a
shortcut, a right answer that also changed something it must not, and a run whose evidence is
missing. Guides list them; nobody checks that they were tried. ``--all-ways`` does.

Each file holds only answers whose verdict is known; a row's case id ties it to a case. This
reads scored results (the same formats ``fit`` and ``audit`` read) and runs nothing.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict

from margin_referee import cases, checkup, files
from margin_referee.breaks import miss_up_to

#: The six answers a grader should meet before anyone trusts it, and what it must do with each.
KINDS = {"right": "pass", "another way": "pass", "wrong": "fail", "shortcut": "fail",
         "side change": "fail", "no evidence": "error"}


def by_kind(tried: dict) -> dict:
    """``{kind: results}`` -> what the grader did with each kind. ``no evidence`` must come back as
    an error: a missing file or a dead service read as a fail blames the agent for it, and read as
    a pass is worse. A row that errored shows nothing about any other kind."""
    out = {}
    for kind, must in KINDS.items():
        rows = tried.get(kind) or []
        got = [(r.case, "error" if r.passed is None else "pass" if r.passed else "fail") for r in rows]
        seen = [g for g in got if must == "error" or g[1] != "error"]
        out[kind] = {"must": must, "tried": len(seen),
                     "wrong": sorted({c for c, g in seen if g != must})}
    return out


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
    # Counted, not compared: a scored result often leaves the answer's text out.
    right = {c: sum(r.passed is not None for r in rs) for c, rs in good.items()}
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
        "one_right_answer_tried": sorted(c for c, n in right.items() if n == 1 and c not in rejects),
        # Both halves must be graded: a run with no known-wrong answer never showed a case can
        # fail, and one with no known-correct answer never showed a case can pass.
        "missing": [h for h, ok in (("known-correct", good_graded), ("known-wrong", bool(tried)))
                    if not ok],
        "holds": good_graded and bool(tried) and not rejects and not accepts,
    }


def plain_kinds(k: dict) -> str:
    """One line a kind, then which were never tried."""
    say = {"pass": "passed", "fail": "failed", "error": "reported as an error"}
    lines = [f"{kind}: {v['tried']} tried, " + (
        f"NOT {say[v['must']]} on {', '.join(v['wrong'][:10])}" if v["wrong"]
        else f"all {say[v['must']]}") for kind, v in k.items() if v["tried"]]
    missing = [kind for kind, v in k.items() if not v["tried"]]
    lines.append(f"grader tried {len(k) - len(missing)} of {len(k)} ways"
                 + (f"; never tried: {', '.join(missing)}" if missing else ""))
    return "\n".join(lines)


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
    if r["one_right_answer_tried"]:
        lines.append(f"{len(r['one_right_answer_tried'])} case(s) had one right answer tried: add the "
                     "same answer said another way, or a grader that wants one exact wording looks fine")
    if r["errored"]:
        lines.append(f"{len(r['errored'])} case(s) errored and were not graded")
    return "; ".join(lines)


def main(a) -> int:
    """0 every control held, 1 the grader got a known answer wrong, 2 nothing could be read or
    graded, or ``--all-ways`` and a way was never tried."""
    read = dict(scorer=a.scorer, threshold=a.threshold, run_suffix=a.run_suffix)

    def rows(names):
        return [r for f in names or [] for r in checkup.read_results(files.text(f), **read)]
    new = [f for names in (a.another_way, a.shortcut, a.side_change, a.no_evidence)
           for f in set(names or [])]
    given = new + [*set(a.must_pass or []), *set(a.must_fail or [])]
    if twice := sorted({f for f in new if given.count(f) > 1}):   # the two old flags stay as they were
        print(f"one file cannot show two ways: {', '.join(twice)}", file=sys.stderr)
        return 2
    try:
        tried = {"right": rows(a.must_pass), "another way": rows(a.another_way),
                 "wrong": rows(a.must_fail), "shortcut": rows(a.shortcut),
                 "side change": rows(a.side_change), "no evidence": rows(a.no_evidence)}
        ids = [c.id for c in cases.parse(files.text(a.cases)).cases] if a.cases else None
    except (OSError, UnicodeDecodeError) as e:
        print(f"controls could not read a file: {e}", file=sys.stderr)
        return 2
    r = report(tried["right"] + tried["another way"],
               tried["wrong"] + tried["shortcut"] + tried["side change"], ids)
    r["ways"] = by_kind(tried)
    r["ways_never_tried"] = [k for k, v in r["ways"].items() if not v["tried"]]
    r["holds"] = r["holds"] and not r["ways"]["no evidence"]["wrong"]
    asked = a.all_ways or a.another_way or a.shortcut or a.side_change or a.no_evidence
    # "every control held" must not stand above a line that says one did not
    lines = [] if r["ways"]["no evidence"]["wrong"] else [plain(r)]
    print(json.dumps(r, indent=1) if a.json
          else "\n".join(lines + ([plain_kinds(r["ways"])] if asked else [])))
    if any(v["wrong"] for v in r["ways"].values()):
        return 1
    return 2 if not r["holds"] or (a.all_ways and r["ways_never_tried"]) else 0


def add_command(sub) -> None:
    p = sub.add_parser("controls",
        help="can the cases tell right from wrong? grades answers whose verdict you "
        "already know: correct ones must pass, the unchanged output and plausible wrong ones must "
        "fail (free, runs nothing)",
        epilog="exit codes: 0 every control held, 1 the grader got a known answer wrong, 2 no "
               "known-correct or no known-wrong answer could be graded, or --all-ways and one of "
               "the six was never tried")
    for flag, what in (
            ("--must-pass", "scored results of known-correct answers"),
            ("--another-way", "correct answers said or done another way: must pass"),
            ("--must-fail", "scored results of known-wrong answers, such as the unchanged output "
                            "or a plausible wrong fix"),
            ("--shortcut", "answers that look for the mark and not the work (empty, the question "
                           "copied back, 'done' with nothing done): must fail"),
            ("--side-change", "right answers that also changed something they must not: must fail"),
            ("--no-evidence", "runs where what the grader reads was missing or broken: must come "
                              "back as an error, never as a pass or a fail")):
        p.add_argument(flag, action="append", metavar="FILE", help=f"{what} (repeatable)")
    p.add_argument("--all-ways", action="store_true", help="exit 2 until all six have been tried")
    p.add_argument("--cases", help="the case file: lists cases no wrong answer was tried on")
    p.add_argument("--scorer")
    p.add_argument("--threshold", type=float, default=1.0)
    p.add_argument("--run-suffix", metavar="SEP")
    p.add_argument("--json", action="store_true", help="print the whole report as JSON")
