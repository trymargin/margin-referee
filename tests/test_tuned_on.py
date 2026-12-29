"""Cases the change was tuned on (``"tuned": true``): reported, never the reason it holds up.

Hill-climbing on a test raises that test's score whether or not the work got better, so only the
cases the change never saw can say it holds up. A loss on a tuned case is still a loss.
"""
import json
import random

import pytest

from margin_referee import cases, checkup, cli, experiments, receipt, rules, said
from margin_referee.decide import _STRICT, Evidence, decide


def _pairs(name, n, lost=0, won=0, both_fail=0):
    """``n`` cases: ``lost`` only the baseline passed, ``won`` only the candidate did."""
    out = []
    for i in range(n):
        b, c = (1.0, 0.0) if i < lost else (0.0, 1.0) if i < lost + won else \
            (0.0, 0.0) if i < lost + won + both_fail else (1.0, 1.0)
        out.append((f"{name}-{i}", b, c))
    return out


def _ev(tuned, new, **kw):
    kw.setdefault("cost", {"baseline": 0.02, "candidate": 0.01})
    return Evidence(pairs=[*tuned, *new], tuned_on=tuple(p[0] for p in tuned), **kw)


def test_a_gain_on_the_tuned_cases_does_not_carry_a_ship():
    tuned, new = _pairs("t", 200, won=30), _pairs("n", 40)
    assert decide(Evidence(pairs=[*tuned, *new], cost={"baseline": 2, "candidate": 1})
                  )["decision"] == "ship"
    v = decide(_ev(tuned, new))
    assert v["decision"] == "not_enough_evidence" and not v["promoted"]
    assert v["cases"] == 40 and "not tuned on" in v["why"] and "not tuned on" in v["next"]
    t = v["tuned_on"]
    assert (t["cases"], t["change_points"], t["never_saw"]["change_points"]) == (200, 15.0, 0.0)
    assert said.tuned_line(v).startswith("On the 200 case(s) it was tuned on: +15 points. On the 40")


def test_enough_unseen_cases_that_hold_do_ship():
    v = decide(_ev(_pairs("t", 50, won=10), _pairs("n", 200)))
    assert v["decision"] == "ship" and v["tuned_on"]["decided_by"] == "the cases it never saw"


def test_a_loss_on_the_tuned_cases_still_blocks():
    v = decide(_ev(_pairs("t", 200, lost=80), _pairs("n", 150)))
    assert v["decision"] == "do_not_ship" and v["tuned_on"]["decided_by"] == "every case"
    assert v["why"].startswith("over every case")


def test_a_loss_only_on_unseen_cases_is_not_hidden_by_the_tuned_gain():
    v = decide(_ev(_pairs("t", 300, won=60), _pairs("n", 150, lost=40)))
    assert v["decision"] == "do_not_ship" and v["tuned_on"]["decided_by"] == "the cases it never saw"


def test_every_case_tuned_leaves_nothing_to_decide_on():
    v = decide(_ev(_pairs("t", 300), []))
    assert v["decision"] == "not_enough_evidence" and "none is left" in v["why"]
    assert "never saw" not in v["tuned_on"]["line"].split("Decided by")[0]


def test_a_critical_case_that_was_tuned_on_still_blocks():
    v = decide(_ev(_pairs("t", 50, lost=1), _pairs("n", 300), critical_cases=("t-0",)))
    assert v["decision"] == "do_not_ship"


def test_marking_never_turns_a_no_into_a_yes():
    rng = random.Random(7)
    for _ in range(300):
        n = rng.randint(5, 260)
        every = [(f"c{i}", float(rng.random() < .93), float(rng.random() < rng.choice((.7, .93, .99))))
                 for i in range(n)]
        marked = tuple(p[0] for p in every if rng.random() < rng.random())
        missing = [("gone", "candidate", "timeout")] if rng.random() < .2 else []
        each = {p[0]: {"baseline": {"cost": 1.0}, "candidate": {"cost": rng.choice((.2, 1.0, 2.5))}}
                for p in every}
        kw = dict(pairs=every, unanswered=missing, measures=each, cost={
            s: sum(m[s]["cost"] for m in each.values()) / n for s in ("baseline", "candidate")})
        plain, v = decide(Evidence(**kw)), decide(Evidence(tuned_on=marked, **kw))
        assert _STRICT.index(v["decision"]) <= _STRICT.index(plain["decision"]), (n, len(marked))
        assert plain["promoted"] or not v["promoted"], (n, len(marked))


def test_marks_that_match_no_case_change_nothing():
    ps = _pairs("n", 200)
    assert decide(Evidence(pairs=ps, tuned_on=("elsewhere",))) == decide(Evidence(pairs=ps))


@pytest.mark.parametrize("row,want", [({"tuned": True}, True), ({"metadata": {"tuned": True}}, True),
                                      ({"tuned": "true"}, False), ({"tuned": 1}, False), ({}, False)])
def test_only_a_literal_true_marks_a_case(row, want):
    got = cases.parse(json.dumps({"id": "a", "input": "x", "expected": "yes", **row})).cases
    assert got[0].tuned is want


def _file(tuned, new):
    return cases.parse("\n".join(json.dumps(
        {"id": f"c{i}", "input": f"q {i}", "expected": "yes", "tuned": i < tuned})
        for i in range(tuned + new))).cases


def test_fit_and_the_replay_count_only_the_unseen_cases():
    few = _file(150, 20)
    size = checkup.checkup(few, [])["lines"][1]
    assert size["kind"] == "blocker" and size["count"] == 20 and "150 more case(s)" in size["says"]
    ran = []

    class Res:
        max_tokens, spend_usd, unanswered, stopped = 1, 0.0, [], ""

    def run(cs, **kw):
        ran.append(len(cs))
        return Res()
    got = cases.checked_run(run, few, cap_usd=1, floor=100)
    assert ran == [0] and "20 gradable case(s)" in got.refused and "150 more" in got.refused
    assert checkup.checkup(_file(20, 150), [])["lines"][1]["kind"] == "observation"


def test_an_experiment_export_carries_the_mark():
    def side(tuned_pass, new_pass):
        return [{"id": f"r{i}", "root_span_id": f"r{i}", "span_id": f"r{i}", "is_root": True,
                 "input": f"q{i}", "expected": "y", "scores": {"ok": float(p)},
                 "metadata": {"tuned": i < 200}}
                for i, p in enumerate([*tuned_pass, *new_pass])]
    v = experiments.compare(side([i >= 30 for i in range(200)], [True] * 40),
                            side([True] * 200, [True] * 40), scorer="ok")
    assert v["decision"] == "not_enough_evidence" and v["tuned_on"]["cases"] == 200


def test_a_must_pass_case_that_was_tuned_on_is_not_missing():
    tuned, new = _pairs("t", 50), _pairs("n", 300)
    must = rules.load({"rules": [{"type": "must_pass", "cases": ["t-3"]}]})
    v = decide(_ev(tuned, new, rules=must, rule_fails={}))
    assert v["decision"] == "ship" and not v["rules"]["missing_must_pass"]
    lost = [(c, b, 0.0 if c == "t-3" else x) for c, b, x in tuned]
    assert decide(_ev(lost, new, rules=must, rule_fails={}))["decision"] == "do_not_ship"
    gone = rules.load({"rules": [{"type": "must_pass", "cases": ["nowhere"]}]})
    v = decide(_ev(tuned, new, rules=gone, rule_fails={}))
    assert v["decision"] == "not_enough_evidence" and v["rules"]["missing_must_pass"] == ["nowhere"]


def test_the_cost_is_the_unseen_cases_own_or_says_it_is_not():
    tuned, new = _pairs("t", 50), _pairs("n", 200)
    each = {c: {"baseline": {"cost": 1.0}, "candidate": {"cost": 0.1 if c[0] == "t" else 2.0}}
            for c, _, _ in [*tuned, *new]}
    v = decide(_ev(tuned, new, measures=each))  # cheaper only on the cases it was tuned on
    assert v["candidate_cost_per_case"] == 2.0 and not v["promoted"]
    assert "over every case." not in v["tuned_on"]["line"]
    assert "Cost per case is over every case." in decide(_ev(tuned, new))["tuned_on"]["line"]


def test_the_receipt_says_cases_were_set_aside():
    v = decide(_ev(_pairs("t", 50, won=5), _pairs("n", 200)))
    got = receipt.statement(v, baseline="a", candidate="b", issuer="x",
                            assurance_level="self_run", created_at="2026-12-29T00:00:00Z")["predicate"]
    assert got["tunedOn"] == {"cases": 50, "changePoints": 10.0, "neverSawCases": 200,
                              "decidedBy": "the cases it never saw"}
    assert got["paired"]["cases"] == 200


def test_replay_carries_the_mark_and_check_reads_the_same_answer(tmp_path, monkeypatch, capsys):
    from test_critical_cases import Fake, _fake_endpoints
    f, out = tmp_path / "cases.jsonl", tmp_path / "out.jsonl"
    f.write_text("".join(json.dumps({"id": f"c{i}", "input": f"q{i}", "check": "equals",
                                     "expected": "yes", "tuned": i < 40}) + "\n" for i in range(110)))
    argv = ["replay", str(f), "--baseline", "base", "--candidate", "cand", "--cap", "5",
            "--max-drop", "5", "--no-early-stop", "--cases-out", str(out)]
    _fake_endpoints(monkeypatch, tmp_path, Fake(0.01, lambda *a: None), Fake(0.001, lambda *a: None))
    assert cli.main(argv) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["cases"] == 70 and first["tuned_on"]["cases"] == 40
    assert cli.main(["check", str(out), str(out), "--scorer", "passed", "--max-drop", "5"]) == 0
    again = json.loads(capsys.readouterr().out)
    assert again["cases"] == 70 and again["tuned_on"]["cases"] == 40


def test_langsmith_and_langfuse_rows_carry_the_mark():
    import test_langfuse_experiment as lf
    import test_langsmith as ls
    b, c = ls.exp("b", [1] * 120), ls.exp("c", [1] * 120, cost=0.002)
    for r in b["runs"][:50]:
        r["metadata"] = {"tuned": True}
    assert ls.check(b, c)["tuned_on"]["cases"] == 50
    b, c = lf.page([True] * 120, name="old"), lf.page([True] * 120)
    for i, r in enumerate(c["data"][:50]):  # Langfuse hands metadata back as strings
        r["experimentItemMetadata"] = {"tuned": "true" if i % 2 else True}
    assert lf.check(b, c)["tuned_on"]["cases"] == 50


def test_a_promptfoo_results_file_and_a_tool_case_carry_the_mark():
    tool = {"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}
    row = {"id": "a", "input": "x", "check": "tool-call", "expected": "f", "tools": [tool],
           "tuned": True}
    assert cases.parse(json.dumps(row)).cases[0].tuned
    fields = {"id": "b", "input": "x", "expected": {"a": 1, "b": 2}, "tuned": True}
    assert cases.parse(json.dumps(fields)).cases[0].tuned
    pf = {"results": {"results": [{"prompt": {"raw": "hi"}, "vars": {}, "testCase": {
        "description": "one", "assert": [{"type": "equals", "value": "yes"}],
        "metadata": {"tuned": True}}}]}}
    got = cases.parse(json.dumps(pf))
    assert got.cases and got.cases[0].tuned, got


def test_a_run_gives_up_once_too_few_unseen_cases_can_still_be_judged():
    cs = _file(100, 60)
    dead = [(c.id, "candidate", "refused: content policy") for c in cs if not c.tuned][:20]
    said_ = cases.stop_reason(dead, 130, 160, 60, 100, cs)
    assert "at most 40 unseen case(s)" in said_
    assert not cases.stop_reason([], 130, 160, 60, 100, cs)


def test_cheaper_only_on_the_unseen_cases_is_not_promoted():
    tuned, new = _pairs("t", 50), _pairs("n", 300)
    each = {c: {"baseline": {"cost": 1.0}, "candidate": {"cost": 4.0 if c[0] == "t" else 0.5}}
            for c, _, _ in [*tuned, *new]}
    kw = dict(measures=each, cost={"baseline": 1.0, "candidate": 1.0})
    assert not decide(Evidence(pairs=[*tuned, *new], **kw))["promoted"]
    assert not decide(_ev(tuned, new, **kw))["promoted"]
