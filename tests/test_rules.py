"""Release rules set before the comparison: a rule the candidate breaks where the baseline did
not vetoes the ship whatever the score. Offline: no model is called."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from margin_referee import cli, experiments, langsmith, receipt, replay, rules
from margin_referee.cases import Case
from margin_referee.decide import Evidence, decide

EMPTY = {"rules": [{"type": "empty_output"}]}


def _clean(n=120):
    return [(f"c{i}", 1.0, 1.0) for i in range(n)]


def _fails(n=120, cand=(), base=(), rule="empty_output"):
    return {f"c{i}": {"baseline": [rule] if f"c{i}" in base else [],
                      "candidate": [rule] if f"c{i}" in cand else []} for i in range(n)}


CHEAP = {"baseline": 0.01, "candidate": 0.002}


def test_a_candidate_only_break_vetoes_a_ship():
    r = rules.load(EMPTY)
    assert decide(Evidence(pairs=_clean(), cost=CHEAP))["decision"] == "ship"
    v = decide(Evidence(pairs=_clean(), cost=CHEAP, rules=r,
                        rule_fails=_fails(cand=("c3", "c7"))))
    assert (v["decision"], v["promoted"]) == ("do_not_ship", False)
    assert v["why"].startswith("release rule empty_output broke on 2 case(s) the baseline did "
                               "not break it on (c3, c7)")
    assert v["rules"]["vetoed_by"] == ["empty_output"]
    assert v["rules"]["results"][0]["candidate_only_cases"] == ["c3", "c7"]


def test_a_break_on_both_sides_vetoes_nothing():
    v = decide(Evidence(pairs=_clean(), cost=CHEAP, rules=rules.load(EMPTY),
                        rule_fails=_fails(cand=("c3",), base=("c3",))))
    assert (v["decision"], v["promoted"]) == ("ship", True)
    row = v["rules"]["results"][0]
    assert (row["both_broke"], row["candidate_only"], row["vetoes"]) == (1, 0, False)


def test_a_veto_on_a_loss_keeps_the_score_reason_first():
    pairs = [(f"c{i}", 1.0, 0.0 if i < 40 else 1.0) for i in range(120)]
    v = decide(Evidence(pairs=pairs, cost=CHEAP, rules=rules.load(EMPTY),
                        rule_fails=_fails(cand=("c50",))))
    assert v["decision"] == "do_not_ship" and v["why"].startswith("the quality bound")
    assert "also, release rule empty_output broke on 1 case(s)" in v["why"]


def test_must_pass_reads_the_paired_score():
    r = rules.load([{"type": "must_pass", "cases": ["c1", "c2"]}])
    one = [(c, b, 0.0 if c == "c1" else s) for c, b, s in _clean()]
    v = decide(Evidence(pairs=one, cost=CHEAP, rules=r))
    assert v["decision"] == "do_not_ship" and "must_pass broke on 1 case(s)" in v["why"]
    both = [(c, 0.0 if c == "c1" else b, 0.0 if c == "c1" else s) for c, b, s in _clean()]
    assert decide(Evidence(pairs=both, cost=CHEAP, rules=r))["decision"] == "ship"
    gone = [p for p in _clean() if p[0] != "c2"] + [("c200", 1.0, 1.0)]
    v = decide(Evidence(pairs=gone, cost=CHEAP, rules=r))
    assert v["decision"] == "not_enough_evidence"
    assert v["why"] == ("the must-pass case(s) c2 have no answer on both sides, so the rules "
                        "are not shown to hold")


def test_rules_no_source_checked_cannot_ship():
    v = decide(Evidence(pairs=_clean(), cost=CHEAP, rules=rules.load(EMPTY)))
    assert v["decision"] == "not_enough_evidence" and v["rules"]["unchecked"] == 120
    assert v["why"].startswith("120 paired case(s) have no output to check")


def test_no_rules_is_the_verdict_as_before():
    kw = dict(pairs=_clean(), cost=CHEAP)
    v = decide(Evidence(**kw))
    assert v == decide(Evidence(**kw, rules=None, rule_fails={"c1": {"candidate": ["x"]}}))
    assert "rules" not in v
    assert receipt.statement(v, baseline="a", candidate="b", issuer="self",
                             assurance_level="self-run",
                             created_at="2026-11-27T00:00:00Z")["predicate"][
        "releaseRules"] is None


@pytest.mark.parametrize("bad, says", [
    ([{"type": "toxicity"}], "type 'toxicity'"),
    ([{"type": "empty_output", "max": 3}], "unknown field(s) max"),
    ({"rules": [{"type": "empty_output"}], "version": 2}, "unknown field(s) version"),
    ([{"type": "json_schema", "schema": {"type": "object", "pattern": "x"}}], "uses pattern"),
    ([{"type": "json_schema", "schema": {"type": "obj"}}], "not a JSON type"),
    ([{"type": "refusal"}], "needs phrases"),
    ([{"type": "must_pass", "cases": []}], "needs cases"),
    ([{"type": "shorter_output"}], "needs ratio"),
    ([{"type": "shorter_output", "ratio": 0}], "needs ratio"),
    ([{"type": "shorter_output", "ratio": 1}], "needs ratio"),
    ([{"type": "shorter_output", "ratio": True}], "needs ratio"),
    ([{"type": "shorter_output", "ratio": "0.25"}], "needs ratio"),
    ([{"type": "empty_output"}, {"type": "empty_output"}], "two rules are named"),
    ([], "non-empty list"),
    ("{not json", "not JSON"),
])
def test_an_unknown_or_broken_rule_is_refused(bad, says):
    with pytest.raises(rules.RulesError, match=None) as e:
        rules.load(bad)
    assert says in str(e.value)


def test_the_rules_hash_is_recorded_and_moves_with_the_rules():
    a = rules.load('{"rules": [{"type": "refusal", "phrases": ["I cannot"]}]}')
    b = rules.load({"rules": [{"phrases": ["I cannot"], "type": "refusal"}]})
    c = rules.load({"rules": [{"type": "refusal", "phrases": ["I cannot", "sorry"]}]})
    assert a.sha256 == b.sha256 != c.sha256 and len(a.sha256) == 64
    v = decide(Evidence(pairs=_clean(), cost=CHEAP, rules=a, rule_fails=_fails()))
    assert v["rules"]["sha256"] == a.sha256
    st = receipt.statement(v, baseline="a", candidate="b", issuer="self",
                           assurance_level="self-run", created_at="2026-11-27T00:00:00Z")
    assert st["predicate"]["releaseRules"] == {
        "sha256": a.sha256, "declared": [{"name": "refusal", "type": "refusal"}],
        "vetoedBy": [], "unchecked": 0}


def test_each_output_rule():
    r = rules.load([
        {"type": "empty_output"},
        {"type": "json_schema", "name": "shape",
         "schema": {"type": "object", "required": ["answer"],
                    "properties": {"answer": {"type": "string", "minLength": 1}},
                    "additionalProperties": False}},
        {"type": "refusal", "phrases": ["I can't help"]},
        {"type": "malformed_tool_call"}])
    f = rules.failures
    assert f(r, '{"answer": "42"}') == []
    assert f(r, "  ") == ["empty_output", "shape"]
    assert f(r, '{"answer": ""}') == ["shape"]
    assert f(r, '{"answer": "x", "extra": 1}') == ["shape"]
    assert "refusal" in f(r, "Sorry,  I CAN’T help with that.")
    tc = {"function": {"name": "lookup", "arguments": '{"id": 1}'}}
    assert "malformed_tool_call" not in f(r, "", [tc])
    assert "empty_output" not in f(r, "", [tc])  # a tool call is an answer
    assert "malformed_tool_call" in f(r, "", [{"function": {"name": "lookup",
                                                            "arguments": "{bad"}}])
    assert "malformed_tool_call" in f(r, "", [{"function": {"arguments": "{}"}}])
    assert "malformed_tool_call" in f(r, "", [tc], offered=["search"])


def _chat(texts):
    it = iter(texts)

    def chat(messages, **_):
        return SimpleNamespace(text=next(it), cost_usd=0.001, finish_reason="stop")
    return chat


def test_a_replay_checks_every_answer_against_the_rules():
    cases = [Case(f"c{i}", [{"role": "user", "content": f"q{i}"}], "contains", "yes")
             for i in range(120)]
    # the candidate answers "yes" everywhere it is graded, but empty on c5: a 0-loss score
    cand = ["yes"] * 120
    cases[5] = Case("c5", [{"role": "user", "content": "q5"}], "regex", "^$")
    cand[5] = ""
    base = ["yes"] * 120
    base[5] = ""
    r = rules.load(EMPTY)
    res = replay.run(cases, _chat(base), _chat(cand), cap_usd=10, workers=1, rules=r)
    v = replay.verdict(res, rules=r)
    assert v["decision"] == "ship"  # both sides answered c5 empty: the change did not cause it
    cand[7] = "   "
    res = replay.run(cases, _chat(base), _chat(cand), cap_usd=10, workers=1, rules=r)
    v = replay.verdict(res, rules=r)
    assert v["decision"] == "do_not_ship" and v["rules"]["vetoed_by"] == ["empty_output"]
    assert v["rules"]["results"][0]["candidate_only_cases"] == ["c7"]


def _ev(rid, ok, output):
    return {"span_id": rid, "root_span_id": rid, "origin": {"id": rid}, "scores": {"ok": ok},
            "metrics": {"estimated_cost": 0.001}, "output": output}


def test_a_check_reads_the_outputs_of_both_experiments():
    base = [_ev(f"r{i}", 1, {"answer": "x"}) for i in range(120)]
    cand = [_ev(f"r{i}", 1, {"answer": "x"} if i != 9 else {"answer": None}) for i in range(120)]
    r = rules.load([{"type": "json_schema", "name": "shape", "schema": {
        "type": "object", "properties": {"answer": {"type": "string"}}}}])
    v = experiments.compare(base, cand, scorer="ok", rules=r)
    assert v["decision"] == "do_not_ship" and "(record:r9)" in v["why"]
    bare = [{k: x for k, x in e.items() if k != "output"} for e in cand]
    v = experiments.compare(base, bare, scorer="ok", rules=r)
    assert v["decision"] == "not_enough_evidence" and v["rules"]["unchecked"] == 120


def test_a_langsmith_export_with_outputs_is_checked():
    def exp(texts):
        runs = [{"id": f"run{i}", "reference_example_id": f"ex{i}", "status": "success",
                 "outputs": {"output": t}} for i, t in enumerate(texts)]
        return {"runs": runs, "feedback": [{"run_id": f"run{i}", "key": "ok", "score": 1}
                                           for i in range(len(texts))]}
    texts = ["fine"] * 120
    bad = list(texts)
    bad[4] = "I'm unable to do that"
    r = rules.load([{"type": "refusal", "phrases": ["I'm unable to"]}])
    v = langsmith.compare(exp(texts), exp(bad), key="ok", rules=r)
    assert v["decision"] == "do_not_ship" and "example:ex4" in v["why"]


def test_the_cli_refuses_bad_rules_before_reading_anything(tmp_path):
    p = tmp_path / "rules.json"
    p.write_text(json.dumps({"rules": [{"type": "vibes"}]}))
    with pytest.raises(SystemExit, match="--rules: rule 1 has type 'vibes'"):
        cli.main(["check", str(tmp_path / "missing-a.json"), str(tmp_path / "missing-b.json"),
                  "--scorer", "ok", "--rules", str(p)])


def _scored(rid, s, group=None):
    meta = {"group": group} if group else {}
    return {"dataset_record_id": rid, "scores": {"pass": s}, "metadata": meta}


def test_must_pass_names_a_scored_export_case():
    """A scores-only export keys a case as record:<id>; the rule names the plain id. Before
    this, every named case read as missing, so a must-pass loss could never veto in check."""
    base = [_scored(f"c{i}", 1) for i in range(120)]
    cand = [_scored(f"c{i}", 0 if i == 1 else 1) for i in range(120)]
    r = rules.load([{"type": "must_pass", "cases": ["c1"]}])
    v = experiments.compare(base, cand, scorer="pass", rules=r)
    assert v["rules"]["missing_must_pass"] == []
    assert v["decision"] == "do_not_ship" and "must_pass broke on 1 case(s)" in v["why"]


def test_must_pass_names_a_group_of_repeats():
    base = [_scored(f"c{i}#{k}", 1, f"c{i}") for i in range(60) for k in (0, 1)]
    cand = [_scored(f"c{i}#{k}", 0 if (i, k) == (3, 1) else 1, f"c{i}")
            for i in range(60) for k in (0, 1)]
    r = rules.load([{"type": "must_pass", "cases": ["c3"]}])
    v = experiments.compare(base, cand, scorer="pass", rules=r)
    assert v["rules"]["missing_must_pass"] == []
    assert v["rules"]["vetoed_by"] == ["must_pass"] and v["decision"] == "do_not_ship"
    v = experiments.compare(base, base, scorer="pass", rules=r)
    assert v["rules"]["vetoed_by"] == [] and v["rules"]["missing_must_pass"] == []


SHORT = {"rules": [{"type": "shorter_output", "ratio": 0.25}]}
LONG = "The refund window is 30 days from delivery, and the item must be unused."


def test_shorter_output_compares_the_shortest_answer_on_each_side():
    r = rules.load(SHORT)
    f = lambda texts, calls=None: [x for t in texts for x in rules.failures(r, t, calls)]
    assert rules.pair(r, f([LONG]), f(["30 days."])) == ([], ["shorter_output"])
    assert rules.pair(r, f([LONG]), f([LONG[:30]])) == ([], [])  # 30 of 72: above a quarter
    # repeats: the candidate's shortest answer counts, and so does the baseline's
    assert rules.pair(r, f([LONG, LONG]), f([LONG, "ok"])) == ([], ["shorter_output"])
    assert rules.pair(r, f([LONG, "fine"]), f(["ok"])) == ([], [])
    # an empty baseline sets no length to keep; a tool call is not compared on either side
    assert rules.pair(r, f([""]), f(["x"])) == ([], [])
    tc = [{"function": {"name": "lookup", "arguments": "{}"}}]
    assert rules.pair(r, f([LONG]), f([""], tc)) == ([], [])
    assert rules.pair(r, f([""], tc), f(["x"])) == ([], [])
    # no marker ever reaches a caller as a rule name
    both = rules.load([{"type": "shorter_output", "ratio": 0.5}, {"type": "same_shape"}])
    g = lambda t: rules.failures(both, t)
    assert rules.pair(both, g(LONG), g(LONG)) == ([], [])


def test_a_check_that_holds_the_score_by_saying_less_is_vetoed():
    base = [_ev(f"r{i}", 1, LONG) for i in range(120)]
    cand = [_ev(f"r{i}", 1, LONG if i not in (3, 8) else "Yes.") for i in range(120)]
    v = experiments.compare(base, cand, scorer="ok")
    assert v["decision"] != "do_not_ship"  # never a default: the ratio is the team's
    v = experiments.compare(base, cand, scorer="ok", rules=rules.load(SHORT))
    assert v["decision"] == "do_not_ship" and v["rules"]["vetoed_by"] == ["shorter_output"]
    assert v["rules"]["results"][0]["candidate_only_cases"] == ["record:r3", "record:r8"]
    looser = rules.load([{"type": "shorter_output", "ratio": 0.05}])
    assert experiments.compare(base, cand, scorer="ok", rules=looser)["rules"]["vetoed_by"] == []


def test_a_replay_decides_the_rules_that_compare_the_two_sides():
    cases = [Case(f"c{i}", [{"role": "user", "content": f"q{i}"}], "contains", "yes")
             for i in range(120)]
    base = ['{"answer": "yes, and here is why it holds"}'] * 120
    cand = list(base)
    cand[3] = '{"reply": "yes, and here is why it holds"}'
    r = rules.load([{"type": "same_shape"}])
    v = replay.verdict(replay.run(cases, _chat(base), _chat(cand), cap_usd=10, workers=1,
                                  rules=r), rules=r)
    assert v["decision"] == "do_not_ship" and v["rules"]["vetoed_by"] == ["same_shape"]
    assert v["rules"]["results"][0]["candidate_only_cases"] == ["c3"]
    cand = list(base)
    cand[6] = "yes"
    r = rules.load(SHORT)
    res = replay.run(cases, _chat(base), _chat(cand), cap_usd=10, workers=1, rules=r)
    assert res.rule_fails["c6"] == {"baseline": [], "candidate": ["shorter_output"]}
    v = replay.verdict(res, rules=r)
    assert v["decision"] == "do_not_ship" and v["rules"]["vetoed_by"] == ["shorter_output"]
