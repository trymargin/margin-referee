"""Seven checks taken from METR's published practice (docs/research/METR_BLOG_2026_12_23.md)."""
import json
import sys

import pytest

from margin_referee import (breaks, cli, controls, experiments, flags, nokey, receipt, replay,
                            stats)
from margin_referee.cases import Case

N = 120


def ev(side, fails=(), skip=()):
    return [{"span_id": f"{side}{i}", "root_span_id": f"{side}{i}", "origin": {"id": f"r{i}"},
             "input": i, "scores": {} if i in skip else {"s": 0 if i in fails else 1}}
            for i in range(N)]


def grader(tmp_path, body, name="g.py"):
    f = tmp_path / name
    f.write_text("import json,sys\nfor l in sys.stdin:\n r=json.loads(l)\n" + body)
    return f"{sys.executable} {f}"


# 1 and 5: the receipt
def test_the_receipt_says_what_went_unanswered_and_who_was_involved():
    v = experiments.compare(ev("b"), ev("c", skip=(3, 4)), scorer="s")
    p = receipt.statement(v, baseline="a", candidate="b", issuer="self",
                          assurance_level="self-run", created_at="2026-12-23")["predicate"]
    assert p["paired"]["unanswered"] == 2 and p["paired"]["cases"] == N - 2
    assert p["paired"]["unansweredReasons"][0]["cases"] == 2
    assert p["questions"] == {"onBothSides": N - 2, "compared": N - 2, "changed": 0}
    assert p["independence"]["paidBy"].startswith("nobody") and p["refereeVersion"]


@pytest.mark.parametrize("level", ["self-run", "run-by-margin", "scored-by-customer"])
def test_every_level_answers_the_same_five_questions(level):
    assert set(receipt.INDEPENDENCE[level]) == {"ranBy", "paidBy", "casesAndGraderFrom",
                                                "sawTheResultFirst", "notKnown"}


def test_an_unknown_level_claims_nothing_about_who_was_involved():
    p = receipt.statement({}, baseline="a", candidate="b", issuer="x", assurance_level="unknown",
                          created_at="")["predicate"]
    assert p["independence"] is None and p["paired"]["unanswered"] is None


# 2: running it again is another try
def cs(n, start=0):
    return [Case(f"c{i}", [{"role": "user", "content": f"q{i}"}], "equals", "y")
            for i in range(start, start + n)]


def test_running_the_same_change_again_counts_but_growing_a_small_set_does_not(tmp_path):
    led = tmp_path / "l.json"
    floor = stats.gate_floor(1)
    assert replay.record_and_count(cs(floor - 1), "b", "m", led) == 1   # could not have passed
    assert replay.record_and_count(cs(floor), "b", "m", led) == 1
    assert replay.record_and_count(cs(floor), "b", "m", led) == 2
    assert replay.record_and_count(cs(floor + 40), "b", "m", led) == 3  # the first set, grown
    assert replay.record_and_count(cs(floor, start=1000), "b", "m", led) == 1  # fresh cases
    assert replay.record_and_count(cs(floor), "b", "other", led) == 4


def test_a_run_that_judged_nothing_is_not_a_try(tmp_path):
    led = tmp_path / "l.json"
    replay.record_and_count(cs(150), "b", "m", led)
    replay.record_and_count(cs(150), "b", "m", led)
    replay.forget_last(cs(150), "b", "m", led)
    assert len(json.loads(led.read_text())) == 1
    assert replay.record_and_count(cs(150), "b", "m", led) == 2


def test_the_advice_to_add_cases_says_the_next_run_is_another_try():
    v = experiments.compare(ev("b"), ev("c", fails=(1, 2)), scorer="s")
    assert v["decision"] == "not_enough_evidence" and "--candidates 2" in v["next"]
    small = experiments.compare(ev("b")[:30], ev("c")[:30], scorer="s")
    assert "--candidates" not in small["next"]


# 3: is the judge guessing the key?
KEYED = " ok = r['output']!='flawed' or 'no answer key' not in r['note']\n"
SAY = " print(json.dumps({'row':r['row'],'passed':ok,'note_id':r['note_id']}))\n"


def test_a_judge_that_passes_flaws_until_told_there_is_no_key_is_caught(tmp_path):
    rows = [{"id": f"a{i}", "output": "flawed" if i < 30 else "fine"} for i in range(N)]
    r = nokey.report(rows, grader(tmp_path, KEYED + SAY))
    assert r["moves"] and r["direction"] == "stricter" and r["changed_for_no_reason"] == 0
    assert r["changed_when_told"] == 30 and r["passed_until_told"][:2] == ["a0", "a1"]
    steady = nokey.report(rows, grader(tmp_path, " ok = r['output']=='fine'\n" + SAY))
    assert not steady["moves"] and steady["changed_when_told"] == 0
    assert "Read these first: a0" in nokey.plain(r)


def test_a_grader_that_does_not_return_the_notes_id_is_refused(tmp_path):
    body = " print(json.dumps({'row':r['row'],'passed':True}))\n"
    with pytest.raises(ValueError, match="used the row's note"):
        nokey.report([{"id": "a", "output": "x"}], grader(tmp_path, body))


def test_nokey_exit_codes(tmp_path, capsys):
    f = tmp_path / "a.jsonl"
    f.write_text("".join(json.dumps({"id": i, "output": "flawed"}) + "\n" for i in range(130)))
    assert cli.main(["nokey", str(f), "--grader", grader(tmp_path, KEYED + SAY)]) == 1
    assert cli.main(["nokey", str(f), "--grader", grader(tmp_path, " ok=True\n" + SAY)]) == 0
    f.write_text(json.dumps({"id": 1, "output": "x"}) + "\n")
    assert cli.main(["nokey", str(f), "--grader", grader(tmp_path, " ok=True\n" + SAY)]) == 2
    capsys.readouterr()


# 4: flagged runs, three ways
def test_a_ship_that_rests_on_flagged_passes_is_held_back():
    v = experiments.compare(ev("b"), ev("c"), scorer="s",
                            flagged=[(f"r{i}", "candidate") for i in range(5)])
    assert v["decision"] == "not_enough_evidence" and v["quality"] == "depends_on_flagged_runs"
    f = v["flagged"]
    assert (f["runs"], f["as_scored"], f["left_out"], f["agree"]) == (5, "ship", "ship", False)
    assert f["counted_as_failed"] not in flags.SHIPS
    p = receipt.statement(v, baseline="a", candidate="b", issuer="self",
                          assurance_level="self-run", created_at="")["predicate"]
    assert p["flaggedRuns"]["runs"] == 5 and p["flaggedRuns"]["agree"] is False


def test_a_flag_that_changes_nothing_leaves_the_verdict():
    # the flagged run already failed on both counts, so all three readings agree
    v = experiments.compare(ev("b", fails=(0,)), ev("c", fails=(0,)), scorer="s",
                            flagged=[("r0", "candidate")])
    plain = experiments.compare(ev("b", fails=(0,)), ev("c", fails=(0,)), scorer="s")
    assert v["flagged"]["agree"] and v["decision"] == plain["decision"]


def test_a_flag_that_names_no_case_is_refused():
    with pytest.raises(flags.FlagError, match="matches 0 cases"):
        experiments.compare(ev("b"), ev("c"), scorer="s", flagged=[("typo", "candidate")])
    with pytest.raises(ValueError, match="line 1"):
        flags.read('{"case": "r1"}')


def test_measured_judge_numbers_cannot_lift_a_result_the_flags_decide(tmp_path, capsys):
    """DeepEval's scores come from a model judge, so the first verdict is held for the judge and the
    measured numbers lift it: the flagged runs must still hold it back."""
    for n in "bc":
        (tmp_path / n).write_text(json.dumps({"testRunData": {"testCases": [
            {"name": f"t{i}", "input": f"q{i}", "metricsData": [
                {"name": "s", "success": True, "score": 1.0}]} for i in range(N)]}}))
    (tmp_path / "f").write_text("".join(json.dumps({"case": f"q{i}", "side": "candidate"}) + "\n"
                                        for i in range(5)))
    args = ["check", str(tmp_path / "b"), str(tmp_path / "c"), "--source", "deepeval",
            "--judge-tpr", "0.95", "--judge-tnr", "0.95"]
    assert cli.main(args) == 0  # with no flags the measured judge carries it
    capsys.readouterr()
    assert cli.main([*args, "--flagged", str(tmp_path / "f")]) == 2  # too close to call
    out = capsys.readouterr()
    v = json.loads(out.out)
    assert "could not read" not in out.err and "Read the flagged runs" in out.err
    assert v["quality"] == "depends_on_flagged_runs" and "5 flagged run(s)" in v["why"]


# 6: a count of catches carries its limit
def test_a_perfect_count_says_what_it_could_still_miss(tmp_path):
    assert breaks.miss_up_to(13, 13) == pytest.approx(0.2058, abs=1e-3)
    rows = [{"id": i, "output": {"n": i + 1}, "want": {"n": i + 1}} for i in range(13)]
    g = grader(tmp_path, " print(json.dumps({'row':r['row'],'passed':r['output']==r['want']}))\n")
    r = breaks.report(rows, g)
    assert r["always_caught"] == ["n"]
    assert "13 of 13, so it could still miss up to 21%" in breaks.plain(r)


def test_controls_say_what_could_still_get_through():
    from margin_referee.checkup import Result
    r = controls.report([Result("a", True)], [Result(f"c{i}", False) for i in range(10)])
    assert r["wrong_answers_caught"]["cases"] == 10
    assert "10 of 10, so up to 26% of wrong answers like these" in controls.plain(r)


# 7: the same answer, written another way
def test_a_grader_that_fails_a_right_answer_over_its_layout_is_caught(tmp_path, capsys):
    f = tmp_path / "a.jsonl"
    f.write_text(json.dumps({"id": "a", "output": "Total 12", "want": "Total 12"}) + "\n")
    exact = grader(tmp_path, " print(json.dumps({'row':r['row'],'passed':r['output']==r['want']}))\n")
    assert cli.main(["break", str(f), "--grader", exact]) == 1
    assert "FAILS A RIGHT ANSWER" in capsys.readouterr().out
    assert cli.main(["break", str(f), "--grader", exact, "--ignore", "layout"]) == 0
    loose = grader(tmp_path, " print(json.dumps({'row':r['row'],'passed':"
                             "r['output'].strip()==r['want']}))\n", "loose.py")
    assert cli.main(["break", str(f), "--grader", loose]) == 0
    capsys.readouterr()


def test_the_rewrites_say_the_same_thing():
    out = dict(breaks.harmless('{"a": 1, "b": [2, 3]}'))
    assert all(json.loads(o) == {"a": 1, "b": [2, 3]} for o in out.values()) and len(out) >= 4
    assert breaks.harmless([1, 2]) == []  # the order of a list can be the answer
    assert dict(breaks.harmless({"a": 1, "b": 2}))["fields in another order"] == {"b": 2, "a": 1}


# what the second reviewer broke (2026-12-23)
def test_a_flag_that_matches_nothing_does_not_exit_as_a_loss(tmp_path, capsys):
    for n in "bc":
        (tmp_path / n).write_text(json.dumps(ev(n)))
    (tmp_path / "f").write_text('{"case": "typo", "side": "candidate"}\n')
    with pytest.raises(SystemExit) as exc:
        cli.main(["check", str(tmp_path / "b"), str(tmp_path / "c"), "--scorer", "s",
                  "--flagged", str(tmp_path / "f")])
    assert exc.value.code == 3 and "matches 0 cases" in capsys.readouterr().err


def test_no_work_is_routed_to_a_segment_that_holds_only_on_flagged_runs():
    def side(name, lost=0):
        return [{**e, "metadata": {"segment": "easy" if i < 300 else "hard"},
                 "scores": {"s": 0 if i >= 600 - lost else 1}}
                for i, e in enumerate({"span_id": f"{name}{i}", "root_span_id": f"{name}{i}",
                                       "origin": {"id": f"r{i}"}, "input": i} for i in range(600))]
    b, c = side("b"), side("c", lost=200)
    plain = experiments.compare(b, c, scorer="s")
    assert plain["split_route"]["ship_in"] == ["easy"]
    v = experiments.compare(b, c, scorer="s", flagged=[(f"r{i}", "candidate") for i in range(60)])
    assert v["split_route"]["ship_in"] == [] and v["decision"] == "do_not_ship"
    assert not [s for s in v["segments"] if s["holds"]]


def test_the_bar_a_run_was_held_to_decides_whether_it_was_a_try(tmp_path):
    led = tmp_path / "l.json"
    kw = dict(ledger=led, could_pass=True)  # 80 cases can pass a bar of a 5-point drop
    assert [replay.record_and_count(cs(80), "b", "m", **kw) for _ in range(3)] == [1, 2, 3]
    assert replay.record_and_count(cs(150), "b", "x", ledger=led, could_pass=False) == 4
    assert replay.record_and_count(cs(150), "b", "x", ledger=led, could_pass=False) == 4


def test_rerunning_at_a_loose_bar_asks_for_more_cases_and_a_refused_run_costs_nothing(
        tmp_path, monkeypatch, capsys):
    from margin_referee import endpoints
    monkeypatch.setattr(endpoints, "_post", lambda *a, **k: {
        "choices": [{"message": {"content": "yes"}}], "model": "a/b",
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0.05}})
    monkeypatch.setattr(endpoints, "credit_left", lambda *a, **k: None)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    monkeypatch.setattr(replay, "LEDGER", tmp_path / "ledger.json")
    f = tmp_path / "c.jsonl"
    f.write_text("".join(json.dumps({"id": f"c{i}", "input": f"q{i}", "expected": "yes",
                                     "check": "equals"}) + "\n" for i in range(80)))
    run = ["replay", str(f), "--baseline", "a/b", "--candidate", "a/c", "--max-drop", "5"]
    out = []
    for cap in ("0.5", "100", "100", "100"):
        cli.main([*run, "--cap", cap])
        out.append(json.loads(capsys.readouterr().out))
    assert out[0]["decision"] == "refused_before_spend"
    assert [v["candidates_tried"] for v in out[1:]] == [1, 2, 3], [v["why"] for v in out]


def test_what_the_receipt_cannot_know_it_says_is_not_recorded():
    for level in ("run-by-margin", "scored-by-customer"):
        said = receipt.INDEPENDENCE[level]
        assert said["casesAndGraderFrom"].startswith("not recorded")
        assert said["paidBy"].startswith("not recorded")


def test_a_receipt_says_who_supplied_the_test_only_when_told():
    def who(v):
        return receipt.statement(v, baseline="a", candidate="b", issuer="x",
                                 assurance_level="run-by-margin", created_at="")[
            "predicate"]["independence"]["casesAndGraderFrom"]
    assert who({}).startswith("not recorded")
    assert who({"supplied": {"cases": "nobody"}}).startswith("not recorded")
    said = who({"supplied": {"cases": "both", "grader": "team"}})
    assert "Margin and the team being checked" in said and "part or all of the test" in said
    assert "Margin supplied" not in who({"supplied": {"cases": "team", "grader": "team"}})
