"""`margin-referee check --source stream`: two sets of GetStream agents simulation runs.

Fixtures follow ``SimulationRun`` and ``SimulationCase`` in GetStream/Vision-Agents (read
2026-12-31). All names and texts are made up.
"""
import json

import pytest

from margin_referee import cli, experiments
from margin_referee import stream_runs as sr

N = 120


def talk(i=0, passed=True, state=None, **kw):
    out = {"id": f"conv_{i}", "variation": i, "scenario": f"wording {i}", "turns": 3,
           "state": state or ("passed" if passed else "failed"), **kw}
    if passed is not None:
        out.update(passed=passed, verdict="it said so" if passed else "it never said so")
    return out


def run(sim, side, talks=None, **kw):
    talks = [talk()] if talks is None else talks
    return {"id": f"run_{side}_{sim}", "simulation_id": f"sim_{sim:03}", "state": "passed",
            "cases": len(talks), "passed": len(talks), "failed": 0,
            "started_at": "2026-12-01T10:00:00Z", "config_id": "config_1", "mode": "text",
            "scenario": f"ask for item {sim}", "assertion": f"item {sim} is named",
            "conversations": talks, **kw}


def side(name, n=N, change=None):
    return [(change or {}).get(i) or run(i, name) for i in range(n)]


def check(after, before=None, **kw):
    return sr.compare(side("a") if before is None else before, after, **kw)


def files(tmp_path, before, after, lines=False):
    out = []
    for name, runs in (("before", before), ("after", after)):
        p = tmp_path / f"{name}.json"
        p.write_text("\n".join(map(json.dumps, runs)) if lines else json.dumps(runs))
        out.append(str(p))
    return out


def cli_check(capsys, paths, *flags):
    code = cli.main(["check", *paths, "--json", *flags])
    said = capsys.readouterr()
    return code, json.loads(said.out), said.err


JUDGE = ["--judge-tpr", "0.95", "--judge-tnr", "0.95"]


def test_it_holds_up_on_enough_cases_once_the_judge_is_measured(tmp_path, capsys):
    paths = files(tmp_path, side("a"), side("b"))
    code, v, _ = cli_check(capsys, paths, "--source", "stream")
    assert code == 2 and v["judge"]["graded_by"] == "model judge"
    code, v, err = cli_check(capsys, paths, "--source", "stream", *JUDGE)
    assert code == 0 and v["decision"] == "ship" and v["cases"] == N
    assert v["cost"] == "not_recorded" and v["source"] == "stream"
    assert "do not say which version" in err and "several wordings" not in err


def test_got_worse_shows_the_scenario_the_assertion_and_the_judges_reason(tmp_path, capsys):
    after = side("b", change={i: run(i, "b", [talk(passed=False)]) for i in range(15)})
    code, v, err = cli_check(capsys, files(tmp_path, side("a"), after), "--source", "stream")
    assert code == 1 and v["lost"] == 15
    assert v["case_details"]["sim_000"] == {
        "input": "ask for item 0", "expected": "item 0 is named", "reason": "it never said so",
        "passed": {"before": "1 of 1", "after": "0 of 1"}}
    assert "sim_000: 1 of 1 passed before, 0 of 1 after" in err
    assert "asked: ask for item 0" in err and "the judge: it never said so" in err


def test_the_reason_is_only_what_the_judge_said_of_the_failed_conversations():
    two = [talk(0), talk(1, False)]
    v = check(side("b", change={0: run(0, "b", two)}),
              side("a", change={0: run(0, "a", [talk(0), talk(1)])}))
    assert v["case_details"]["sim_000"]["reason"] == "it never said so"


def test_too_few_is_too_close_to_call(tmp_path, capsys):
    paths = files(tmp_path, side("a", 8), side("b", 8))
    code, v, _ = cli_check(capsys, paths, "--source", "stream", *JUDGE)
    assert code == 2 and v["answer"] == "too close to call"


@pytest.mark.parametrize("state", ["errored", "cancelled", "running", "pending"])
def test_a_conversation_without_a_ruling_is_unanswered_never_a_fail(state):
    broken = run(0, "b", [talk(passed=None, state=state, error_code="model_failed")])
    v = check(side("b", change={0: broken}))
    assert v["unanswered"] == 1 and v["lost"] == 0
    assert v["unanswered_reasons"][0]["reason"] == f"a conversation is {state} (model_failed)"


def test_a_state_that_is_not_done_beats_a_ruling_and_a_done_one_needs_passed():
    v = check(side("b", change={0: run(0, "b", [talk(passed=True, state="errored")]),
                                1: run(1, "b", [talk(passed=None, state="passed")])}))
    assert v["unanswered"] == 2


def answer(tmp_path, capsys, before, after, *flags):
    """The whole command with a measured judge: without one nothing can hold up."""
    return cli_check(capsys, files(tmp_path, before, after), "--source", "stream", *JUDGE, *flags)


def ten(failing, bad=(False, None)):
    """Ten wordings, ``failing`` of them failed (or whatever ``bad`` says)."""
    return [talk(i, *bad) if i < failing else talk(i) for i in range(10)]


def wordings(name, n, failing):
    return [run(i, name, ten(failing(i))) for i in range(n)]


@pytest.mark.parametrize("n, already", [(240, 120), (200, 40), (200, 20), (120, 60)])
def test_a_simulation_that_already_failed_a_wording_can_still_get_worse(
        n, already, tmp_path, capsys):
    """95% of conversations to 55% read "holds up" while a simulation was one pass or fail."""
    before = wordings("a", n, lambda i: 1 if i < already else 0)
    after = wordings("b", n, lambda i: 9 if i < already else 0)
    code, v, _ = answer(tmp_path, capsys, before, after)
    assert code == 1 and v["decision"] == "do_not_ship" and v["lost"] == already
    assert v["case_details"]["sim_000"]["passed"] == {"before": "9 of 10", "after": "1 of 10"}


def test_ten_wordings_of_a_question_are_one_piece_of_evidence(tmp_path, capsys):
    def of(n):
        return answer(tmp_path, capsys, *(wordings(s, n, lambda i: 0) for s in "ab"))
    assert of(N)[0] == 0
    code, v, _ = of(20)
    assert v["cases"] == 20 and code == 2


def test_wordings_that_fail_differently_in_two_runs_are_not_losses():
    before = [run(i, "a", ten(1)) for i in range(N)]
    after = [run(i, "b", ten(1)[::-1]) for i in range(N)]
    v = check(after, before)
    assert v["lost"] == v["won"] == 0 and not v["case_details"]


@pytest.mark.parametrize("after", [
    [talk(i, False) for i in range(9)] + [talk(9, None, "errored")],
    [talk(0, False)]])                       # their rewriting step failed: one wording left
def test_failures_beside_unanswered_conversations_still_count(after, tmp_path, capsys):
    code, v, _ = answer(tmp_path, capsys, wordings("a", N, lambda i: 0),
                        [run(i, "b", after) for i in range(N)])
    assert v["lost"] == N and code == 1 and v["every_try"]["candidate_pass_rate"] == 0


def test_a_side_with_fewer_conversations_cannot_hold_up(tmp_path, capsys):
    after = side("b", change={0: run(0, "b", [talk(0)])})
    before = side("a", change={0: run(0, "a", [talk(0), talk(1), talk(2)])})
    code, v, err = cli_check(capsys, files(tmp_path, before, after), "--source", "stream", *JUDGE)
    assert code == 2 and v["unanswered"] == 1 and v["lost"] == 0
    why = v["unanswered_reasons"][0]["reason"]
    assert "the other side has 3 conversations of it and this one 1" in why
    assert "written anew in every run" in err


@pytest.mark.parametrize("passed", [True, False])
def test_a_conversation_an_error_stopped_is_neither_a_pass_nor_a_fail(passed, tmp_path, capsys):
    dead = talk(0, passed, ended="failed", error="the agent did not answer")
    code, v, _ = answer(tmp_path, capsys, side("a"), [run(i, "b", [dead]) for i in range(N)])
    assert v["unanswered"] == N and v["lost"] == 0 and code == 2


def test_the_counts_shown_are_of_conversations_that_were_judged():
    before = [run(i, "a", ten(1)[5:] + ten(1)[:1]) for i in range(N)]   # 5 of 6
    after = [run(i, "b", ten(9)) for i in range(N)]
    shown = check(after, before)["case_details"]["sim_000"]["passed"]
    assert shown == {"before": "5 of 6 (4 more had no answer)", "after": "1 of 10"}


def test_runs_of_one_simulation_are_more_conversations_of_it():
    assert sr.outcomes([run(0, "b", [talk(passed=False)]), run(0, "c")]) == {"sim_000": [0.0, 1.0]}


def test_a_run_with_no_conversations_is_unanswered():
    assert sr.outcomes([run(0, "b", [])]) == {"sim_000": ["a run has no conversations"]}


def test_different_agents_are_named(tmp_path):
    other = [run(i, "b", config_id="config_2") for i in range(3)]
    assert "config_1 before and config_2 after" in check(other, side("a", 3))["notes"][1]
    assert len(check(side("b", 3), side("a", 3))["notes"]) == 1


def test_a_flag_or_a_label_on_a_simulation_covers_its_conversations():
    before, after = (wordings(s, N, lambda i: 0) for s in "ab")
    v = check(after, before, flagged=[(f"sim_{i:03}", "candidate") for i in range(60)])
    assert v["flagged"]["runs"] == 60
    v = check(after, before, labels={f"sim_{i:03}": "new" if i < 5 else "old" for i in range(N)})
    assert v["labels"]["labelled"] == N and v["labels"]["labels_not_used"] == 0


@pytest.mark.parametrize("field, value", [("assertion", "another thing"), ("scenario", "other"),
                                          ("mode", "audio"), ("judge_target", "llm-other")])
def test_a_changed_ruler_or_question_leaves_the_case_unanswered(field, value):
    after = side("b", change={0: run(0, "b", [talk(passed=False)], **{field: value})})
    v = check(after)
    assert v["unanswered"] == 1 and v["lost"] == 0
    assert v["unanswered_reasons"][0]["reason"] == f"the {field} differs between the runs"


def test_an_absent_judge_and_mode_are_their_defaults():
    after = [run(i, "b", judge_target="llm-judge", mode=None) for i in range(N)]
    assert check(after)["unanswered"] == 0


def test_when_every_simulation_changed_it_stops_with_one_sentence(tmp_path):
    after = [run(i, "b", judge_target="llm-other") for i in range(3)]
    paths = files(tmp_path, side("a", 3), after)
    with pytest.raises(SystemExit, match="every simulation in both files differs in its judge_"):
        cli.main(["check", *paths, "--source", "stream"])


def test_the_same_run_twice_is_refused():
    with pytest.raises(ValueError, match="the same run twice"):
        check(side("a", 3), side("a", 3))
    with pytest.raises(ValueError, match="in one file twice"):
        sr.parse(json.dumps([run(0, "a"), run(0, "a")]))


def test_the_list_call_is_refused_and_says_which_call_to_save():
    listed = run(0, "a")
    del listed["conversations"]
    with pytest.raises(ValueError, match=r"GET /v1/agents/simulation-runs/\{id\}"):
        sr.parse(json.dumps([listed]))
    for other in ("", "[]", '{"hello": 1}', "[1]"):
        with pytest.raises(ValueError, match="not Stream simulation runs"):
            sr.parse(other)


def test_one_run_a_list_and_json_lines_all_read(tmp_path, capsys):
    one = run(0, "a")
    assert sr.parse(json.dumps(one)) == sr.parse(json.dumps([one])) == [one]
    paths = files(tmp_path, side("a"), side("b"), lines=True)
    code, v, _ = cli_check(capsys, paths, "--source", "stream", *JUDGE)
    assert code == 0 and v["cases"] == N


def test_one_saved_run_a_side_needs_no_source(tmp_path, capsys):
    for name in ("a", "b"):
        (tmp_path / name).write_text(json.dumps(run(0, name)))
    _, v, err = cli_check(capsys, [str(tmp_path / "a"), str(tmp_path / "b")])
    assert v["source"] == "stream" and "--source stream" in err
    listed = {k: x for k, x in run(0, "a").items() if k != "conversations"}
    (tmp_path / "a").write_text(json.dumps(listed))
    with pytest.raises(SystemExit, match="the list call leaves them out"):
        cli.main(["check", str(tmp_path / "a"), str(tmp_path / "b")])


def test_recognition_leaves_other_files_as_they_were_read(tmp_path):
    whole = run(0, "a")
    always = ("id", "simulation_id", "state", "started_at", "cases", "passed", "failed")
    others = [{k: x for k, x in whole.items() if k != gone} for gone in always]
    others += [{**whole, "scores": {"ok": 1}}, {"events": [whole]},
               {"id": "1", "simulation_id": "s", "conversations": [], "correct": True}]
    p = tmp_path / "x.json"
    for doc in others:
        p.write_text(json.dumps(doc))
        assert experiments.written_by(str(p)) == "", doc
    p.write_text(json.dumps({**whole, "testCases": []}))
    assert experiments.written_by(str(p)) == "deepeval"
    p.write_text(json.dumps(whole))
    assert experiments.written_by(str(p)) == "stream"


@pytest.mark.parametrize("flags, words", [
    (["--scorer", "passed"], "drop --scorer"),
    (["--also-at", "0.5"], "stream files say pass or fail"),
    (["--second-scorer", "x"], "one pass/fail per case")])
def test_flags_that_name_another_score_are_refused(tmp_path, flags, words):
    paths = files(tmp_path, side("a", 3), side("b", 3))
    with pytest.raises(SystemExit, match=words):
        cli.main(["check", *paths, "--source", "stream", *flags])


def test_rules_are_refused():
    with pytest.raises(ValueError, match="--rules cannot be checked"):
        check(side("b", 3), side("a", 3), rules=object())


def test_a_file_that_lost_conversations_is_not_read_as_a_pass(tmp_path, capsys):
    short = run(0, "b", [talk(0)], cases=3)
    code, v, _ = answer(tmp_path, capsys, side("a"), side("b", change={0: short}))
    assert v["unscored"]["candidate"] == 1 and code == 2
    assert "had 3 conversations and the file holds 1" in str(check(
        side("b", change={0: short}), side("a", change={0: run(0, "a", [talk()] * 3)}))[
        "unanswered_reasons"])


def test_a_threshold_is_refused_not_ignored(tmp_path):
    paths = files(tmp_path, side("a"), side("b"))
    with pytest.raises(SystemExit, match="--threshold has nothing to move"):
        cli.main(["check", *paths, "--source", "stream", "--threshold", "0.5"])
