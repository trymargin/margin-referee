"""``check --source deepeval``, and the exit code that follows the answer on every verdict
command: 0 holds up, 1 got worse, 2 too close to call or not enough evidence, 3 refused."""
from __future__ import annotations

import copy
import json
import pathlib

import pytest

from margin_referee import cli, deepeval_run

from test_preflight import Fake
from test_walkthrough_fixes import _fake_endpoints, _write_cases

EX = pathlib.Path(__file__).resolve().parent.parent / "examples" / "deepeval"
BASE, CAND = EX / "baseline.json", EX / "candidate.json"
AR, CORR = "Answer Relevancy", "Correctness [GEval]"


def _run(path=BASE) -> dict:
    return json.loads(path.read_text())


def _write(tmp_path, name, doc) -> str:
    p = tmp_path / name
    p.write_text(json.dumps(doc))
    return str(p)


def _check(*argv) -> list:
    return ["check", *map(str, argv), "--source", "deepeval"]


def _out(capsys) -> dict:
    return json.loads(capsys.readouterr().out)


# --- reading DeepEval's own formats -------------------------------------------------------------

def test_the_three_saved_shapes_read_the_same_cases():
    run = _run()
    wrapped = json.dumps({"testRunData": run})  # .deepeval/.latest_test_run.json
    snake = json.dumps({"test_results": [  # evaluate()'s EvaluationResult, dumped
        {"name": c["name"], "input": c["input"], "success": c["success"],
         "metrics_data": c["metricsData"], "actual_output": c["actualOutput"]}
        for c in run["testCases"]]})
    a = deepeval_run.parse(json.dumps(run))
    assert len(a) == 64 and a == deepeval_run.parse(wrapped)
    b = deepeval_run.parse(snake)
    assert [deepeval_run.metrics(c, "x") for c in b] == [deepeval_run.metrics(c, "x") for c in a]


@pytest.mark.parametrize("text,says", [
    ("not json", "is not JSON"),
    ('{"testCases": []}', "holds no DeepEval test cases"),
    ('{"testCases": [], "conversationalTestCases": [{"name": "t"}]}', "conversational"),
])
def test_an_unreadable_run_is_refused(text, says):
    with pytest.raises(ValueError, match=says):
        deepeval_run.parse(text)


# --- pass or fail per case ----------------------------------------------------------------------

def _ms(**success):
    return {n: {"name": n, "success": s} for n, s in success.items()}


def test_a_case_passes_only_on_every_required_metric_s_own_success():
    req = ["a", "b"]
    assert deepeval_run.outcome(_ms(a=True, b=True), req) == 1.0
    assert deepeval_run.outcome(_ms(a=True, b=False), req) == 0.0
    assert deepeval_run.outcome(_ms(a=False, b=True), ["b"]) == 1.0  # --scorer b
    assert deepeval_run.outcome(_ms(a=False, b=True), ["a"]) == 0.0


def test_errored_skipped_and_unrecorded_metrics_leave_the_case_unanswered():
    errored = {"a": {"name": "a", "success": False, "error": "judge timed out"}}
    assert "errored: judge timed out" in deepeval_run.outcome(errored, ["a"])
    assert "skipped" in deepeval_run.outcome(_ms(b=True), ["a", "b"])
    assert "no success" in deepeval_run.outcome({"a": {"name": "a"}}, ["a"])
    assert "no metric ran" in deepeval_run.outcome({}, ["a"])
    # a determined fail on one metric is a fail, whatever another did
    assert deepeval_run.outcome({**errored, **_ms(b=False)}, ["a", "b"]) == 0.0


def test_the_fixture_reads_the_errored_metric_as_unanswered_not_a_fail(capsys):
    assert cli.main(_check(BASE, CAND)) == 2
    v = _out(capsys)
    assert v["decision"] == "not_enough_evidence" and v["unanswered"] == 1
    assert v["metrics"] == [AR, CORR] and v["paired_by"] == "input"
    assert v["cases"] == 63 and v["baseline_passed"] == v["candidate_passed"] == 60


#: DeepEval metrics are model judges; a verdict graded by one says ship only with the judge's
#: TPR and TNR measured on held-out human labels (MAR-2383).
MEASURED = ["--judge-tpr", "0.9", "--judge-tnr", "0.85"]


def test_an_unmeasured_deepeval_judge_cannot_ship(capsys):
    assert cli.main(_check(BASE, CAND) + ["--scorer", AR, "--max-drop", "5"]) == 2
    v = _out(capsys)
    assert v["decision"] == "not_enough_evidence" and v["quality"] == "judge_not_trusted"
    assert v["judge"]["trusted"] is False and v["judge"]["on_scores_alone"]["decision"] == "ship"
    assert not v["promoted"]


def test_a_judge_below_the_bar_cannot_ship_and_says_which_rate(capsys):
    assert cli.main(_check(BASE, CAND) + ["--scorer", AR, "--max-drop", "5",
                                          "--judge-tpr", "0.95", "--judge-tnr", "0.6"]) == 2
    v = _out(capsys)
    assert v["decision"] == "not_enough_evidence" and "TNR 60%" in v["judge"]["why"]


def test_a_rate_outside_zero_to_one_is_refused():
    with pytest.raises(SystemExit, match="between 0 and 1"):
        cli.main(_check(BASE, CAND) + ["--scorer", AR, "--judge-tpr", "90"])


def test_one_metric_named_holds_up_and_reads_the_saving_from_token_cost(capsys):
    assert cli.main(_check(BASE, CAND) + ["--scorer", AR, "--max-drop", "5"] + MEASURED) == 0
    v = _out(capsys)
    assert v["decision"] == "ship" and v["promoted"] and v["cost"] == "cheaper"
    assert v["cases"] == 64 and v["scorer"] == AR and v["metrics"] == [AR]


def test_a_regressed_candidate_got_worse(tmp_path, capsys):
    bad = _run(CAND)
    for c in bad["testCases"][:12]:
        for m in c["metricsData"]:
            m["success"] = False
    assert cli.main(_check(BASE, _write(tmp_path, "bad.json", bad))
                    + ["--scorer", AR, "--max-drop", "5"] + MEASURED) == 1
    assert _out(capsys)["decision"] == "do_not_ship"


def test_no_token_cost_still_exits_0_when_it_holds_up(tmp_path, capsys):
    runs = []
    for p in (BASE, CAND):
        r = _run(p)
        for c in r["testCases"]:
            c.pop("tokenCost")
        runs.append(_write(tmp_path, p.name, r))
    assert cli.main(_check(*runs) + ["--scorer", AR, "--max-drop", "5"] + MEASURED) == 0
    v = _out(capsys)
    assert v["decision"] == "ship" and not v["promoted"] and v["cost"] == "not_recorded"


# --- pairing and refusals -----------------------------------------------------------------------

def test_cases_pair_by_name_when_inputs_repeat(tmp_path, capsys):
    runs = []
    for p in (BASE, CAND):
        r = _run(p)
        for c in r["testCases"]:
            c["input"] = "the same question"
        runs.append(_write(tmp_path, p.name, r))
    cli.main(_check(*runs) + ["--scorer", AR, "--max-drop", "5"] + MEASURED)
    v = _out(capsys)
    assert v["paired_by"] == "name" and v["cases"] == 64


def test_duplicate_case_ids_are_refused(tmp_path):
    r = _run()
    r["testCases"][1] = copy.deepcopy(r["testCases"][0])
    with pytest.raises(SystemExit, match="two test cases named 'test_case_0'"):
        cli.main(_check(_write(tmp_path, "dup.json", r), CAND))


def test_a_metric_twice_in_one_case_is_refused(tmp_path):
    r = _run()
    r["testCases"][0]["metricsData"].append(r["testCases"][0]["metricsData"][0])
    with pytest.raises(SystemExit, match="carries metric 'Answer Relevancy' twice"):
        cli.main(_check(_write(tmp_path, "twice.json", r), CAND))


def test_a_missing_metric_is_refused_by_name(tmp_path):
    with pytest.raises(SystemExit, match="has no metric named 'Faithfulness'; its metrics are: "
                                         "Answer Relevancy, Correctness"):
        cli.main(_check(BASE, CAND) + ["--scorer", "Faithfulness"])
    r = _run(CAND)
    for c in r["testCases"]:
        c["metricsData"] = c["metricsData"][:1]
    with pytest.raises(SystemExit, match="'Correctness \\[GEval\\]' is in the baseline run only"):
        cli.main(_check(BASE, _write(tmp_path, "one.json", r)))


def test_a_case_missing_from_one_run_is_unanswered(tmp_path, capsys):
    r = _run(CAND)
    del r["testCases"][3]
    assert cli.main(_check(BASE, _write(tmp_path, "short.json", r)) + ["--scorer", AR]) == 2
    v = _out(capsys)
    assert v["unanswered"] == 1 and v["decision"] == "not_enough_evidence"


# --- the exit code follows the answer -----------------------------------------------------------

def test_the_exit_table():
    assert {d: cli._exit({"decision": d}) for d in cli.EXIT} == {
        "ship": 0, "ship_if_worth_the_cost": 0, "do_not_ship": 1,
        "not_enough_evidence": 2, "refused_before_spend": 3}
    assert cli._exit({"decision": "something new"}) == 2  # unclear is never a ship


def _forget(tmp_path):
    """Start again with no earlier tries: running one change again is another try (2026-12-23)."""
    for f in tmp_path.rglob("ledger.json"):
        f.unlink()


def test_replay_exits_by_the_answer(tmp_path, monkeypatch, capsys):
    f = tmp_path / "cases.jsonl"
    _write_cases(f, 60)
    argv = ["replay", str(f), "--baseline", "base", "--candidate", "cand", "--cap", "5"]
    same_cost = Fake(0.01)
    _fake_endpoints(monkeypatch, tmp_path, same_cost, same_cost)
    assert cli.main(argv + ["--max-drop", "5"]) == 0  # holds up, no saving
    v = _out(capsys)
    assert v["decision"] == "ship" and not v["promoted"]
    worse = Fake(0.001, lambda i, limit, nth: "no" if i < 15 else None)
    _forget(tmp_path)
    _fake_endpoints(monkeypatch, tmp_path, Fake(0.01), worse)
    assert cli.main(argv + ["--max-drop", "5", "--no-early-stop"]) == 1
    assert _out(capsys)["decision"] == "do_not_ship"
    _write_cases(f, 20)
    _fake_endpoints(monkeypatch, tmp_path, Fake(0.01), Fake(0.001))
    assert cli.main(argv + ["--anyway"]) == 2
    assert _out(capsys)["decision"] == "not_enough_evidence"
    assert cli.main(argv) == 3
    assert _out(capsys)["decision"] == "refused_before_spend"


def test_a_refused_input_exits_3_never_1(tmp_path, capsys):
    # judged nothing, so it must not read as got worse in CI
    for argv in (_check(BASE, CAND) + ["--scorer", "Faithfulness"],
                 _check(BASE, CAND) + ["--baseline-provider", "x"],
                 ["check", str(BASE), str(CAND), "--source", "braintrust"]):
        with pytest.raises(SystemExit) as exc:
            cli.main(argv)
        assert exc.value.code == 3, argv
        assert capsys.readouterr().err.strip() == str(exc.value)
    with pytest.raises(SystemExit) as exc:  # judge is not a ship verdict: 2, "cannot tell"
        cli.main(["judge", str(BASE), str(CAND), str(CAND)])
    assert exc.value.code == 2   # a bare string exits 1, which judge uses for "scores moved"


def test_the_help_states_the_codes(capsys):
    for cmd in ("check", "replay"):
        with pytest.raises(SystemExit):
            cli.main([cmd, "--help"])
        text = " ".join(capsys.readouterr().out.split())
        assert "exit codes: 0 holds up (with or without a cost saving), 1 got worse, 2 too " \
               "close to call" in text, cmd


@pytest.mark.parametrize("decisions,code", [
    (("ship", "ship_if_worth_the_cost"), 0),
    (("ship", "do_not_ship", "refused_before_spend"), 1),  # one model that says no decides it
    (("ship", "not_enough_evidence"), 2),
    (("not_enough_evidence", "refused_before_spend"), 3),
])
def test_models_exits_by_every_model_s_answer(tmp_path, monkeypatch, decisions, code):
    f, tools = tmp_path / "cases.jsonl", tmp_path / "tools.json"
    _write_cases(f, 10)
    tools.write_text(json.dumps([{"type": "function", "function": {"name": "t"}}]))
    answers = iter(decisions)

    def one(*a, **kw):
        v = {"decision": next(answers)}
        return cli._exit(v), v
    monkeypatch.setattr(cli, "_replay_one", one)
    monkeypatch.setattr(cli, "_endpoint", lambda raw, model, *_: model)
    models = ",".join(f"m/{i}" for i in range(len(decisions)))
    assert cli.main(["replay", str(f), "--models", models, "--candidate-tools", str(tools),
                     "--cap", "1"]) == code


def test_a_malformed_deepeval_file_is_refused_with_3_never_1(tmp_path):
    """Review 2026-11-30: a list where a metric name belongs crashed the reader and exited 1,
    which CI reads as got worse."""
    import json
    from margin_referee import cli
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"testCases": [{"name": "c1", "input": "x",
                                              "metricsData": [{"name": ["l"], "success": True}]}]}))
    only_junk = tmp_path / "junk.json"
    only_junk.write_text(json.dumps({"testCases": [1, 2]}))
    for f in (bad, only_junk):
        try:
            code = cli.main(["check", str(f), str(f), "--source", "deepeval"])
        except SystemExit as exc:
            code = exc.code
        assert code == 3, f"{f.name} exited {code}"


def test_any_reader_crash_on_a_verdict_command_exits_3(tmp_path, monkeypatch):
    from margin_referee import cli

    def boom(a):
        raise TypeError("unhashable type: 'list'")
    monkeypatch.setattr(cli, "_check", boom)
    assert cli.main(["check", "a", "b"]) == 3


def test_models_carries_the_price_into_every_model_s_verdict(tmp_path, monkeypatch, capsys):
    """Review of MAR-2394: --price on the --models path was dropped without a word."""
    f, tools = tmp_path / "cases.jsonl", tmp_path / "tools.json"
    _write_cases(f, 10)
    tools.write_text(json.dumps([{"type": "function", "function": {"name": "t"}}]))

    def one(*a, **kw):
        v = {"decision": "ship", "cases": 10, "baseline_passed": 10, "candidate_passed": 5,
             "baseline_cost_per_case": 0.01, "candidate_cost_per_case": 0.01, "repeats": 3}
        return cli._exit(v), v
    monkeypatch.setattr(cli, "_replay_one", one)
    monkeypatch.setattr(cli, "_endpoint", lambda raw, model, *_: model)
    assert cli.main(["replay", str(f), "--models", "m/0,m/1", "--candidate-tools", str(tools),
                     "--cap", "1", "--price", "0.1"]) == 0
    out = json.loads(capsys.readouterr().out)
    for v in out["verdicts"]:
        m = v["margin"]
        assert m["baseline"]["gross_margin"] == 0.9 and m["candidate"]["gross_margin"] == 0.8
        assert "ran 3 times" in m["note"]
