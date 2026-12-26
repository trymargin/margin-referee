"""The fit check-up: each line kind, the lead line, the never-fail arithmetic, and that the old
``fit`` fields survive."""
from __future__ import annotations

import json

import pytest

from margin_referee import checkup, cli
from margin_referee.cases import parse
from margin_referee.checkup import Result


def _cases(n, seg=None):
    return parse("\n".join(json.dumps({"id": f"c{i}", "input": f"q{i}", "expected": "yes",
                                       **({"segment": seg(i)} if seg else {})})
                           for i in range(n))).cases


def _line(out, name):
    return next(x for x in out["lines"] if x["line"] == name)


@pytest.mark.parametrize("runs,want", [(1, 0.9), (11, 0.3138), (29, 0.0471), (0, 1.0)])
def test_the_unseen_chance_is_one_minus_p_to_the_n(runs, want):
    assert checkup.unseen(runs) == pytest.approx(want, abs=1e-4)


def test_the_run_floor_is_where_a_10pct_rate_goes_unseen_under_5pct():
    assert checkup.RUN_FLOOR == 29
    assert checkup.unseen(28) > 0.05 >= checkup.unseen(29)


def test_the_words_for_a_check_that_never_failed():
    assert checkup.never_words(11, 11) == ("passed 11 of 11; a 10% failure rate would go unseen "
                                           "about 31% of the time: too few runs to say")
    assert checkup.never_words(40, 40).endswith("about 1% of the time")
    assert checkup.never_words(0, 12).startswith("failed 12 of 12; a 10% pass rate")


def test_constant_checks_report_every_run_count_and_never_call_one_fine():
    rows = checkup.constant_checks({"a": [True] * 11, "b": [True, False] * 20,
                                    "c": [False] * 30, "d": [None, True]})
    assert [(r["name"], r["runs"], r["never"], r["enough_runs"]) for r in rows] == \
        [("a", 11, "failed", False), ("c", 30, "passed", True), ("d", 1, "failed", False)]
    assert all("fine" not in r["says"] and "broken" not in r["says"] for r in rows)


def test_a_case_file_alone_measures_size_and_says_what_else_to_supply():
    out = checkup.checkup(_cases(50), [])
    assert out["lead"] == "1 thing blocks a verdict" and out["blockers"] == 1
    size = _line(out, "size against the bar")
    assert size["kind"] == "blocker" and (size["count"], size["n"]) == (50, 111)
    for name in ("run accounting", "saturation", "cases that never fail or never pass",
                 "judge agreement", "flakiness under repeats", "discriminating power"):
        line = _line(out, name)
        assert line["kind"] == "not_measured" and line["count"] is None and line["n"] is None
        assert line["says"].startswith("not measured")


def _res(cases, passes, model="m", run=""):
    return [Result(f"c{i}", p, model, run) for i, p in zip(range(cases), passes)]


def test_nothing_blocks_a_complete_clean_large_run():
    out = checkup.checkup(_cases(150), _res(150, [True] * 140 + [False] * 10),
                          expected=[f"c{i}" for i in range(150)])
    assert out["lead"] == "nothing blocks a verdict at this size" and out["blockers"] == 0
    acct = _line(out, "run accounting")
    assert acct["kind"] == "observation" and (acct["count"], acct["n"]) == (0, 150)
    sat = _line(out, "saturation")
    assert sat["kind"] == "observation" and (sat["count"], sat["n"]) == (140, 150)


def test_missing_and_errored_cases_block_and_are_counted():
    res = _res(148, [True] * 148) + [Result("c148", None, "m", "", "timeout")]
    out = checkup.checkup(_cases(150), res, expected=[f"c{i}" for i in range(150)])
    acct = _line(out, "run accounting")
    assert acct["kind"] == "blocker" and (acct["count"], acct["n"]) == (2, 150)
    assert acct["missing_cases"] == ["c149"] and acct["errored_cases"] == ["c148"]
    assert acct["error_reasons"] == [{"reason": "timeout", "runs": 1}]


def test_without_a_manifest_completeness_is_unknown_not_zero():
    out = checkup.checkup(_cases(150), _res(150, [True] * 150))
    acct = _line(out, "run accounting")
    assert acct["kind"] == "not_measured" and acct["missing"] is None
    assert "completeness unknown: supply the run manifest" in acct["says"]
    assert "only a loss can show" in _line(out, "saturation")["says"]


def test_never_failed_cases_are_reported_below_the_run_floor():
    out = checkup.checkup(_cases(150), _res(150, [True] * 150))
    line = _line(out, "cases that never fail or never pass")
    assert line["kind"] == "observation" and (line["never_failed"], line["n"]) == (150, 150)
    assert "too few runs to say" in line["says"]


def test_exact_copies_block_only_when_they_hide_a_too_small_suite():
    dup = parse("\n".join(json.dumps({"id": f"c{i}", "input": f"q{i % 60}", "expected": "yes"})
                          for i in range(120))).cases
    line = _line(checkup.checkup(dup, []), "duplicate cases")
    assert line["kind"] == "blocker" and (line["count"], line["distinct"]) == (60, 60)
    assert _line(checkup.checkup(_cases(120), []), "duplicate cases")["kind"] == "observation"


def test_judge_agreement_blocks_under_the_bar_and_needs_labels_of_both_kinds():
    good = [Result(f"c{i}", True, "m", "", "", judge=i < 20, human=i < 20) for i in range(40)]
    assert _line(checkup.checkup([], good), "judge agreement")["kind"] == "observation"
    bad = [Result(f"c{i}", True, "m", "", "", judge=True, human=i < 20) for i in range(40)]
    line = _line(checkup.checkup([], bad), "judge agreement")
    assert line["kind"] == "blocker" and line["tpr"] == 0.0 and line["tnr"] == 1.0
    few = [Result(f"c{i}", True, "m", "", "", judge=True, human=True) for i in range(40)]
    assert _line(checkup.checkup([], few), "judge agreement")["kind"] == "not_measured"


def test_a_release_critical_segment_under_its_floor_blocks():
    cases = _cases(150, seg=lambda i: "a" if i < 30 else "b")
    line = _line(checkup.checkup(cases, [], critical=("a",)), "segment coverage")
    assert line["kind"] == "blocker" and line["critical_needs"] == 125
    assert _line(checkup.checkup(cases, []), "segment coverage")["kind"] == "observation"


def test_flakiness_blocks_when_more_repeats_are_needed_than_were_run():
    flaky = _res(100, [True] * 100, run="0") + _res(100, [i % 5 != 0 for i in range(100)],
                                                    run="1")
    line = _line(checkup.checkup([], flaky), "flakiness under repeats")
    assert line["kind"] == "blocker" and line["count"] == 20 and line["repeats_run"] == 2
    steady = _res(100, [True] * 100, run="0") + _res(100, [True] * 100, run="1")
    assert _line(checkup.checkup([], steady), "flakiness under repeats")["kind"] == "observation"


def test_two_models_measure_discriminating_power():
    res = _res(10, [True] * 10, "a") + _res(10, [i > 2 for i in range(10)], "b")
    line = _line(checkup.checkup([], res), "discriminating power")
    assert line["kind"] == "observation" and (line["count"], line["n"]) == (3, 10)


def test_results_are_read_from_braintrust_promptfoo_and_jsonl():
    bt = "\n".join(json.dumps({"dataset_record_id": f"t{i}#{r}", "scores": {"pass": 1.0},
                               "metadata": {"model": "x"}}) for i in range(3) for r in (0, 1))
    got = checkup.read_results(bt, run_suffix="#")
    assert {(r.case, r.run, r.passed, r.model) for r in got} >= {("t0", "1", True, "x")}
    assert checkup.read_results(bt)[0].case == "t0#0"  # no suffix declared: the id is the case
    pf = json.dumps({"results": {"results": [
        {"testCase": {"description": "a"}, "success": True, "provider": {"id": "p"}},
        {"testCase": {"description": "b"}, "success": False, "error": "boom",
         "failureReason": 2}]}})
    assert [(r.case, r.passed, r.error) for r in checkup.read_results(pf)] == \
        [("a", True, ""), ("b", None, "boom")]
    assert checkup.read_results(json.dumps({"id": "c", "input": "q", "expected": "y"})) == []


def test_fit_keeps_its_old_fields_and_adds_the_checkup(tmp_path, capsys):
    f = tmp_path / "cases.jsonl"
    f.write_text("\n".join(json.dumps({"id": f"c{i}", "input": f"q{i}", "expected": "yes"})
                           for i in range(150)))
    r = tmp_path / "runs.jsonl"
    r.write_text("\n".join(json.dumps({"id": f"c{i}", "pass": True}) for i in range(149)))
    assert cli.main(["fit", str(f)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert {"graded", "ungraded", "needed", "ready", "losses_absorbed",
            "ungraded_examples"} <= set(out)
    assert out["graded"] == 150 and out["needed"] == 111 and out["ready"]
    assert out["lead"] == "nothing blocks a verdict at this size"
    assert cli.main(["fit", str(f), "--results", str(r)]) == 2
    out = json.loads(capsys.readouterr().out)
    assert not out["ready"] and out["lead"] == "1 thing blocks a verdict"
    assert _line(out, "run accounting")["missing_cases"] == ["c149"]


def test_fit_says_not_ready_and_the_real_size_when_the_current_model_misses_most_cases(tmp_path, capsys):
    """It printed "ready": true and "needed": 111 beside "150 cases: too few, 293 needed"."""
    f, r = tmp_path / "cases.jsonl", tmp_path / "runs.jsonl"
    f.write_text("\n".join(json.dumps({"id": f"c{i}", "input": f"q{i}", "expected": "yes"})
                           for i in range(150)))
    r.write_text("\n".join(json.dumps({"id": f"c{i}", "pass": i % 3 == 0}) for i in range(150)))
    assert cli.main(["fit", str(f), "--results", str(r)]) == 2
    out = json.loads(capsys.readouterr().out)
    assert not out["ready"]
    assert out["needed"] == _line(out, "size against the bar")["cases_needed"] > 150


def _fit(tmp_path, capsys, n, ok, *more, group=None):
    f, r = tmp_path / "cases.jsonl", tmp_path / "runs.jsonl"
    f.write_text("\n".join(json.dumps({"id": f"c{i}", "input": f"q{i}", "expected": "yes",
                                       **({"group": f"g{i % group}"} if group else {})}) for i in range(n)))
    r.write_text("\n".join(json.dumps({"id": f"c{i}", "pass": ok(i)}) for i in range(n)))
    code = cli.main(["fit", str(f), "--results", str(r), *more])
    got = capsys.readouterr()
    return code, json.loads(got.out), got.err


@pytest.mark.parametrize("n,ok,more,group", [
    (150, lambda i: i % 3 == 0, (), None), (111, lambda i: i % 3 == 0, (), None),
    (100, lambda i: True, (), None), (150, lambda i: True, ("--baseline-rate", "0.5"), None),
    (150, lambda i: False, (), None), (150, lambda i: True, (), 10), (150, lambda i: True, ("--candidates", "3"), None)])
def test_every_size_field_agrees_with_the_line_that_judges_the_size(tmp_path, capsys, n, ok, more, group):
    code, out, err = _fit(tmp_path, capsys, n, ok, *more, group=group)
    fits = _line(out, "size against the bar")["kind"] == "observation"
    assert (out["losses_absorbed"] is not None) == fits
    assert (out["needed"] is not None and out["units"] >= out["needed"]) == fits
    assert out["ready"] == (code == 0) == ("ready to replay" in err)


def test_a_suite_the_current_model_never_passes_names_no_number(tmp_path, capsys):
    code, out, err = _fit(tmp_path, capsys, 150, lambda i: False)
    assert code == 2 and out["needed"] is None and "passes none" in err and "2000" not in err


def test_fit_on_a_folder_or_missing_file_says_so_and_exits_2(tmp_path, capsys):
    from margin_referee import cli
    for bad in (str(tmp_path), str(tmp_path / "nope.jsonl")):
        assert cli.main(["fit", bad]) == 2
        assert "needs a cases file" in capsys.readouterr().err


def test_a_scores_only_run_reads_its_segments_from_the_rows():
    """No case file (a scores-only export): segment coverage counts the segments the scored
    rows carry. Before this it read 0 for every segment and blocked a 153-case segment (two segments need 125 each)."""
    rows = "\n".join(json.dumps({"dataset_record_id": f"t{i}", "scores": {"pass": 1},
                                 "metadata": {"segment": "single" if i < 130 else "batch",
                                              "model": "m"}}) for i in range(135))
    results = checkup.read_results(rows, scorer="pass")
    assert {r.segment for r in results} == {"single", "batch"}
    line = next(x for x in checkup.checkup([], results, critical=("single",))["lines"]
                if x["line"] == "segment coverage")
    assert line["kind"] == "observation" and "single: 130" in line["says"], line


def test_fit_on_scores_only_says_the_old_fields_describe_a_replay(tmp_path, capsys):
    f = tmp_path / "scores.jsonl"
    f.write_text("\n".join(json.dumps({"dataset_record_id": f"c{i}", "scores": {"pass": 1}})
                           for i in range(150)))
    cli.main(["fit", str(f), "--scorer", "pass"])
    out = json.loads(capsys.readouterr().out)
    assert out["graded"] == 0 and not out["ready"] and "read lead and lines" in out["note"]
    assert _line(out, "size against the bar")["count"] == 150


def test_the_independence_line_says_which_reading_the_verdict_takes():
    from margin_referee.checkup import independence
    from margin_referee.cases import Case
    flat = [Case(id=f"c{i}", messages=[], check="equals") for i in range(30)]
    line = independence(flat)
    assert line["kind"] == "observation" and line["groups_declared"] == 0
    assert "treats each as independent" in line["says"]
    grouped = [Case(id=f"c{i}", messages=[], check="equals", group=f"g{i // 10}")
               for i in range(30)]
    g = independence(grouped)
    assert g["groups_declared"] == 3 and "count 3 independent units" in g["says"]
    assert independence([])["kind"] == "not_measured"


def test_the_never_changes_line_states_what_its_chance_assumes():
    """(1 - rate) ** runs is exact only for independent runs of one model (MAR-2330)."""
    from margin_referee.checkup import Result, never_changes
    line = never_changes([Result(case="c1", passed=True, model="m")] * 3)
    assert "assume independent runs" in line["says"] and "across every model" in line["says"]


def test_the_installed_version_can_be_asked_for(capsys):
    from margin_referee import __version__
    with pytest.raises(SystemExit) as e:
        cli.main(["--version"])
    assert e.value.code == 0 and capsys.readouterr().out.strip() == f"margin-referee {__version__}"
