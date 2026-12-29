"""A team's own bar (``--max-drop``) on ``check`` and ``replay``, ``check --source promptfoo``,
and the line that says why a too-close answer is too close when the suite is too small for the
bar."""
from __future__ import annotations

import base64
import json
import pathlib

import pytest

from margin_referee import cli, experiments, replay, said, stats
from margin_referee.decide import Evidence, decide

from test_preflight import Fake, _cases
from test_walkthrough_fixes import _fake_endpoints, _write_cases

PF = pathlib.Path(__file__).resolve().parent.parent / "examples" / "promptfoo" / "results.json"
BASE, CAND = "openai:gpt-4.1", "openai:gpt-4.1-mini"


# --- the bar ------------------------------------------------------------------------------------

def test_identical_92_of_100_is_too_close_at_the_default_bar_and_holds_at_5_points():
    # the default bar is relative: 3% of a 92% pass rate is 2.76 points, under the 3-point
    # rule-of-three floor on 100 cases. A team that accepts 5 points gets its answer.
    default = stats.bound_from_counts(100, 92, 0, 0)
    assert round(default.margin, 4) == 0.0276 and not default.supported
    five = stats.bound_from_counts(100, 92, 0, 0, max_drop=0.05)
    assert five.margin == 0.05 and five.supported
    assert stats.bound_from_counts(100, 92, 0, 0, max_drop=0.03).supported  # 3.0 <= 3.0
    assert not stats.bound_from_counts(100, 92, 0, 0, max_drop=0.01).supported


def test_a_drop_in_points_does_not_depend_on_the_baseline_rate():
    for passes in (100, 92, 60):
        assert stats.bound_from_counts(100, passes, 0, 0, max_drop=0.05).margin == 0.05
    assert stats.bound_from_counts(100, 60, 0, 0).margin < stats.bound_from_counts(
        100, 92, 0, 0).margin  # the default bar does


def test_the_default_bar_is_unchanged():
    assert stats.bar_threshold(None) == stats.PARITY_THRESHOLD == 0.97
    assert stats.gate_floor(1, stats.bar_threshold(None)) == stats.gate_floor(1) == 100
    for counts in ((120, 110, 3, 1), (200, 190, 0, 0), (100, 92, 5, 2)):
        a, b = stats.bound_from_counts(*counts), stats.bound_from_counts(*counts, max_drop=None)
        assert a == b


def test_the_floor_follows_the_bar():
    assert stats.gate_floor(1, stats.bar_threshold(0.05)) == 60
    assert stats.gate_floor(1, stats.bar_threshold(0.01)) == 300
    assert stats.reach(60, 60, max_drop=0.05).holds and not stats.reach(60, 60).holds


def test_a_loss_is_read_against_the_bar_set():
    pairs = [(f"c{i}", 1.0, 0.0 if i < 12 else 1.0) for i in range(200)]  # 6 points behind
    assert decide(Evidence(pairs=pairs))["decision"] == "do_not_ship"
    loose = decide(Evidence(pairs=pairs, max_drop=0.20))
    assert loose["decision"] != "do_not_ship"
    assert loose["quality_gap"]["bar_allows_points"] == -20.0
    assert "20 points" in loose["plan"]["assumptions"]["bar"]


def test_max_drop_out_of_range_or_with_a_judge_rate_raises():
    for bad in (0.0, -0.01, 0.21):
        with pytest.raises(ValueError):
            stats.bound_from_counts(100, 90, 0, 0, max_drop=bad)
    with pytest.raises(ValueError, match="false-fail"):
        stats.bound_from_counts(100, 90, 0, 0, max_drop=0.05, judge_false_pass=0.1)


def test_the_early_stop_reads_a_loss_against_the_bar_set():
    def lose(i, limit, nth):
        return "no" if i < 15 else None
    cs = _cases(100)
    strict = replay.run(cs, Fake(0.01), Fake(0.001, lose), cap_usd=10.0, workers=1)
    loose = replay.run(cs, Fake(0.01), Fake(0.001, lose), cap_usd=10.0, workers=1,
                       max_drop=0.20)
    assert strict.stopped_early and not loose.stopped_early
    assert len(loose.pairs) == 100


# --- the CLI's bar ------------------------------------------------------------------------------

def _pf(*extra):
    return ["check", str(PF), "--source", "promptfoo", "--baseline-provider", BASE,
            "--candidate-provider", CAND, *extra]


@pytest.mark.parametrize("bad,says", [("-1", "0 to 20 points"), ("25", "0 to 20 points"),
                                      ("0", "can never be met")])
def test_max_drop_outside_0_to_20_is_refused_in_plain_words(bad, says):
    with pytest.raises(SystemExit) as e:
        cli.main(_pf(f"--max-drop={bad}"))
    assert says in str(e.value)


def test_max_drop_with_a_judge_false_pass_rate_is_refused():
    with pytest.raises(SystemExit, match="false-fail"):
        cli.main(_pf("--max-drop", "5", "--judge-false-pass-rate", "0.1"))


def test_check_prints_the_bar_and_the_receipt_records_it(tmp_path, capsys):
    rc = tmp_path / "r.json"
    assert cli.main(_pf("--max-drop", "5", "--receipt", str(rc))) == 0
    out, err = capsys.readouterr()
    v = json.loads(out)
    assert v["decision"] == "ship" and v["cases_needed"] == 60
    assert v["bar"] == {"max_drop_points": 5.0, "set_by": "--max-drop",
                        "says": "the candidate's pass rate falls at most 5 points below the "
                                "baseline's (a bar the team set)"}
    assert "Bar: the candidate's pass rate falls at most 5 points" in err
    rule = json.loads(base64.b64decode(json.loads(rc.read_text())["payload"]))[
        "predicate"]["decisionRule"]
    assert rule["bar"] is None and rule["maxDropPoints"] == 5.0 and rule["setBy"] == "--max-drop"
    assert "set by the team" in rule["direction"]


def test_the_default_bar_is_printed_and_the_receipt_keeps_0_97(tmp_path, capsys):
    rc = tmp_path / "r.json"
    assert cli.main(_pf("--receipt", str(rc))) == 2
    out, err = capsys.readouterr()
    v = json.loads(out)
    assert v["bar"]["set_by"] == "default" and v["bar"]["max_drop_points"] is None
    assert "Bar: the candidate keeps at least 97% of the baseline's pass rate; here a drop of " \
           "at most 2.76 points" in err
    rule = json.loads(base64.b64decode(json.loads(rc.read_text())["payload"]))[
        "predicate"]["decisionRule"]
    assert rule["bar"] == 0.97 and "maxDropPoints" not in rule


def test_too_close_on_size_says_how_many_cases_would_read_holds_up(capsys):
    assert cli.main(_pf()) == 2
    out, err = capsys.readouterr()
    v = json.loads(out)
    assert v["decision"] == "not_enough_evidence" and v["plan"]["cases_to_hold"] == 109
    assert ("Why too close to call: 100 cases are too few for this bar. At the rates seen here, "
            "about 109 cases would read holds up (9 more)") in err
    assert err.splitlines()[-1].startswith("TOO CLOSE TO CALL")
    cli.main(_pf("--max-drop", "1"))
    assert "about 300 cases would read holds up (200 more)" in capsys.readouterr().err


def test_no_size_line_when_the_reason_is_not_size(capsys):
    v = {"decision": "not_enough_evidence", "unanswered": 2, "cases": 100,
         "plan": {"cases_to_hold": 200}, "settle": {}}
    assert said.size_line(v) == ""
    assert said.size_line({**v, "unanswered": 0, "decision": "ship"}) == ""
    assert said.size_line({**v, "unanswered": 0}).startswith("Why too close to call: 100")


def test_replay_takes_max_drop_for_its_size_refusal_and_its_verdict(tmp_path, monkeypatch,
                                                                    capsys):
    f = tmp_path / "cases.jsonl"
    _write_cases(f, 60)
    base, cand = Fake(0.01), Fake(0.001)
    _fake_endpoints(monkeypatch, tmp_path, base, cand)
    argv = ["replay", str(f), "--baseline", "base", "--candidate", "cand", "--cap", "5"]
    assert cli.main(argv) == 3  # the default bar needs 100 cases: refused before spend
    assert "the gate needs 100" in capsys.readouterr().err
    assert cli.main(argv + ["--max-drop", "5"]) == 0
    out, err = capsys.readouterr()
    v = json.loads(out)
    assert v["decision"] == "ship" and v["bar"]["max_drop_points"] == 5.0
    assert v["quality_gap"]["bar_allows_points"] == -5.0 and "Bar: " in err
    _write_cases(f, 50)
    assert cli.main(argv + ["--max-drop", "5"]) == 3  # and it is the second try, so it needs 73
    assert "the gate needs 73" in capsys.readouterr().err
    for led in tmp_path.rglob("ledger.json"):
        led.unlink()
    assert cli.main(argv + ["--max-drop", "5"]) == 3
    assert "a drop of at most 5 points) the gate needs 60" in capsys.readouterr().err


# --- promptfoo ----------------------------------------------------------------------------------

def _pf_doc(rows):
    return json.dumps({"results": {"version": 3, "results": rows}})


def _row(i, prov, ok, *, rep=None, cost=0.001, error=None):
    r = {"testIdx": i, "testCase": {"description": f"t{i}"}, "provider": {"id": prov},
         "success": ok, "cost": cost, "failureReason": 0 if ok else 1}
    if rep is not None:
        r["repeatIndex"] = rep
    if error:
        r.update(error=error, failureReason=2, success=False)
    return r


def test_one_file_with_both_providers_and_two_files_give_the_same_verdict(tmp_path, capsys):
    doc = json.loads(PF.read_text())
    rows = doc["results"]["results"]
    for name, prov in (("b", BASE), ("c", CAND)):
        mine = [r for r in rows if r["provider"]["id"] == prov]
        (tmp_path / f"{name}.json").write_text(_pf_doc(mine))
    cli.main(_pf())
    one = json.loads(capsys.readouterr().out)
    cli.main(["check", str(tmp_path / "b.json"), str(tmp_path / "c.json"),
              "--source", "promptfoo"])
    two = json.loads(capsys.readouterr().out)
    for k in ("decision", "cases", "baseline_passed", "candidate_passed", "lost", "won",
              "quality_gap", "cost"):
        assert one[k] == two[k], k
    assert one["cases"] == 100 and one["baseline_passed"] == one["candidate_passed"] == 92
    assert one["cost"] == "cheaper" and one["source"] == "promptfoo"


def test_promptfoo_mapping_pairs_by_test_and_maps_pass_fail_error_and_cost():
    rows = [_row(0, "a", True, cost=0.002), _row(0, "b", False, cost=0.001),
            _row(1, "a", True), _row(1, "b", True),
            _row(2, "a", False), _row(2, "b", True),
            _row(3, "a", True), _row(3, "b", None, error="timeout")]
    text = _pf_doc(rows)
    b, b_why, _asked = experiments.promptfoo_side(text, "a", "f")
    c, c_why, _asked = experiments.promptfoo_side(text, "b", "f")
    assert b == {"t0": (1.0, 0.002), "t1": (1.0, 0.001), "t2": (0.0, 0.001),
                 "t3": (1.0, 0.001)} and b_why == {}
    assert c == {"t0": (0.0, 0.001), "t1": (1.0, 0.001), "t2": (1.0, 0.001)}
    assert c_why == {"t3": "timeout"}
    v = experiments.promptfoo_compare(text, text, baseline_provider="a", candidate_provider="b")
    assert (v["cases"], v["lost"], v["won"], v["unanswered"]) == (3, 1, 1, 1)
    assert v["worse_cases"] == ["t0"]


def test_promptfoo_repeats_pass_only_when_every_repeat_passed():
    rows = [_row(0, "a", True, rep=0), _row(0, "a", False, rep=1),
            _row(1, "a", True, rep=0), _row(1, "a", True, rep=1)]
    b, _, _asked = experiments.promptfoo_side(_pf_doc(rows), None, "f")
    assert b["t0"][0] == 0.0 and b["t1"][0] == 1.0


def test_promptfoo_refuses_what_it_cannot_read_honestly(tmp_path):
    two = _pf_doc([_row(0, "a", True), _row(0, "b", True)])
    with pytest.raises(ValueError, match="2 providers"):
        experiments.promptfoo_side(two, None, "f")
    with pytest.raises(ValueError, match="its providers are: a, b"):
        experiments.promptfoo_side(two, "zz", "f")
    with pytest.raises(ValueError, match="appears twice"):  # two prompts, one provider
        experiments.promptfoo_side(_pf_doc([_row(0, "a", True), _row(0, "a", False)]), "a",
                                   "f")
    with pytest.raises(ValueError, match="no promptfoo results"):
        experiments.promptfoo_side(json.dumps({"results": {"results": []}}), None, "f")
    f = tmp_path / "r.json"
    f.write_text(two)
    for argv, says in (
            (["check", str(f), "--source", "promptfoo"], "name each side's provider"),
            (["check", str(f), "--source", "promptfoo", "--scorer", "x"], "drop --scorer"),
            # recognized as promptfoo without --source, and refused for the reason that applies
            (["check", str(f), str(f), "--baseline-provider", "a"], "name each side's provider"),
            (["check", str(f)], "name each side's provider"),
            (["check", str(f), "--scorer", "x"], "drop --scorer"),
            # and named as another tool, it is read as that tool
            (["check", str(f), str(f), "--baseline-provider", "a", "--source", "braintrust"], "--source promptfoo"),
            (["check", str(f), "--source", "braintrust"], "--scorer"),
            (["check", str(f), "--scorer", "x", "--source", "braintrust"], "two experiments")):
        with pytest.raises(SystemExit) as e:
            cli.main(argv)
        assert says in str(e.value), argv
