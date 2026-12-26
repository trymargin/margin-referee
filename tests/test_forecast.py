"""``forecast``: how likely a clear answer is. It may save a run; it may never pass one."""
import json
from types import SimpleNamespace as NS

import pytest

from margin_referee import cases, cli, forecast, replay, stats


def test_a_forecast_judges_each_simulated_run_as_the_verdict_would():
    for n, base, lost, won in ((200, 191, 2, 6), (200, 193, 16, 0), (150, 150, 1, 0), (99, 99, 0, 0)):
        r = stats.reach(n, base, lost, won)
        want = "worse" if r.worse else "holds" if r.holds else "too_close"
        assert forecast._judge(n, candidates=1, looks=1, max_drop=None)(base, lost, won) == want


def test_more_cases_and_less_noise_both_make_a_clear_answer_likelier():
    def holds(n, changed):
        return forecast.before(n, base=0.9, changed=changed)["holds"]
    assert holds(100, .05) < holds(200, .05) < holds(500, .05) and holds(300, .10) < holds(300, .02)


def test_a_change_as_bad_as_the_bar_is_almost_never_shown_to_hold():
    for n in (100, 200, 500):
        assert forecast.before(n, base=0.9, changed=0.05, drop=0.027)["holds"] < 0.08


def test_the_size_it_names_gives_the_chance_it_was_asked_for():
    n = forecast.cases_for(0.8, base=0.9, changed=0.05)
    assert forecast.before(n, base=0.9, changed=0.05)["holds"] > 0.75
    assert forecast.before(n // 2, base=0.9, changed=0.05)["holds"] < 0.7
    assert forecast.cases_for(0.8, base=0.6, changed=0.6) is None


#: (cases, baseline passed, lost, won) of runs this project finished; the order is what is shuffled.
CLEAR = [(200, 191, 2, 6), (200, 162, 1, 30), (150, 149, 0, 0), (200, 193, 16, 0), (150, 142, 53, 1)]
CLOSE = [(150, 150, 1, 0), (200, 196, 3, 0), (314, 286, 19, 7), (200, 185, 2, 0)]


def _stops(run, times=6):
    import random
    n, base, lost, won = run
    pairs = [(1, 0)] * lost + [(0, 1)] * won + [(1, 1)] * (base - lost) + [(0, 0)] * (n - base - won)
    rng, stopped = random.Random(3), 0
    for _ in range(times):
        rng.shuffle(pairs)
        named = [(str(i), b, c) for i, (b, c) in enumerate(pairs)]
        stopped += any(forecast.unlikely(named[:k], n, 0.05) for k in range(40, n, 40))
    return stopped / times


def test_it_stops_our_own_hopeless_runs_and_leaves_the_clear_ones_alone():
    assert sum(map(_stops, CLOSE)) / len(CLOSE) > 0.7 and sum(map(_stops, CLEAR)) / len(CLEAR) < 0.1


def _chat(passes):
    calls = iter(range(10_000))
    return lambda msgs, **k: NS(text="yes" if passes(next(calls)) else "no", cost_usd=0.001, finish_reason="stop",
                                input_tokens=1)


def _replayed(n, bad, **more):
    cs = cases.parse("\n".join(json.dumps({"id": str(i), "input": f"q{i}", "check": "contains", "expected": "yes"})
                               for i in range(n))).cases
    return replay.run(cs, _chat(lambda i: True), _chat(lambda i: i not in bad), cap_usd=9, workers=1, **more)


def test_a_run_stopped_on_a_forecast_ends_too_close_to_call_and_never_as_a_pass():
    r = _replayed(150, {3}, stop_below=0.05)
    assert "a forecast, not a verdict" in r.stopped and 40 <= len(r.pairs) < 150
    v = replay.verdict(r, 1)
    assert v["decision"] == "not_enough_evidence" and "forecast" in v["stopped"]


def test_it_is_off_unless_asked_and_a_clear_loss_is_still_a_loss():
    assert not _replayed(150, {3}).stopped and len(_replayed(150, {3}).pairs) == 150
    r = _replayed(150, set(range(0, 150, 3)), stop_below=0.05)
    assert r.stopped_early and replay.verdict(r, 1)["decision"] == "do_not_ship"
    r = _replayed(150, set(range(0, 150, 3)), stop_below=0.05, early_stop=False)
    assert not r.stopped_early and len(r.pairs) == 150


def test_a_run_of_no_failures_is_not_stopped():
    assert not _replayed(150, set(), stop_below=0.05).stopped


@pytest.mark.parametrize("argv, code", [
    (["500"], 0), (["200"], 1), (["200", "--at-least", "0.3"], 0), (["500", "--base", "1", "--changed", "0"], 0),
    (["0"], 2), (["no-such-file"], 2), (["200", "--base", "7"], 2), (["200", "--base", "0"], 2),
    (["200", "--max-drop", "6"], 0)])
def test_the_command(argv, code, capsys):
    assert cli.main(["forecast", *argv]) == code
    out = capsys.readouterr()
    assert ("never a verdict" in out.out) == (code != 2) and bool(out.err) == (code == 2)


def test_rates_are_measured_from_two_runs_or_said_to_be_assumed(tmp_path, capsys):
    def side(name, fails):
        f = tmp_path / name
        f.write_text("\n".join(json.dumps({"id": i, "scores": {"passed": int(i not in fails)}}) for i in range(100)))
        return str(f)
    a, b = side("a", {1, 2, 3, 4}), side("b", {3, 4, 5, 6})
    cli.main(["forecast", "200", "--from", a, b, "--json"])
    r = json.loads(capsys.readouterr().out)
    assert (r["base"], r["changed"], r["measured_from_cases"], r["assumed"]) == (0.96, 0.04, 100, [])
    cli.main(["forecast", "200", "--base", "0.8", "--json"])
    assert json.loads(capsys.readouterr().out)["assumed"] == ["changed"]


def test_a_scored_case_file_gives_its_own_pass_rate(tmp_path, capsys):
    """It read 90% for a file whose rows say 40%."""
    f = tmp_path / "scored.jsonl"
    f.write_text("\n".join(json.dumps({"id": f"c{i}", "input": f"scored {i}", "expected": "yes",
                                       "scores": {"correct": int(i % 10 < 4)}}) for i in range(150)))
    cli.main(["forecast", str(f), "--scorer", "correct", "--json"])
    r = json.loads(capsys.readouterr().out)
    assert r["base"] == 0.4 and r["assumed"] == ["changed"]
    cli.main(["forecast", str(f), "--scorer", "correct", "--base", "0.7", "--json"])
    assert json.loads(capsys.readouterr().out)["base"] == 0.7
    cli.main(["forecast", str(f), "--json"])  # another score's name: nothing to read
    assert json.loads(capsys.readouterr().out)["assumed"] == ["base", "changed"]


def _scored(tmp_path, rows):
    f = tmp_path / "scored.jsonl"
    f.write_text("\n".join(json.dumps({"input": f"thin {r['id']}", "expected": "yes", **r}) for r in rows))
    return str(f)


def test_a_partly_scored_file_is_not_read_as_the_rate_of_all(tmp_path, capsys):
    ok = {"scores": {"passed": 1}}
    for rows in ([{"id": f"c{i}", **(ok if i < 3 else {})} for i in range(150)],
                 [{"id": f"c{i}", **(ok if i < 75 else {"error": "timeout"})} for i in range(150)]):
        cli.main(["forecast", _scored(tmp_path, rows), "--json"])
        r = json.loads(capsys.readouterr().out)
        assert r["base"] == 0.9 and "base" in r["assumed"] and "of 150 cases have a usable score" in r["note"]


def test_with_two_models_in_the_file_the_first_is_the_one_in_use(tmp_path, capsys):
    rows = [{"id": f"c{i}", "metadata": {"model": m}, "scores": {"passed": int(m == "a" or i % 2 == 0)}}
            for m in ("a", "b") for i in range(150)]
    cli.main(["forecast", _scored(tmp_path, rows), "--json"])
    r = json.loads(capsys.readouterr().out)
    assert r["base"] == 1.0 and r["base_read_from_file"]


def test_a_file_where_nothing_passes_says_so(tmp_path, capsys):
    rows = [{"id": f"c{i}", "scores": {"passed": 0}} for i in range(150)]
    assert cli.main(["forecast", _scored(tmp_path, rows)]) == 2
    assert "no case in this file passes" in capsys.readouterr().err


@pytest.mark.parametrize("cost,saves,months,worth", [
    ("4", "0.5", 8.0, False), ("4", "2", 2.0, True), ("6", "2", 3.0, True), ("4", "0", None, False), ("0", "0.1", 0.0, True)])
def test_a_test_that_costs_more_than_a_few_months_of_its_saving_is_declined(capsys, cost, saves, months, worth):
    """Where a call costs next to nothing, a $4 test for 50 cents a month is not worth running."""
    args = ["forecast", "2000", "--test-cost", cost, "--saves-monthly", saves]
    assert cli.main([*args, "--json"]) == (0 if worth else 1)
    r = json.loads(capsys.readouterr().out)
    assert (r["pays_back_months"], r["worth_running"]) == (months, worth) and r["clear_if_as_good"] >= 0.5
    cli.main(args)
    said = capsys.readouterr().out
    assert ("Worth running." in said) == worth and ("saves too little" in said) != worth


def test_a_cheap_test_that_cannot_answer_is_still_declined(capsys):
    assert cli.main(["forecast", "20", "--test-cost", "0.01", "--saves-monthly", "100"]) == 1
    assert "add cases first" in capsys.readouterr().out


@pytest.mark.parametrize("bad", [["--test-cost", "4"], ["--saves-monthly", "4"],
                                 ["--test-cost", "-1", "--saves-monthly", "1"], ["--test-cost", "nan", "--saves-monthly", "1"]])
def test_half_or_impossible_money_is_refused(bad, capsys):
    assert cli.main(["forecast", "500", *bad]) == 2


# --- learning from finished runs --------------------------------------------------------------------

def _cells(n, base, lost, won, seed):
    import random
    c = list("l" * lost + "w" * won + "p" * (base - lost) + "f" * (n - base - won))
    random.Random(seed).shuffle(c)
    return {"cells": "".join(c), "candidates": 1, "max_drop": None, "suite": [f"{i}" for i in range(n)]}


HISTORY = [_cells(*CLEAR[i % 5], i) for i in range(12)] + [_cells(*CLOSE[i % 4], i) for i in range(8)]


def test_it_learns_a_level_that_saves_and_rarely_cuts_a_clear_run():
    got = forecast.learn(HISTORY)
    assert got["learned"] and got["clear"] == 12 and got["stop_below"] >= 0.05
    assert got["cut_short"] <= 0.05 and got["saved"] > 0.08


def test_with_few_clear_runs_it_keeps_the_default_and_says_so():
    got = forecast.learn(HISTORY[:9])
    assert (got["learned"], got["stop_below"]) == (False, 0.05) and forecast.learn([])["stop_below"] == 0.05


def test_when_every_level_cuts_clear_runs_it_does_not_stop_at_all(monkeypatch):
    monkeypatch.setattr(forecast, "during", lambda *a, **k: {"holds": 0.0, "worse": 0.0, "too_close": 1.0})
    assert forecast.learn(HISTORY)["stop_below"] == 0.0


def test_one_run_in_ten_goes_to_the_end_even_when_every_run_is_stopped(tmp_path):
    f = tmp_path / "h.jsonl"
    free = [{**r, "stop_below": 0.0, "finished": True} for r in HISTORY]
    cut = {**HISTORY[0], "stop_below": 0.05, "finished": False}

    def level(rows):
        f.write_text("\n".join(map(json.dumps, rows)) + '\n{"cells": "pp')     # and a half-written line
        return forecast.level_now(f)
    assert level(free)[0] > 0 and "learned from" in level(free)[1]
    assert level(free + [cut] * 8)[0] > 0
    assert level(free + [cut] * 9) == (0.0, level(free + [cut] * 9)[1]) and "goes to the end" in level(free + [cut] * 9)[1]
    assert level(free + [cut] * 9 + free[:1] + [cut] * 8)[0] > 0
    assert level(free * 11)[0] > 0                                            # past the 200 runs read back
    assert forecast.level_now(tmp_path / "none")[0] == 0.05


@pytest.mark.parametrize("bad", [{"candidates": "x"}, {"max_drop": "lots"}, {"cells": 7}, {"suite": None}])
def test_a_damaged_row_is_one_lost_lesson(tmp_path, bad):
    f = tmp_path / "h.jsonl"
    f.write_text("\n".join(map(json.dumps, [*HISTORY, {**HISTORY[0], **bad}])))
    assert len(forecast.history(f)) == len(HISTORY)


def test_almost_nothing_passing_is_still_a_forecast():
    assert forecast.before(300, base=0.02, changed=0.05)["too_close"] <= 1
    with pytest.raises(ValueError):
        forecast.before(300, base=0.02, changed=0.05, drop=0.03)


def test_only_a_run_that_reached_its_end_is_kept_and_nothing_in_it_can_be_read(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(replay, "LEDGER", tmp_path / "ledger.json")
    kept = tmp_path / "forecast.jsonl"
    text = "\n".join(json.dumps({"id": f"Ines Falk {i}", "input": f"secret {i}", "check": "contains", "expected": "yes"})
                     for i in range(150))
    cs = cases.parse(text).cases
    replay.remember(_replayed(150, {3}, stop_below=0.05), cs, 1, None, 0.05)
    assert [r["finished"] for r in forecast.history(kept)] == [False]
    for _ in range(3):
        replay.remember(_replayed(150, {3, 9, 20}), cs, 1, None)
    assert "Ines" not in kept.read_text() and "secret" not in kept.read_text()
    f = tmp_path / "cases.jsonl"
    f.write_text(text)
    cli.main(["forecast", str(f), "--json"])
    r = json.loads(capsys.readouterr().out)
    assert (r["base"], r["changed"], r["measured_from_runs"], r["assumed"]) == (1.0, 0.02, 3, [])


def test_a_folder_that_cannot_be_written_never_costs_the_verdict(tmp_path):
    (tmp_path / "x").write_text("a file, not a folder")
    forecast.remember(tmp_path / "x" / "h.jsonl", [("a", 1, 1)], {"1"}, candidates=1, max_drop=None)


@pytest.mark.parametrize("text", ["2", "-1", "often", "nan"])
def test_a_stop_level_that_means_nothing_is_refused(text):
    with pytest.raises(ValueError):
        forecast.stop_level(text)
