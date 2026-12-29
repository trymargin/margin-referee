"""`margin-referee noise`: how often a naive "X points better" rule fires between runs of one
system, next to the referee's verdict on the same pairs. It never invents a second run."""
import json

from margin_referee import cli, noise


def runs(*passes, n=100):
    """One run per argument: the first ``p`` cases pass, the rest fail."""
    return {f"run{j}": {f"c{i}": 1.0 if i < p else 0.0 for i in range(n)}
            for j, p in enumerate(passes)}


def flipped(base: dict, up: int, down: int) -> dict:
    """``base`` with ``up`` failing cases now passing and ``down`` passing cases now failing:
    the mixed flips repeat runs of one system show."""
    fails = [k for k, v in base.items() if v == 0.0][:up]
    passes = [k for k, v in base.items() if v == 1.0][:down]
    return {k: 1.0 if k in fails else 0.0 if k in passes else v for k, v in base.items()}


def test_a_four_point_wobble_fires_the_naive_rule_and_not_the_referee():
    base = runs(80)["run0"]
    rs = {"a": base, "b": flipped(base, 7, 3), "c": flipped(base, 3, 2)}  # 80, 84, 81
    r = noise.report(rs, points=3)
    assert r["comparisons"] == 3
    assert [p["difference_points"] for p in r["pairs"]] == [4.0, 1.0, -3.0]
    assert [p["naive_fires"] for p in r["pairs"]] == [True, False, True]
    assert r["naive"] == {"fired": 2, "rate": 0.6667, "blocked": 1, "blocked_rate": 0.3333}
    assert r["referee"]["false_alarms"] == 0 and r["referee"]["bound_above_zero"] == 0
    assert all(p["worst_case_points"] < 0 for p in r["pairs"])  # no gain claimed


def test_a_bound_above_zero_is_shown_and_is_not_a_false_alarm(capsys):
    r = noise.report(runs(80, 88))  # 8 wins, 0 losses: the bound's worst case clears zero
    p = r["pairs"][0]
    assert p["worst_case_points"] > 0 and p["bound_above_zero"] and p["decision"] == "ship"
    assert not p["referee_false_alarm"] and r["referee"]["false_alarms"] == 0
    assert r["referee"]["bound_above_zero"] == 1
    assert "says holds up (not worse); it does not claim better" in cli._noise_line(p)


def test_do_not_ship_on_identical_systems_is_the_referees_false_alarm():
    r = noise.report(runs(90, 70))  # 20 losses, 0 wins
    assert r["pairs"][0]["decision"] == "do_not_ship"
    assert r["referee"]["false_alarms"] == 1 and r["referee"]["rate"] == 1.0
    assert "FALSE ALARM" in cli._noise_line(r["pairs"][0])


def test_a_negative_firing_is_counted_as_a_block():
    r = noise.report(runs(84, 80, 88), points=3)  # -4, +4, +8
    assert [p["naive_blocks"] for p in r["pairs"]] == [True, False, False]
    assert r["naive"]["fired"] == 3 and r["naive"]["blocked"] == 1
    assert "would have blocked" in r["summary"]


def test_identical_runs_never_fire():
    r = noise.report(runs(90, 90), points=3)
    assert r["naive"]["fired"] == 0 and r["pairs"][0]["difference_points"] == 0.0


def test_the_points_flag_is_the_teams_rule():
    assert noise.report(runs(80, 84), points=5)["naive"]["fired"] == 0
    assert noise.report(runs(80, 84), points=4)["naive"]["fired"] == 1


def test_an_unanswered_case_is_left_out_of_the_rates_and_reaches_the_referee():
    rs = runs(80, 80)
    rs["run1"]["c0"] = "the run errored"  # c0 passed in run0
    r = noise.report(rs)
    p = r["pairs"][0]
    assert p["cases"] == 99 and r["runs"][1]["unanswered"] == 1
    assert p["decision"] == "not_enough_evidence"


def test_one_run_is_refused_and_never_compared_with_itself(tmp_path, capsys):
    f = tmp_path / "one.jsonl"
    f.write_text("".join(json.dumps({"id": f"c{i}", "pass": i % 2 == 0}) + "\n"
                         for i in range(50)))
    assert cli.main(["noise", str(f)]) == 2
    assert "second run" in json.loads(capsys.readouterr().out)["error"]


def test_a_split_is_labelled_and_the_referee_does_not_pair_it(tmp_path, capsys):
    f = tmp_path / "one.jsonl"
    f.write_text("".join(json.dumps({"id": f"c{i}", "pass": i % 2 == 0}) + "\n"
                         for i in range(50)))
    assert cli.main(["noise", str(f), "--split-seed", "7", "--splits", "10", "--json"]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["mode"] == "split" and r["label"].startswith("SPLIT, NOT REPEAT RUNS")
    assert r["referee"]["applies"] is False and len(r["difference_points"]) == 10
    again = noise.split({f"c{i}": float(i % 2 == 0) for i in range(50)}, 7, 10)
    assert again["difference_points"] == r["difference_points"]  # seeded: the same halves


def test_runs_come_from_a_run_field_or_from_separate_files(tmp_path, capsys):
    f = tmp_path / "reps.jsonl"
    f.write_text("".join(json.dumps({"id": f"c{i}", "pass": i < p, "run": rep}) + "\n"
                         for rep, p in enumerate((80, 84)) for i in range(100)))
    assert cli.main(["noise", str(f), "--json"]) == 0
    r = json.loads(capsys.readouterr().out)
    assert [x["label"] for x in r["runs"]] == [f"{f}#0", f"{f}#1"]
    assert r["pairs"][0]["difference_points"] == 4.0 and r["naive"]["fired"] == 1


def test_inspect_epochs_are_runs(tmp_path, capsys):
    samples = [{"id": i, "epoch": e, "scores": {"match": {"value": "C" if i < p else "I"}}}
               for e, p in ((1, 80), (2, 84)) for i in range(100)]
    (tmp_path / "log.json").write_text(json.dumps({"status": "success", "eval": {},
                                                   "samples": samples}))
    assert cli.main(["noise", str(tmp_path / "log.json"), "--source", "inspect",
                     "--scorer", "match", "--json"]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["comparisons"] == 1 and r["pairs"][0]["difference_points"] == 4.0


def test_the_readme_examples_are_these_commands_real_output(monkeypatch, capsys):
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[1]
    monkeypatch.chdir(root / "examples" / "noise")
    block = (root / "README.md").read_text().split("$ cd examples/noise\n")[1].split("\n```")[0]
    runs_ = block.split("$ margin-referee noise ")[1:]
    assert len(runs_) == 5
    for chunk in runs_:
        name, _, pasted = chunk.partition("\n")
        assert cli.main(["noise", name]) == 0
        assert capsys.readouterr().out.strip() == pasted.strip(), name


def test_a_fixed_bar_flips_on_an_unchanged_system_and_counts_the_pull_requests_it_would_fail():
    # Three runs of one system on 20 cases: 18, 17 and 16 passes. A 90% bar passes run 1 and
    # fails runs 2 and 3, though nothing changed (the gate Agnost ships: "fail the pull request
    # when the run falls below the pass bar"). Each flip has the later run below the bar.
    def run(passes):
        return {f"c{i}": 1.0 if i < passes else 0.0 for i in range(20)}
    r = noise.report({"r1": run(18), "r2": run(17), "r3": run(16)}, bar=0.9)
    assert r["bar"] == {"bar": 0.9, "flipped": 2, "failed_for_nothing": 2, "rate": 0.6667}
    assert "changed its answer on 2 of 3 pairs" in r["summary"]
    assert "would have failed though nothing changed: 2." in r["summary"]
    # Reversed order: the later runs clear the bar, so no pull request is failed.
    r = noise.report({"r3": run(16), "r2": run(17), "r1": run(18)}, bar=0.9)
    assert (r["bar"]["flipped"], r["bar"]["failed_for_nothing"]) == (2, 0)


def test_no_bar_no_bar_block():
    r = noise.report({"a": {"c": 1.0}, "b": {"c": 1.0}})
    assert "bar" not in r and "pass bar" not in r["summary"]


def test_bar_as_a_percent_on_the_command_line(tmp_path, capsys):
    f = tmp_path / "runs.jsonl"
    rows = [{"id": f"c{i}", "pass": i < p, "run": k} for k, p in ((1, 18), (2, 17)) for i in range(20)]
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert cli.main(["noise", str(f), "--bar", "90", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["bar"]["bar"] == 0.9


def test_the_cases_that_moved_are_named_and_a_failed_call_is_not_one_of_them():
    from margin_referee import noise
    runs = {"a": {"x": 1.0, "y": 1.0, "z": 0.0, "w": 1.0, "only": 1.0},
            "b": {"x": 0.0, "y": 1.0, "z": 0.0, "w": "timeout"},
            "c": {"x": 1.0, "y": 1.0, "z": 0.0, "w": 1.0}}
    c = noise.by_case(runs)
    assert c["changed"] == [{"case": "x", "passed": 2, "of": 3}] and c["steady"] == 3
    assert c["no_answer"] == [{"case": "w", "no_answer": 1, "of": 3, "why": "timeout"}]
    assert c["absent"] == [{"case": "only", "absent": 2, "of": 3}]
    failed, moved, absent = noise.case_lines(c)
    assert "w (no score in 1 of 3)" in failed and "only" not in failed
    assert "Of the 4 cases scored in two or more runs, 1 changed" in moved
    assert "x (passed 2 of 3)" in moved
    assert "do not hold the same cases: only (missing from 2 of 3)" in absent
    assert noise.report(runs)["by_case"] == c


def test_files_over_different_cases_never_speak_of_a_failed_call():
    from margin_referee import noise
    runs = {"a": {f"c{i}": 1.0 for i in range(6)}, "b": {f"c{i}": 0.0 for i in range(3, 9)}}
    text = " ".join(noise.case_lines(noise.by_case(runs)))
    assert "failed" not in text and "6 cases had no row in some run" in text
    assert "Of the 3 cases scored in two or more runs, 3 changed" in text


def test_a_steady_suite_a_long_list_and_a_long_name_read_plainly():
    from margin_referee import noise
    same = {"a": {"x": 1.0}, "b": {"x": 1.0}}
    assert noise.case_lines(noise.by_case(same)) == [
        "No case changed: 1 case gave the same result every time."]
    many = {r: {f"{i:02d}" + "n" * 300: v for i in range(30)} for r, v in (("a", 1.0), ("b", 0.0))}
    line = noise.case_lines(noise.by_case(many))[0]
    assert "and 20 more" in line and line.count("(passed") == 10 and len(line) < 1200
    even = {"a": {"m": 1.0, "k": 0.0}, "b": {"m": 1.0, "k": 0.0}, "c": {"m": 0.0, "k": 1.0}}
    assert [x["case"] for x in noise.by_case(even)["changed"]] == ["k", "m"]
