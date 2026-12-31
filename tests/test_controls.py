import json

import pytest

from margin_referee import cli, controls
from margin_referee.checkup import Result


def _write(p, rows):
    p.write_text("\n".join(json.dumps(r) for r in rows))
    return str(p)


def test_controls_that_hold_exit_zero(tmp_path):
    good = _write(tmp_path / "g.jsonl", [{"id": "a", "pass": True}, {"id": "b", "pass": True}])
    bad = _write(tmp_path / "b.jsonl", [{"id": "a", "pass": False}, {"id": "b", "pass": False}])
    assert cli.main(["controls", "--must-pass", good, "--must-fail", bad]) == 0


def test_a_case_that_passes_a_wrong_answer_is_named(tmp_path):
    good = _write(tmp_path / "g.jsonl", [{"id": "a", "pass": True}, {"id": "b", "pass": True}])
    bad = _write(tmp_path / "b.jsonl", [{"id": "a", "pass": False}, {"id": "b", "pass": True}])
    assert cli.main(["controls", "--must-pass", good, "--must-fail", bad]) == 1
    r = controls.report([], [Result("a", False), Result("b", True)])
    assert r["accepts_a_wrong_answer"] == ["b"] and not r["holds"]


def test_a_case_that_fails_a_correct_answer_is_named():
    r = controls.report([Result("a", True), Result("b", False)], [Result("a", False)])
    assert r["rejects_a_correct_answer"] == ["b"] and not r["holds"]


def test_cases_with_no_wrong_answer_tried_are_listed_but_do_not_fail():
    r = controls.report([Result("a", True)], [Result("a", False)], case_ids=["a", "b"])
    assert r["holds"] and r["no_wrong_answer_tried"] == ["b"]


def test_errored_controls_are_not_graded(tmp_path):
    bad = _write(tmp_path / "b.jsonl", [{"id": "a", "error": "timeout"}])
    assert cli.main(["controls", "--must-fail", bad]) == 2


def test_nothing_graded_never_holds():
    assert controls.report([], [Result("a", None)])["holds"] is False


def test_only_correct_answers_never_holds(tmp_path):
    good = _write(tmp_path / "g.jsonl", [{"id": "a", "pass": True}])
    assert cli.main(["controls", "--must-pass", good]) == 2
    r = controls.report([Result("a", True)], [])
    assert not r["holds"] and r["missing"] == ["known-wrong"]


def test_an_errored_wrong_answer_is_not_a_wrong_answer_tried():
    r = controls.report([Result("a", True), Result("b", True)],
                        [Result("a", False), Result("b", None)], case_ids=["a", "b"])
    assert r["no_wrong_answer_tried"] == ["b"]


def _six(tmp_path, **changed):
    """One scored row for each of the six ways, all as they should be, but for ``changed``."""
    rows = {"must_pass": {"pass": True}, "another_way": {"pass": True}, "must_fail": {"pass": False},
            "shortcut": {"pass": False}, "side_change": {"pass": False},
            "no_evidence": {"error": "the database was not there"}, **changed}
    return ["controls", "--all-ways", *[x for name, row in rows.items() if row is not None for x in (
        "--" + name.replace("_", "-"), _write(tmp_path / f"{name}.jsonl", [{"id": "a", **row}]))]]


def test_a_grader_that_meets_all_six_ways_holds(tmp_path, capsys):
    assert cli.main(_six(tmp_path)) == 0
    assert "grader tried 6 of 6 ways" in capsys.readouterr().out


@pytest.mark.parametrize("way, row", [
    ("another_way", {"pass": False}), ("must_pass", {"pass": False}), ("must_fail", {"pass": True}),
    ("shortcut", {"pass": True}), ("side_change", {"pass": True}),
    ("no_evidence", {"pass": False}), ("no_evidence", {"pass": True})])
def test_one_way_gone_wrong_is_named_and_exits_one(tmp_path, capsys, way, row):
    assert cli.main(_six(tmp_path, **{way: row})) == 1
    name = {"must_pass": "right", "must_fail": "wrong"}.get(way, way.replace("_", " "))
    out = capsys.readouterr().out
    assert f"\n{name}: 1 tried, NOT " in out and "every control held" not in out


@pytest.mark.parametrize("way", ["another_way", "shortcut", "side_change", "no_evidence"])
def test_a_way_never_tried_is_said_and_all_ways_refuses(tmp_path, capsys, way):
    argv = _six(tmp_path, **{way: None})
    assert cli.main(argv) == 2
    assert f"never tried: {way.replace('_', ' ')}" in capsys.readouterr().out
    assert cli.main([a for a in argv if a != "--all-ways"]) == 0


def test_an_errored_row_is_not_a_way_tried(tmp_path):
    assert cli.main(_six(tmp_path, shortcut={"error": "timeout"})) == 2


def test_one_right_answer_is_said_and_two_are_not():
    one = controls.report([Result("a", True)], [Result("a", False)])
    assert one["holds"] and one["one_right_answer_tried"] == ["a"]
    assert "one right answer tried" in controls.plain(one)
    two = controls.report([Result("a", True), Result("a", True)], [Result("a", False)])
    assert two["one_right_answer_tried"] == [] and "one right" not in controls.plain(two)


def test_the_json_never_says_it_holds_beside_a_way_gone_wrong(tmp_path, capsys):
    cli.main([*_six(tmp_path, no_evidence={"pass": False}), "--json"])
    said = json.loads(capsys.readouterr().out)
    assert said["holds"] is False and said["ways"]["no evidence"]["wrong"] == ["a"]


def test_a_right_answer_that_was_refused_is_not_also_called_the_only_one():
    r = controls.report([Result("a", False)], [Result("a", False)])
    assert r["rejects_a_correct_answer"] == ["a"] and r["one_right_answer_tried"] == []


def test_one_file_cannot_stand_for_two_ways(tmp_path, capsys):
    f = _write(tmp_path / "g.jsonl", [{"id": "a", "pass": True}])
    assert cli.main(["controls", "--must-pass", f, "--another-way", f]) == 2
    assert "two ways" in capsys.readouterr().err


def test_the_two_old_flags_still_take_one_file_twice(tmp_path):
    f = _write(tmp_path / "g.jsonl", [{"id": "a", "pass": True}])
    assert cli.main(["controls", "--must-pass", f, "--must-fail", f]) == 1
