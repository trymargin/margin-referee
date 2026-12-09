import json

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
