"""`check` says when it read no score at all, in place of advice about the size of the gap."""
import json

import pytest

from margin_referee import cli, experiments


def rows(n, make):
    return "\n".join(json.dumps({"id": f"c{i}", **make(i)}) for i in range(n))


def run(tmp_path, capsys, a, b, *extra):
    (tmp_path / "a.jsonl").write_text(a)
    (tmp_path / "b.jsonl").write_text(b)
    code = cli.main(["check", str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl"),
                     "--scorer", "ok", "--json", *extra])
    out = capsys.readouterr()
    return code, json.loads(out.out), out.err


@pytest.mark.parametrize("make, says", [
    (lambda i: {"ok": 1}, "on the row itself"),
    (lambda i: {"scores": {"accuracy": 1, "tone": 0.5}}, "accuracy, tone"),
    (lambda i: {"output": "x"}, "Give each row its score"),
    (lambda i: {"scores": {"ok": 85}}, "a number from 0 to 1"),
    (lambda i: {"scores": {"ok": "yes"}}, "a number from 0 to 1"),
])
def test_no_score_read_is_said_plainly(tmp_path, capsys, make, says):
    for extra in ((), ("--forced",)):
        code, v, err = run(tmp_path, capsys, rows(120, make), rows(120, make), *extra)
        assert v["decision"] == "not_enough_evidence" and code != 0
        assert "has a score named 'ok'" in v["why"] and says in v["next"]
        for wrong in ("too close to what", "keeping what you use", "does not show the candidate"):
            assert wrong not in v["next"] + err


def test_one_side_without_the_score_names_that_side(tmp_path, capsys):
    good, bad = (lambda i: {"scores": {"ok": 1}}), (lambda i: {"scores": {"pass": 1}})
    _, v, _ = run(tmp_path, capsys, rows(120, good), rows(120, bad))
    assert v["why"].startswith("no row in the candidate has") and "pass" in v["next"]
    assert "score that case 0" in v["next"]


def test_a_few_scored_rows_and_an_empty_side_keep_their_own_words():
    row = {"id": "c1", "scores": {"ok": 1}}
    assert experiments.nothing_scored({"baseline": [row, {"id": "c2"}], "candidate": [row]}, "ok") is None
    assert experiments.nothing_scored({"baseline": [row], "candidate": []}, "ok") is None


def test_every_other_format_with_nothing_to_compare_is_not_told_the_gap_is_close():
    from margin_referee.experiments import judge
    v = judge({}, {})
    assert v["decision"] == "not_enough_evidence"
    assert "nothing was compared" in v["next"] and "too close to what" not in v["next"]


def test_a_long_value_is_cut_and_a_stopped_read_keeps_its_reason():
    rows_ = [{"id": f"c{i}", "scores": {"ok": "x" * 5000}} for i in range(3)]
    assert len(experiments.compare(rows_, rows_, scorer="ok")["next"]) < 300
    v = experiments.compare(rows_, rows_, scorer="ok", stopped="the export was cut short")
    assert "nothing_scored" not in v and v["stopped"] == "the export was cut short"
