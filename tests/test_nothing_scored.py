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
    (lambda i: {"ok": 85}, "a number from 0 to 1"),
    (lambda i: {"pass": True}, "The rows have pass. Name one of them"),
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


@pytest.mark.parametrize("one, none", [(True, False), (1, 0)])
def test_a_score_on_the_row_itself_is_the_same_as_one_inside_scores(tmp_path, capsys, one, none):
    """Our own page shows rows like {"id": "case-1", "pass": true}; `check` read no score in them."""
    flat = [rows(120, lambda i, b=b: {"ok": none if i < b else one}) for b in (0, 47)]
    held = [rows(120, lambda i, b=b: {"scores": {"ok": none if i < b else one}}) for b in (0, 47)]
    got, want = run(tmp_path, capsys, *flat), run(tmp_path, capsys, *held)
    assert got[0] == want[0] == 1 and got[1] == want[1]


def test_the_score_inside_scores_wins_and_an_empty_one_stays_empty():
    both = {"id": "c1", "ok": 1, "scores": {"ok": 0}}
    assert experiments._score(both, "ok") == 0.0
    assert experiments._score({**both, "scores": {"ok": None}}, "ok") is None
    assert experiments._score({**both, "scores": {"other": 1}}, "ok") == 1.0


def test_noise_reads_a_named_score_on_the_row(tmp_path, capsys):
    for n in "ab":
        (tmp_path / f"{n}.jsonl").write_text(rows(120, lambda i: {"right": i > 5}))
    assert cli.main(["noise", str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl"), "--scorer", "right"]) == 0


def test_noise_without_a_result_says_so_and_does_not_ask_for_a_second_run(tmp_path, capsys):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    for make, says in ((lambda i: {"right": True}, "it could be right"), (lambda i: {"output": "x"}, '"pass": true')):
        for f in (a, b):
            f.write_text(rows(120, make))
        with pytest.raises(SystemExit) as e:
            cli.main(["noise", str(a), str(b)])
        said = str(e.value.code) + capsys.readouterr().err
        assert says in said and "second run" not in said


def test_a_named_field_never_overrides_the_rows_own_pass():
    from margin_referee import checkup
    assert checkup._score({"pass": True, "right": 0}, "right", 1.0) == (True, "")
    assert checkup._score({"pass": True, "right": "n/a"}, "right", 1.0) == (True, "")
    assert checkup._score({"right": 0}, "right", 1.0) == (False, "")
    assert checkup._score({"right": 1, "scores": {"other": 0}}, "right", 1.0) == (None, "no 'right' score")


def test_noise_tells_an_empty_side_from_an_unread_one_and_suggests_only_results(tmp_path):
    f = tmp_path / "a.jsonl"
    f.write_text(rows(120, lambda i: {"side": "baseline", "pass": True}))
    with pytest.raises(SystemExit, match="has no rows for --side candidate"):
        cli.main(["noise", str(f), str(f), "--side", "candidate"])
    f.write_text(rows(120, lambda i: {"cost": 0.1, "latency": 0.2, "temperature": 0, "x" * 480: 1}))
    with pytest.raises(SystemExit) as e:
        cli.main(["noise", str(f), str(f)])
    said = str(e.value)
    assert said.endswith("it could be " + "x" * 40)
