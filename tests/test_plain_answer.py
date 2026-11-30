"""The verdict a person reads first: the site's three answers, the counts and the losses."""
import json

from margin_referee import cli


def _files(tmp_path, flips):
    for name, flip in (("a", set()), ("b", flips)):
        (tmp_path / f"{name}.jsonl").write_text("".join(
            json.dumps({"input": {"task": f"t{i}"}, "scores": {"correct": 0 if i in flip else 1}})
            + "\n" for i in range(150)))
    return str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl")


def test_check_prints_the_answer_in_the_sites_words(tmp_path, capsys):
    a, b = _files(tmp_path, {3, 7})
    cli.main(["check", a, b, "--scorer", "correct"])
    out, err = capsys.readouterr()
    assert json.loads(out)["answer"] == "too close to call"
    line = err.strip().splitlines()[-1]
    assert line.startswith("TOO CLOSE TO CALL: ")
    assert "Passed 150 -> 148 of 150; 2 lost, 0 fixed" in line and "t3" in line
    assert "spent" not in line  # check calls no model


def test_every_decision_has_a_plain_answer():
    for d in ("ship", "ship_if_worth_the_cost", "do_not_ship", "not_enough_evidence"):
        assert d in cli.ANSWER
    assert cli._plain({"decision": "do_not_ship", "why": "x"}).startswith("GOT WORSE: x")
