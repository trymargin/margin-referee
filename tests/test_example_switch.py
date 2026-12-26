"""The switch example the README shows: the total goes up and one kind of question gets worse."""
import json
import pathlib

from margin_referee import cli

HERE = pathlib.Path(__file__).parents[1]
SIDES = ("today", "cheaper")


def _check(capsys, folder):
    code = cli.main(["check", "--scorer", "correct", *(str(folder / f"{s}.jsonl") for s in SIDES)])
    out, err = capsys.readouterr()
    return code, json.loads(out), err


def test_the_total_goes_up_and_allergy_gets_worse(capsys):
    code, v, err = _check(capsys, HERE / "examples" / "switch")
    assert (v["baseline_passed"], v["candidate_passed"], v["cases"]) == (106, 107, 120)
    assert code == 1 and v["cost"] == "cheaper"
    said = "GOT WORSE: it is proven worse than the bar allows in allergy (10 lost, 1 fixed of 30)"
    assert said in err and said in (HERE / "README.md").read_text()


def test_without_the_kinds_it_does_not_say_yes_either(capsys, tmp_path):
    for s in SIDES:
        rows = map(json.loads, (HERE / "examples" / "switch" / f"{s}.jsonl").read_text().splitlines())
        (tmp_path / f"{s}.jsonl").write_text("\n".join(json.dumps({**r, "metadata": {}}) for r in rows))
    code, v, err = _check(capsys, tmp_path)
    assert code == 2 and v["answer"] == "too close to call" and "Kinds: the cases are not split" in err
