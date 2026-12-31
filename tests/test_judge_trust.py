"""MAR-2383: a verdict says how much its judge is trusted, and survives a change of judge."""
import json

import pytest

from margin_referee import cli
from margin_referee import decide as d

N = 120


def item(i, a, b, name):
    return {"experimentName": name, "level": "DEFAULT", "input": {"task": f"t{i}"},
            "expectedOutput": f"e{i}", "output": "done",
            "scores": [{"name": "judge_a", "dataType": "BOOLEAN", "value": a},
                       {"name": "judge_b", "dataType": "BOOLEAN", "value": b}]}


def write(tmp_path, name, rows):
    p = tmp_path / f"{name}.json"
    p.write_text(json.dumps({"data": rows, "meta": {}}))
    return str(p)


def run(tmp_path, capsys, cand, *extra):
    b = write(tmp_path, "base", [item(i, True, True, "base") for i in range(N)])
    c = write(tmp_path, "cand", cand)
    code = cli.main(["check", b, c, "--source", "langfuse", "--scorer", "judge_a", *extra])
    return code, json.loads(capsys.readouterr().out)


def test_a_ship_the_second_judge_does_not_repeat_is_withheld(tmp_path, capsys):
    # judge_a passes everything; judge_b fails 20 of the candidate's outputs
    cand = [item(i, True, i >= 20, "cand") for i in range(N)]
    code, v = run(tmp_path, capsys, cand, "--second-scorer", "judge_b")
    sj = v["second_judge"]
    assert sj["decision"] == "do_not_ship" and not sj["same_decision"]
    assert sj["flipped"] == {"baseline": 0, "candidate": 20}
    assert v["decision"] == "not_enough_evidence" and v["quality"] == "depends_on_the_judge"
    assert sj["on_first_judge_alone"]["decision"] == "ship" and code != 0


def test_two_judges_that_agree_leave_the_verdict_alone(tmp_path, capsys):
    cand = [item(i, True, True, "cand") for i in range(N)]
    _, v = run(tmp_path, capsys, cand, "--second-scorer", "judge_b")
    assert v["second_judge"]["same_decision"] and v["second_judge"]["flipped"]["candidate"] == 0
    assert v["decision"] == "ship"


def test_the_same_scorer_twice_is_refused(tmp_path, capsys):
    with pytest.raises(SystemExit, match="different score"):
        run(tmp_path, capsys, [item(i, True, True, "cand") for i in range(N)],
            "--second-scorer", "judge_a")


def test_a_code_check_verdict_carries_no_judge_block():
    v = d.decide(d.Evidence(pairs=[(str(i), 1.0, 1.0) for i in range(N)]))
    assert "judge" not in v


def test_trust_needs_both_rates_at_the_bar_and_new_numbers_can_lift_it():
    ev = d.Evidence(pairs=[(str(i), 1.0, 1.0) for i in range(N)], scored_by="model_judge")
    v = d.decide(ev)
    assert v["decision"] == "not_enough_evidence" and not v["judge"]["trusted"]
    v = d.apply_judge(v, d.judge_terms(model_judge=True, tpr=0.9, tnr=0.9))
    assert v["decision"] == "ship" and v["judge"]["trusted"]          # restored, then trusted
    v = d.apply_judge(v, d.judge_terms(model_judge=True, tpr=0.9, tnr=0.79))
    assert v["decision"] == "not_enough_evidence" and "TNR 79%" in v["judge"]["why"]
    assert d.judge_terms(model_judge=True, false_pass_rate=0.1)["tpr"] == pytest.approx(0.9)


def oe_item(i, j1, j2, run):
    return {"object": "eval.run.output_item", "id": f"o{run}{i}", "run_id": run, "status": "pass",
            "datasource_item": {"input": f"q{i}"},
            "results": [{"name": "j1", "type": "label_model", "passed": j1},
                        {"name": "j2", "type": "label_model", "passed": j2}],
            "sample": {"output": [{"role": "assistant", "content": "a"}], "error": None}}


def test_measured_judge_numbers_cannot_lift_a_ship_the_second_judge_contradicts(tmp_path, capsys):
    """Review 2026-12-05: the TPR/TNR lift ran after the second-judge check and restored ship."""
    b, c = tmp_path / "b.json", tmp_path / "c.json"
    b.write_text(json.dumps({"data": [oe_item(i, True, True, "rb") for i in range(N)]}))
    c.write_text(json.dumps({"data": [oe_item(i, True, i >= 30, "rc") for i in range(N)]}))
    cli.main(["check", str(b), str(c), "--source", "openai-evals", "--scorer", "j1",
              "--second-scorer", "j2", "--judge-tpr", "0.9", "--judge-tnr", "0.9"])
    v = json.loads(capsys.readouterr().out)
    assert v["second_judge"]["decision"] == "do_not_ship"
    assert v["decision"] == "not_enough_evidence" and v["quality"] == "depends_on_the_judge"


def test_a_trusted_judge_and_an_agreeing_second_judge_ship(tmp_path, capsys):
    b, c = tmp_path / "b.json", tmp_path / "c.json"
    b.write_text(json.dumps({"data": [oe_item(i, True, True, "rb") for i in range(N)]}))
    c.write_text(json.dumps({"data": [oe_item(i, True, True, "rc") for i in range(N)]}))
    cli.main(["check", str(b), str(c), "--source", "openai-evals", "--scorer", "j1",
              "--second-scorer", "j2", "--judge-tpr", "0.9", "--judge-tnr", "0.9"])
    v = json.loads(capsys.readouterr().out)
    assert v["decision"] == "ship" and v["second_judge"]["same_decision"] and "next" not in v
    # the plan line is written before the judge is found trusted: it must not deny the yes
    said = v["plan"]["summary"]
    assert "enough to show it holds" in said and "not a yes" not in said and "missing" not in said
