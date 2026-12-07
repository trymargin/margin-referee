"""MAR-2386: empty answers and a changed answer shape are caught even with no rules file."""
import json

from margin_referee import cli, rules

N = 120


def item(i, name, output):
    return {"experimentName": name, "level": "DEFAULT", "input": {"task": f"t{i}"},
            "expectedOutput": f"e{i}", "output": output,
            "scores": [{"name": "correct", "dataType": "BOOLEAN", "value": True}]}


def run(tmp_path, capsys, base_out, cand_out, *extra):
    paths = []
    for name, out in (("base", base_out), ("cand", cand_out)):
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps({"data": [item(i, name, out(i)) for i in range(N)], "meta": {}}))
        paths.append(str(p))
    cli.main(["check", *paths, "--source", "langfuse", "--scorer", "correct", *extra])
    return json.loads(capsys.readouterr().out)


def js(i):
    return json.dumps({"answer": f"a{i}", "sources": []})


def test_a_candidate_that_drops_a_json_key_is_vetoed_though_every_score_passes(tmp_path, capsys):
    v = run(tmp_path, capsys, js,
            lambda i: json.dumps({"answer": f"a{i}"}) if i < 7 else js(i))
    assert v["decision"] == "do_not_ship" and v["rules"]["default"] is True
    shape = next(r for r in v["rules"]["results"] if r["rule"] == "same_shape")
    assert shape["candidate_only"] == 7 and shape["baseline_broke"] == 0


def test_empty_answers_where_the_baseline_answered_are_vetoed(tmp_path, capsys):
    v = run(tmp_path, capsys, lambda i: f"answer {i}", lambda i: "" if i < 3 else f"answer {i}")
    assert v["decision"] == "do_not_ship" and "empty_output" in v["rules"]["vetoed_by"]


def test_a_text_baseline_sets_no_shape_to_keep(tmp_path, capsys):
    # the rule guards structure the baseline had; a plain-text baseline promised none
    v = run(tmp_path, capsys, lambda i: f"answer {i}", js)
    assert v["decision"] == "ship" and v["rules"]["vetoed_by"] == []
    v = run(tmp_path, capsys, lambda i: f"answer {i}", lambda i: f"reply {i}")
    assert v["decision"] == "ship"


def test_the_defaults_can_be_turned_off(tmp_path, capsys):
    v = run(tmp_path, capsys, lambda i: f"answer {i}", lambda i: "", "--no-default-rules")
    assert "rules" not in v and v["decision"] == "ship"


def test_shape_reads_tool_names_json_keys_and_text():
    calls = [{"function": {"name": "search", "arguments": "{}"}}]
    assert rules.shape_of("", calls) == "tools:search"
    assert rules.shape_of('{"b": 1, "a": 2}', []) == "json:object:a,b"
    assert rules.shape_of("[1]", []) == "json:array"
    assert rules.shape_of("hello", []) == "text"
