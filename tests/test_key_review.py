"""``audit``'s key review: models that agree with each other against the key. Never a verdict."""
import json

from margin_referee import audit, cli


def _rows(case, answers):
    return [{"id": case, "model": m, "answer": a, "passed": False} for m, a in answers]


def test_two_models_giving_one_answer_is_named_and_changes_no_exit_code(tmp_path, capsys):
    cases = tmp_path / "cases.jsonl"
    cases.write_text("\n".join(json.dumps({"id": f"c{i}", "input": f"question {i} " * 3,
                                           "expected": "yes"}) for i in range(150)))
    res = tmp_path / "out.jsonl"
    rows = _rows("c1", [("a", '{"x": 1, "y": 2}'), ("a", '{"y":2,"x":1}'),
                        ("b", '{"x": 1, "y": 2}')])
    rows += [{"id": "c1", "model": "c", "answer": "right", "passed": True},
             {"id": "c2", "model": "c", "answer": "other", "passed": True}]
    res.write_text("\n".join(map(json.dumps, rows)))
    assert cli.main(["audit", str(cases), "--results", str(res)]) == 0
    out = capsys.readouterr()
    assert json.loads(out.out)["key_review"] == [
        {"case": "c1", "same_answer": 3, "failing": 3, "models": ["a", "b"]}]
    assert "review the key. c1 (3 of 3 failing trials, 2 models)" in out.err
    assert '"x"' not in out.out + out.err  # ids and counts only


def test_quiet_on_varied_answers_one_model_and_too_few_fails():
    varied = _rows("v", [("a", "red"), ("b", "green"), ("a", "blue"), ("b", "red")])
    one = _rows("o", [("a", "red")] * 5 + [("b", "green")])
    few = _rows("f", [("a", "red"), ("b", "red")])
    assert audit.key_review(varied + one + few) == []
    assert audit.key_review([{"id": "n", "model": "a", "passed": False}]) is None


def test_tool_calls_compare_without_their_ids():
    rows = [{"id": "t", "model": m, "answer": "", "passed": False, "tool_calls": [
        {"id": i, "function": {"name": "refund", "arguments": '{"n": 1}'}}]}
        for i, m in (("1", "a"), ("2", "b"), ("3", "b"))]
    rows += [{"id": "u", "model": "a", "answer": a, "passed": True} for a in ("x", "y")]
    assert [k["case"] for k in audit.key_review(rows)] == ["t"]


def test_yes_or_no_answers_are_not_measured():
    """With two possible answers every wrong one is the same, so agreement says nothing."""
    rows = _rows("c", [("a", "no"), ("b", "no"), ("b", "no")])
    rows += [{"id": "d", "model": "a", "answer": "yes", "passed": True}]
    assert audit.key_review(rows) is None
