"""`margin-referee check --source datadog`: the verdict on two Datadog offline experiments.

The fixtures are shaped like Datadog's own SDKs (read 2026-12-02): the Python ``ddtrace`` result
of ``experiment.run()`` (``rows`` with ``idx``, ``input``, ``output``, ``expected_output``,
``evaluations[name]["value"]``, ``error["message"]``) and the Node ``dd-trace`` ``ExperimentResult``
(``rows`` and ``runs[].rows`` with ``index``, ``expectedOutput``, ``isError``, ``errorMessage``,
``evaluations[name]`` and ``evaluationErrors``).
"""
import json

from margin_referee import cli, datadog_experiment as dd

N = 120


def py_row(i, value, scorer="exact_match", **extra):
    r = {"idx": i, "input": {"q": f"q{i}"}, "output": "a", "expected_output": f"e{i}",
         "evaluations": {scorer: {"value": value, "error": None}},
         "error": {"message": None, "type": None}}
    r.update(extra)
    return r


def py_result(values, **extra):
    return {"rows": [py_row(i, v, **extra) for i, v in enumerate(values)]}


def node_row(i, value, scorer="exact_match"):
    return {"index": i, "input": {"q": f"q{i}"}, "output": "a", "expectedOutput": f"e{i}",
            "isError": False, "errorMessage": None, "evaluations": {scorer: value},
            "evaluationErrors": {}}


def check(b, c, **kw):
    return dd.compare(dd.parse(json.dumps(b)), dd.parse(json.dumps(c)), scorer="exact_match",
                      **kw)


BASE = py_result([True] * N)


def test_rows_pair_by_input_and_expected_output_never_by_index():
    cand = py_result([True] * N)
    cand["rows"].reverse()  # the same records in another order: every idx now points elsewhere
    for i, r in enumerate(cand["rows"]):
        r["idx"] = i
    v = check(BASE, cand)
    assert v["cases"] == N and v["lost"] == 0 and v["unanswered"] == 0
    assert v["cost"] == "not_recorded" and not v["promoted"]  # Datadog rows carry no price


def test_a_different_dataset_does_not_pair_on_matching_indexes():
    other = py_result([True] * N)
    for r in other["rows"]:
        r["expected_output"] += "-other"
    v = check(BASE, other)
    assert v["cases"] == 0 and v["unanswered"] == 2 * N


def test_a_task_error_an_evaluator_error_and_a_label_are_unanswered_never_a_fail():
    cand = py_result([True] * N)
    cand["rows"][0]["error"]["message"] = "rate limited"
    cand["rows"][1]["evaluations"]["exact_match"]["error"] = {"message": "boom"}
    cand["rows"][2]["evaluations"]["exact_match"]["value"] = "partially correct"
    del cand["rows"][3]["evaluations"]["exact_match"]
    v = check(BASE, cand)
    assert v["unanswered"] == 4 and v["lost"] == 0
    assert {r["reason"] for r in v["unanswered_reasons"]} == {
        "the task errored", "the 'exact_match' evaluator errored",
        "the 'exact_match' value is not a number or true/false",
        "the row has no 'exact_match' evaluation"}


def test_a_real_loss_reads_do_not_ship():
    cand = py_result([False] * 12 + [True] * (N - 12))
    v = check(BASE, cand)
    assert v["lost"] == 12 and v["decision"] == "do_not_ship"


def test_node_runs_are_repeats_and_the_rows_alias_is_not_counted_twice():
    rows = [node_row(i, True) for i in range(N)]
    run2 = [node_row(i, True) for i in range(N)]
    run2[5]["evaluations"]["exact_match"] = False
    node = {"experimentId": "e", "rows": rows, "runs": [{"runId": "1", "rows": rows},
                                                         {"runId": "2", "rows": run2}]}
    parsed = dd.parse(json.dumps(node))
    assert len(parsed) == 2 * N
    _, _, counts = dd.cases(parsed, "exact_match", 1.0)
    assert counts["cases"] == N and counts["repeated"] == N
    v = check(BASE, node)
    assert v["lost"] == 1  # a case passes only if every run passed


def test_the_cli_reads_two_saved_results(tmp_path, capsys):
    b, c = tmp_path / "base.json", tmp_path / "cand.json"
    b.write_text(json.dumps(BASE))
    c.write_text(json.dumps(py_result([True] * N)))
    code = cli.main(["check", str(b), str(c), "--source", "datadog", "--scorer", "exact_match"])
    out = json.loads(capsys.readouterr().out)
    assert out["source"] == "datadog" and out["cases"] == N and code in (0, 2)
