"""`margin-referee check --source mlflow`: the verdict on two MLflow evaluation runs' rows.

The fixtures are shaped like ``mlflow`` 3.18.0's own output, per its source:

* ``mlflow.genai.evaluate`` ``result_df`` (``mlflow/genai/utils/trace_utils.py``,
  ``construct_eval_result_df``): ``trace_id``, ``<scorer>/value`` (``/rationale``,
  ``/error_message``), then ``request``, ``response``, ``state``, ``tags`` and ``assessments``
  (``Trace.to_pandas_dataframe_row``); an assessment is ``{"assessment_name", "feedback":
  {"value", "error"}}``. The eval request id is the tag ``mlflow.eval.requestId``
  (``mlflow/tracing/constant.py``).
* ``mlflow.evaluate``'s ``eval_results_table.json`` (``models/evaluation/default_evaluator.py``):
  pandas ``split`` JSON with ``<metric>/score`` columns.
"""
import json

from margin_referee import cli, mlflow_eval

N = 120


def row(i, value, scorer="correctness", **extra):
    r = {"trace_id": f"tr-{i}-{value}", f"{scorer}/value": value,
         "request": {"question": f"q{i}"}, "response": "a", "state": "OK",
         "tags": {mlflow_eval.REQUEST_ID: f"req-{i}"}, "assessments": []}
    r.update(extra)
    return r


def run(values, **extra):
    return [row(i, v, **extra) for i, v in enumerate(values)]


BASE = run(["yes"] * N)


def check(b, c, **kw):
    return mlflow_eval.compare(b, c, scorer="correctness", **kw)


def test_rows_pair_by_eval_request_id_and_cost_is_never_claimed():
    cand = run(["yes"] * N)
    cand.reverse()
    v = check(BASE, cand)
    assert v["cases"] == N and v["lost"] == 0 and v["quality"] == "holds"
    assert not v["promoted"] and v["cost"] == "not_recorded"  # MLflow rows carry no price


def test_rows_with_no_request_id_pair_by_inputs():
    strip = [dict(r, tags={}) for r in BASE]
    v = check(strip, list(reversed(strip)))
    assert v["cases"] == N and v["unanswered"] == 0


def test_an_unpaired_row_is_unanswered_and_a_row_with_no_key_is_counted():
    cand = run(["yes"] * N)[1:] + [{"correctness/value": "yes"}]
    v = check(BASE, cand)
    assert v["unanswered"] == 1 and v["counts"]["candidate"]["unkeyed"] == 1
    assert v["unanswered_reasons"][0]["reason"] == "not in export"


def test_a_missing_score_and_a_scorer_error_are_unanswered_never_a_fail():
    cand = run(["yes"] * N)
    cand[0]["correctness/value"] = None
    cand[1]["correctness/error_message"] = "judge timed out"
    cand[2]["state"] = "ERROR"
    cand[3]["correctness/value"] = "maybe"
    v = check(BASE, cand)
    assert v["unanswered"] == 4 and v["lost"] == 0 and v["quality"] != "holds"
    assert {r["reason"] for r in v["unanswered_reasons"]} == {
        "the row has no 'correctness' score", "the 'correctness' scorer errored",
        "the trace errored", "the 'correctness' score is not a number or yes/no"}


def test_assessments_are_read_when_there_is_no_value_column():
    def assessed(i, *vals):
        r = row(i, None)
        del r["correctness/value"]
        r["assessments"] = [{"assessment_name": "correctness", "feedback": {"value": v}}
                            for v in vals]
        return r
    cand = [assessed(i, True) for i in range(N)]
    cand[0] = assessed(0, True, False)  # two feedbacks of one name: both must pass
    v = check(BASE, cand)
    assert v["cases"] == N and v["lost"] == 1


def test_the_classic_eval_results_table_in_split_json_reads(tmp_path, capsys):
    def table(scores):
        return {"columns": ["inputs", "ground_truth", "outputs", "exact_match/score"],
                "data": [[f"q{i}", "a", "a", s] for i, s in enumerate(scores)]}
    (tmp_path / "b.json").write_text(json.dumps(table([1] * N)))
    (tmp_path / "c.json").write_text(json.dumps(table([0] * 20 + [1] * (N - 20))))
    rc = cli.main(["check", str(tmp_path / "b.json"), str(tmp_path / "c.json"),
                   "--source", "mlflow", "--scorer", "exact_match"])
    v = json.loads(capsys.readouterr().out)
    assert rc == 1 and v["lost"] == 20 and v["decision"] == "do_not_ship"
    assert v["source"] == "mlflow" and v["cases"] == N


def test_records_and_jsonl_exports_parse_alike(tmp_path):
    rec = json.dumps(BASE)
    jsonl = "\n".join(json.dumps(r) for r in BASE)
    assert mlflow_eval.parse(rec) == mlflow_eval.parse(jsonl) == BASE


def test_a_non_dict_assessment_is_skipped_not_a_crash():
    r = row(0, None)
    del r["correctness/value"]
    r["assessments"] = ["oops", None, {"assessment_name": "correctness", "feedback": {"value": True}}]
    assert mlflow_eval._outcome(r, "correctness", 0.5) == 1.0
