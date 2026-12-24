"""MAR-2442: two runs that asked different questions under the same case ids are not a pair.
Before this, a dataset edited between two runs could read "holds up"."""
import json

import pytest

from margin_referee import (benchrouter_eval, cli, deepeval_run, experiments, inspect_log,
                            langsmith, mlflow_eval, rules)

N = 120
WHY = experiments.QUESTION_CHANGED


def bt(side, q, a=lambda i: str(i), **extra):
    return [{"span_id": f"{side}{i}", "root_span_id": f"{side}{i}", "origin": {"id": f"r{i}"},
             "input": q(i), "expected": a(i), "output": a(i), "scores": {"s": 1},
             "metrics": {"estimated_cost": 0.01 if side == "b" else 0.001}, **extra}
            for i in range(N)]


def inspect(side, q, a=lambda i: str(i)):
    return {"status": "success", "eval": {"model": side}, "samples": [
        {"id": i, "epoch": 1, "input": q(i), "target": a(i), "scores": {"s": {"value": "C"}}}
        for i in range(N)]}


def mlflow(side, q, a=None):
    return [{"s/value": "yes", "request": q(i), "response": "x", "tags":
             {mlflow_eval.REQUEST_ID: f"r{i}"}} for i in range(N)]


def deepeval(side, q, a=lambda i: str(i)):
    # one input repeats, so the cases pair by name
    return [{"name": f"t{i}", "input": q(i if i else 1), "expectedOutput": a(i),
             "metricsData": [{"name": "s", "success": True, "score": 1.0}]} for i in range(N)]


def ls(side, q, a=None):
    runs = [{"id": f"{side}{i}", "reference_example_id": f"e{i}", "status": "success",
             "is_root": True, "inputs": {"q": q(i)}} for i in range(N)]
    return {"runs": runs, "examples": [],
            "feedback": [{"run_id": r["id"], "key": "s", "score": 1} for r in runs]}


def pf(side, q, a=lambda i: str(i)):
    return json.dumps({"results": {"results": [
        {"testIdx": i, "vars": {"q": q(i)}, "success": True, "provider": {"id": side},
         "testCase": {"vars": {"q": q(i)}, "assert": [{"type": "equals", "value": a(i)}]}}
        for i in range(N)]}})


SOURCES = {
    "braintrust": (bt, lambda b, c: experiments.compare(b, c, scorer="s")),
    "inspect": (inspect, lambda b, c: inspect_log.compare(b, c, scorer="s")),
    "mlflow": (mlflow, lambda b, c: mlflow_eval.compare(b, c, scorer="s")),
    "deepeval": (deepeval, lambda b, c: deepeval_run.compare(b, c, scorer="s")),
    "langsmith": (ls, lambda b, c: langsmith.compare(b, c, key="s")),
    "promptfoo": (pf, experiments.promptfoo_compare),
}


def ask(i):
    return f"What is {i}+{i}?"


@pytest.mark.parametrize("source", SOURCES)
def test_different_questions_under_the_same_ids_are_never_a_pair(source):
    side, compare = SOURCES[source]
    same = compare(side("b", ask), side("c", ask))
    # every DeepEval metric is a model judge, which cannot carry a pass until it is measured
    assert same["quality"] == ("judge_not_trusted" if source == "deepeval" else "holds")
    assert same["cases"] == N
    assert same["questions"] == {"on_both_sides": N, "compared": N, "changed": 0}
    v = compare(side("b", ask), side("c", lambda i: f"What is {i}*3?"))
    assert v["decision"] == "not_enough_evidence" and v["cases"] == 0
    assert v["questions"]["changed"] == N and WHY in v["why"]


@pytest.mark.parametrize("source", ["braintrust", "inspect", "deepeval", "promptfoo"])
def test_one_edited_answer_key_leaves_that_case_out_and_holds_the_change_back(source):
    side, compare = SOURCES[source]
    v = compare(side("b", ask), side("c", ask, lambda i: "new key" if i == 7 else str(i)))
    assert v["cases"] == N - 1 and v["unanswered"] == 1
    assert v["decision"] == "not_enough_evidence" and WHY in v["why"]


def test_a_chat_messages_own_id_is_not_a_changed_question():
    def chat(run):
        return lambda i: [{"id": f"{run}-{i}", "role": "user", "content": ask(i)}]
    v = inspect_log.compare(inspect("b", chat("run1")), inspect("c", chat("run2")), scorer="s")
    assert v["quality"] == "holds" and v["questions"]["changed"] == 0


def test_an_input_recorded_on_one_side_only_is_not_called_changed_and_the_cli_says_so(
        tmp_path, capsys):
    for name, rows in (("b", bt("b", ask)), ("c", bt("c", ask))):
        for r in rows:
            if name == "c":
                r.pop("input")
        (tmp_path / name).write_text(json.dumps(rows))
    code = cli.main(["check", str(tmp_path / "b"), str(tmp_path / "c"), "--scorer", "s"])
    out = capsys.readouterr()
    v = json.loads(out.out)
    assert code == 0 and v["questions"] == {"on_both_sides": N, "compared": 0, "changed": 0}
    assert f"{N} of {N} paired cases carry no question" in out.err


def test_a_changed_question_cannot_break_a_release_rule():
    """The rule breaks on the candidate's answers, but to other questions: held back, not failed."""
    r = rules.load([{"type": "refusal", "phrases": ["cannot help"]}])
    refused = bt("c", ask, lambda i: "I cannot help")
    for e in refused:
        e["expected"] = str(e["origin"]["id"][1:])
    assert experiments.compare(bt("b", ask), refused, scorer="s", rules=r)["decision"] \
        == "do_not_ship"
    v = experiments.compare(bt("b", ask), bt("c", lambda i: "other", lambda i: "I cannot help"),
                            scorer="s", rules=r)
    assert v["decision"] == "not_enough_evidence"
    one = [refused[0] | {"input": "other"}, *bt("c", ask)[1:]]
    v = experiments.compare(bt("b", ask), one, scorer="s", rules=r)
    assert v["decision"] == "not_enough_evidence" and v["cases"] == N - 1


def test_a_connected_langsmith_read_leaves_out_examples_edited_between_the_runs():
    b, c = ls("b", ask), ls("c", ask)
    for d, at in ((b, "2026-12-01T00:00:00"), (c, "2026-12-10T00:00:00Z")):
        for r in d["runs"]:
            r.pop("inputs")
        d["experiment"] = {"start_time": at}
        d["examples"] = [{"id": f"e{i}", "modified_at": "2026-12-05T00:00:00+00:00" if i < 4
                          else "2026-11-01T00:00:00+00:00"} for i in range(N)]
    v = langsmith.compare(b, c, key="s")
    assert v["questions"]["edited_since_the_earlier_run"] == 4
    assert v["cases"] == N - 4 and v["unanswered"] == 4
    assert v["decision"] == "not_enough_evidence" and "edited between the runs" in v["why"]


@pytest.mark.parametrize("gone", ["asserts", "expected"])
def test_an_expected_answer_dropped_on_one_side_is_a_change(gone):
    if gone == "asserts":  # a promptfoo test with no assert passes by default
        doc = json.loads(pf("c", ask))
        for r in doc["results"]["results"]:
            r["testCase"]["assert"] = []
        v = experiments.promptfoo_compare(pf("b", ask), json.dumps(doc))
    else:
        v = experiments.compare(bt("b", ask), bt("c", ask, lambda i: None), scorer="s")
    assert v["decision"] == "not_enough_evidence" and v["questions"]["changed"] == N
    assert v["why"].startswith("no case can be compared")


def test_only_a_chat_messages_id_is_left_out_of_the_question():
    def ticket(run):
        return lambda i: {"id": f"{run}-{i}", "role": "customer", "content": "refund"}
    v = experiments.compare(bt("b", ticket("x")), bt("c", ticket("y")), scorer="s")
    assert v["questions"]["changed"] == N

    def fresh(run):
        return lambda i: [{"type": "human", "id": f"{run}{i}", "content": ask(i)},
                          {"type": "braintrust_attachment", "filename": f"{i}.pdf",
                           "content_type": "application/pdf", "key": f"{run}{i}"}]
    v = experiments.compare(bt("b", fresh("x")), bt("c", fresh("y")), scorer="s")
    assert v["quality"] == "holds" and v["questions"]["changed"] == 0


@pytest.mark.parametrize("where", ["assessment", "column"])
def test_mlflow_expected_answers_are_read_where_mlflow_puts_them(where):
    def rows(a):
        return [{**r, **({"assessments": [{"assessment_name": "expected_response",
                                           "expectation": {"value": f"{a}{i}"}}]}
                         if where == "assessment" else {"ground_truth": f"{a}{i}"})}
                for i, r in enumerate(mlflow("b", ask))]
    v = mlflow_eval.compare(rows("x"), rows("x"), scorer="s")
    assert v["quality"] == "holds" and v["questions"]["changed"] == 0
    v = mlflow_eval.compare(rows("x"), rows("y"), scorer="s")
    assert v["questions"]["changed"] == N and v["decision"] == "not_enough_evidence"


def test_mlflow_compares_the_live_expectation_not_one_it_overrode():
    """MLflow keeps a superseded expectation in the trace with ``valid`` false."""
    def rows(old):
        return [{**r, "assessments": [
            {"assessment_name": "expected_response", "expectation": {"value": f"x{i}"}},
            {"assessment_name": "expected_response", "valid": False,
             "expectation": {"value": f"{old}{i}"}}]} for i, r in enumerate(mlflow("b", ask))]
    v = mlflow_eval.compare(rows("stale"), rows("older"), scorer="s")
    assert v["quality"] == "holds" and v["questions"]["changed"] == 0


def test_mlflow_reads_every_live_expectation_under_one_name():
    def rows(first):
        return [{**r, "assessments": [
            {"assessment_name": "expected_response", "expectation": {"value": f"{first}{i}"}},
            {"assessment_name": "expected_response", "expectation": {"value": "C"}}]}
            for i, r in enumerate(mlflow("b", ask))]
    assert mlflow_eval.compare(rows("A"), rows("A"), scorer="s")["questions"]["changed"] == 0
    flipped = [{**r, "assessments": r["assessments"][::-1]} for r in rows("A")]
    assert mlflow_eval.compare(rows("A"), flipped, scorer="s")["questions"]["changed"] == 0
    v = mlflow_eval.compare(rows("A"), rows("B"), scorer="s")
    assert v["questions"]["changed"] == N and v["decision"] == "not_enough_evidence"


def test_langsmith_reference_answers_are_compared_when_both_exports_have_them():
    def side(name, a):
        return {**ls(name, ask), "examples": [{"id": f"e{i}", "outputs": {"a": f"{a}{i}"}}
                                              for i in range(N)]}
    assert langsmith.compare(side("b", "x"), side("c", "x"), key="s")["quality"] == "holds"
    assert langsmith.compare(side("b", "x"), ls("c", ask), key="s")["quality"] == "holds"
    v = langsmith.compare(side("b", "x"), side("c", "y"), key="s")
    assert v["questions"]["changed"] == N and v["decision"] == "not_enough_evidence"


def test_benchrouter_rows_with_no_case_version_are_counted_as_not_compared():
    rows = [{"case_id": f"c{i}", "outcome": "pass"} for i in range(N)]
    v = benchrouter_eval.compare({"rows": rows}, {"rows": rows}, scorer="outcome")
    assert v["questions"] == {"on_both_sides": N, "compared": 0, "changed": 0}


def test_an_mlflow_list_expectation_is_read_from_its_serialized_value():
    """mlflow-tracing writes a list or an object as ``serialized_value`` (reviewer, 2026-12-23)."""
    def rows(fact):
        return [{**r, "assessments": [{"assessment_name": "expected_facts", "expectation": {
            "serialized_value": {"serialization_format": "JSON_FORMAT",
                                 "value": json.dumps([fact])}}}]} for r in mlflow("b", ask)]
    assert mlflow_eval.compare(rows("Paris"), rows("Paris"), scorer="s")["quality"] == "holds"
    v = mlflow_eval.compare(rows("Paris"), rows("London"), scorer="s")
    assert v["questions"]["changed"] == N and v["decision"] == "not_enough_evidence"


def test_inspect_choices_are_part_of_the_question():
    def side(name, options):
        log = inspect(name, ask)
        for s in log["samples"]:
            s["choices"] = options
        return log
    v = inspect_log.compare(side("b", ["1", "2"]), side("c", ["2", "1"]), scorer="s")
    assert v["questions"]["changed"] == N


def test_what_inspect_and_mlflow_write_anew_on_a_run_is_not_a_changed_question():
    """Both found by the cloud run that fixed MAR-2442 separately (2026-12-23)."""
    def chat(run):
        return lambda i: [{"id": f"{run}{i}", "role": "user", "source": run, "metadata": {"r": run},
                           "content": [{"type": "text", "text": ask(i)}]}]
    v = inspect_log.compare(inspect("b", chat("r1")), inspect("c", chat("r2")), scorer="s")
    assert v["quality"] == "holds" and v["questions"]["changed"] == 0
    v = inspect_log.compare(inspect("b", chat("r1")), inspect("c", lambda i: [
        {"role": "user", "content": [{"type": "text", "text": "other"}]}]), scorer="s")
    assert v["questions"]["changed"] == N

    def rows(*old):
        said = [{"assessment_name": "a", "expectation": {"value": x}, "valid": False} for x in old]
        return [{**r, "assessments": [{"assessment_name": "a", "expectation": {"value": "now"}},
                                      *said]} for r in mlflow("b", ask)]
    v = mlflow_eval.compare(rows(), rows("replaced"), scorer="s")
    assert v["quality"] == "holds" and v["questions"]["changed"] == 0


def test_a_changed_tool_error_is_a_changed_question():
    """Inspect sends a tool message's error to the model in place of its content."""
    def told(what):
        return lambda i: [{"role": "user", "content": ask(i)},
                          {"role": "tool", "content": "", "tool_call_id": "t",
                           "error": {"type": "unknown", "message": what}}]
    v = inspect_log.compare(inspect("b", told("account closed")),
                            inspect("c", told("rate limited")), scorer="s")
    assert v["decision"] != "ship" and v["questions"]["changed"] == N
