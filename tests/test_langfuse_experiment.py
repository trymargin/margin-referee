"""`margin-referee check --source langfuse`: the verdict on two Langfuse experiments.

Fixtures are shaped like ``GET /api/public/experiment-items?fields=core,io,scores`` in Langfuse's
published OpenAPI spec (read 2026-12-03): ``data`` items with ``experimentName``, ``traceId``,
``level``, ``input``, ``expectedOutput``, ``output`` and v3 ``scores`` (``name``, ``dataType``,
``value``), plus ``meta`` for the cursor.
"""
import json

import pytest

from margin_referee import cli, langfuse_experiment as lf

N = 120


def item(i, value, name="skill-v2", scorer="correct", dtype="BOOLEAN", **extra):
    r = {"id": f"{name}-{i}", "traceId": f"t-{name}-{i}", "level": "DEFAULT",
         "experimentName": name, "experimentItemId": f"{name}-{i}",
         "input": {"task": f"t{i}"}, "expectedOutput": f"e{i}", "output": "done",
         "scores": [{"name": scorer, "dataType": dtype, "value": value}]}
    r.update(extra)
    return r


def page(values, name="skill-v2", **kw):
    return {"data": [item(i, v, name=name, **kw) for i, v in enumerate(values)],
            "meta": {"cursor": None}}


BASE = page([True] * N, name="no-skill")


def check(b, c, **kw):
    return lf.compare(lf.parse(json.dumps(b)), lf.parse(json.dumps(c)), scorer="correct", **kw)


def test_items_pair_by_input_and_expected_output_never_by_item_id():
    cand = page([True] * N)
    cand["data"].reverse()
    v = check(BASE, cand)
    assert v["cases"] == N and v["lost"] == 0 and v["unanswered"] == 0
    assert v["cost"] == "not_recorded" and not v["promoted"]


def test_another_dataset_does_not_pair():
    other = page([True] * N)
    for r in other["data"]:
        r["expectedOutput"] += "-other"
    v = check(BASE, other)
    assert v["cases"] == 0 and v["unanswered"] == 2 * N


def test_an_error_a_missing_score_a_label_and_a_disagreement_are_unanswered():
    cand = page([True] * N)
    d = cand["data"]
    d[0]["level"] = "ERROR"
    d[1]["scores"] = []
    d[2]["scores"] = [{"name": "correct", "dataType": "CATEGORICAL", "value": "yes"}]
    d[3]["scores"].append({"name": "correct", "dataType": "NUMERIC", "value": 0.0})
    v = check(BASE, cand)
    assert v["unanswered"] == 4 and v["lost"] == 0
    assert {r["reason"] for r in v["unanswered_reasons"]} == {
        "the item errored", "the item has no 'correct' score",
        "the 'correct' score is a label, not a number or true/false",
        "the item's 'correct' scores disagree"}


def test_numeric_scores_pass_at_the_threshold_and_a_real_loss_reads_do_not_ship():
    base = page([1.0] * N, name="no-skill", dtype="NUMERIC")
    cand = page([0.4] * 12 + [0.9] * (N - 12), dtype="NUMERIC")
    v = check(base, cand, threshold=0.8)
    assert v["lost"] == 12 and v["decision"] == "do_not_ship"


def test_pages_lines_and_repeats():
    p1, p2 = page([True] * N), page([True] * N)
    p2["data"][5]["scores"][0]["value"] = False  # a second trial of the same task fails
    items = lf.parse(json.dumps([p1, p2]))
    _, _, counts = lf.cases(items, "correct", 1.0)
    assert counts["cases"] == N and counts["repeated"] == N
    lines = "\n".join(json.dumps(i) for i in p1["data"])
    assert len(lf.parse(lines)) == N
    v = lf.compare(lf.parse(json.dumps(BASE)), items, scorer="correct")
    assert v["lost"] == 1  # a case passes only if every trial passed


def test_one_file_is_one_experiment():
    mixed = {"data": BASE["data"] + page([True] * 2)["data"], "meta": {}}
    with pytest.raises(ValueError, match="one file is one experiment"):
        lf.parse(json.dumps(mixed))


def test_the_cli_reads_two_saved_experiments(tmp_path, capsys):
    b, c = tmp_path / "base.json", tmp_path / "cand.json"
    b.write_text(json.dumps(BASE))
    c.write_text(json.dumps(page([True] * N)))
    code = cli.main(["check", str(b), str(c), "--source", "langfuse", "--scorer", "correct"])
    out = json.loads(capsys.readouterr().out)
    assert out["source"] == "langfuse" and out["cases"] == N and code in (0, 2)
