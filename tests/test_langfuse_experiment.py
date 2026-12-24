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


def test_a_label_that_reads_like_a_number_is_still_unanswered():
    """A CATEGORICAL score of "yes" or "1" is a label; which label passes is the team's call,
    so it never reads as a pass (MAR-2377 follow-up)."""
    cand = page([True] * N)
    cand["data"][0]["scores"] = [{"name": "correct", "dataType": "CATEGORICAL", "value": "yes"}]
    cand["data"][1]["scores"] = [{"name": "correct", "dataType": "TEXT", "value": "1"}]
    v = check(BASE, cand)
    assert v["unanswered"] == 2 and v["lost"] == 0


def test_each_worse_case_links_to_its_trace_when_the_project_is_given(tmp_path, capsys):
    """MAR-2354: the items carry a trace id but no project id, so the address comes from the
    person. A repeated case opens on the run that failed, not on one that passed."""
    cand = page([False] * 3 + [True] * (N - 3))
    cand["data"].insert(0, item(0, True, traceId="passed-run"))
    cand["data"].insert(1, item(0, True, traceId="errored-run", level="ERROR"))
    cand["data"][2]["traceId"] = "a/b c"
    url = "https://eu.cloud.langfuse.com/project/clkp_1-x"
    v = check(BASE, cand, project=url + "/datasets/d1?peek=2")
    assert set(v["case_links"]) == set(v["worse_cases"]) and len(v["case_links"]) == 3
    assert sorted(v["case_links"].values()) == [
        f"{url}/traces/a%2Fb%20c", f"{url}/traces/t-skill-v2-1", f"{url}/traces/t-skill-v2-2"]
    assert "case_links" not in check(BASE, cand)             # nothing is guessed
    assert "case_links" not in check(BASE, page([True] * N), project=url)
    b, c = tmp_path / "b.json", tmp_path / "c.json"
    b.write_text(json.dumps(BASE))
    c.write_text(json.dumps(cand))
    cli.main(["check", str(b), str(c), "--source", "langfuse", "--scorer", "correct",
              "--langfuse-project", url])
    assert f"{url}/traces/t-skill-v2-1" in capsys.readouterr().out


@pytest.mark.parametrize("bad", ["cloud.langfuse.com/project/x", "https://cloud.langfuse.com",
                                 "javascript:alert(1)//project/x",
                                 "https://a@evil.example/project/x", "https://h/project/"])
def test_an_address_that_is_not_a_langfuse_project_is_refused(bad):
    with pytest.raises(ValueError, match="not a Langfuse project address"):
        check(BASE, BASE, project=bad)


def test_segments_groups_and_critical_cases_come_from_the_dataset_items_metadata():
    """2026-12-22: `--critical healthy` on a Langfuse export always read "healthy has 0 cases"."""
    def side(values, name):
        p = page(values, name=name)
        for n, r in enumerate(p["data"]):
            r["experimentItemMetadata"] = {"segment": "healthy" if n < 200 else "problem"}
        return p
    # 20 more problems caught, 15 false alarms on 200 healthy cases
    base = side([True] * 200 + [False] * 40 + [True] * 160, "old")
    cand = side([False] * 15 + [True] * 185 + [False] * 20 + [True] * 180, "new")
    v = check(base, cand, critical=("healthy",))
    assert v["decision"] == "do_not_ship" and "worse than the bar allows in healthy" in v["why"]
    assert check(base, base, critical=("healthy",))["quality"] == "holds"
    # the item's own metadata is read when the dataset item says nothing; groups cluster the bound
    for r in base["data"]:
        r["experimentItemMetadata"] = None
        r["metadata"] = {"group": r["input"]["task"][:2]}
    assert "groups" in check(base, base)["basis"]
    base["data"][0]["metadata"]["critical"] = True
    assert lf._labels(base["data"], lf._critical) == {lf.key(base["data"][0]): True}
    assert lf._labels(page([True])["data"], lf._critical) == {}


def test_a_critical_flag_langfuse_returned_as_the_string_true_still_vetoes_the_ship():
    """2026-12-24, on a real self-hosted Langfuse v4: an item created with ``"critical": True`` came
    back from /api/public/experiment-items as ``"critical": "true"``, and a candidate that newly
    failed a critical case was judged as if nothing were critical."""
    def side(values, name, flag):
        p = page(values, name=name)
        p["data"][0]["experimentItemMetadata"] = {"critical": flag}
        return p
    # 400 cases: the candidate newly fails case 0 and fixes 30 others, so it ships on the score
    base = [True] + [False] * 30 + [True] * 369
    cand = [False] + [True] * 399
    assert check(side(base, "old", "false"), side(cand, "new", "false"))["decision"] == "ship"
    v = check(side(base, "old", "true"), side(cand, "new", "true"))
    assert v["decision"] == "do_not_ship" and v["critical_cases"]["newly_failed"] == 1
    for flag, want in (("true", True), (True, True), ("false", None), ("yes", None), ("True", None)):
        one = side([True], "x", flag)["data"]
        assert lf._labels(one, lf._critical).get(lf.key(one[0])) is want


def test_an_object_input_langfuse_returned_as_a_json_string_pairs_and_prints_as_the_object():
    """2026-12-24, on a real self-hosted Langfuse v4: ``input`` came back as the string
    ``'{"message": "..."}'``, and every lost case printed as double-escaped JSON."""
    as_text = page([True] * N, name="old")
    for r in as_text["data"]:
        r["input"] = json.dumps(r["input"])
    v = check(as_text, page([True] * N, name="new"))
    assert v["cases"] == N and v["unanswered"] == 0 and v["lost"] == 0
    assert lf.key(as_text["data"][0]) == lf.key(page([True], name="new")["data"][0])
    assert "\\\"" not in lf.key(as_text["data"][0])
    # a plain string, or one that only looks like JSON, is read as written
    assert lf.key({"input": "42", "expectedOutput": "7"}) == 'input:["42", "7"]'
    assert lf.key({"input": "{not json", "expectedOutput": None}) == 'input:["{not json", null]'
    deep = "[" * 200000
    assert lf.key({"input": deep, "expectedOutput": None}) == "input:" + json.dumps([deep, None])
