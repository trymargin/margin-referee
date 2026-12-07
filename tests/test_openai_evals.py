"""`margin-referee check --source openai-evals`: two exported OpenAI Evals runs (MAR-2384).

Fixtures follow ``GET /v1/evals/{eval_id}/runs/{run_id}/output_items`` in OpenAI's API reference
(read 2026-12-05): a ``list`` of ``eval.run.output_item`` with ``status``, ``datasource_item``,
``results`` (``name``, ``type``, ``score``, ``passed``) and ``sample``.
"""
import json

import pytest

from margin_referee import cli
from margin_referee import openai_evals as oe

N = 120
CHECK = "String check-a2486074-d803-4445-b431-ad2262e85d47"


def item(i, passed, run="evalrun_b", rtype="string_check", error=None, status=None):
    return {"object": "eval.run.output_item", "id": f"outputitem_{run}_{i}", "run_id": run,
            "eval_id": "eval_1", "status": status or ("pass" if passed else "fail"),
            "datasource_item_id": i, "datasource_item": {"input": f"headline {i}",
                                                         "ground_truth": f"label {i}"},
            "results": [{"name": CHECK, "type": rtype, "score": 1.0 if passed else 0.0,
                         "passed": passed}],
            "sample": {"output": [{"role": "assistant", "content": f"label {i}"}],
                       "model": "gpt-4o-mini", "error": error,
                       "usage": {"prompt_tokens": 300, "completion_tokens": 2}}}


def page(rows):
    return {"object": "list", "data": rows, "first_id": rows[0]["id"] if rows else None,
            "last_id": rows[-1]["id"] if rows else None, "has_more": False}


BASE = page([item(i, True, run="evalrun_a") for i in range(N)])


def check(cand, scorer="status", **kw):
    return oe.compare(oe.parse(json.dumps(BASE)), oe.parse(json.dumps(cand)), scorer=scorer, **kw)


def test_items_pair_by_their_data_not_their_row_number():
    rows = [item(i, True) for i in range(N)]
    for r in rows:
        r["datasource_item_id"] = 999 - r["datasource_item_id"]   # ids differ, content does not
    v = check(page(list(reversed(rows))))
    assert v["cases"] == N and v["lost"] == 0 and v["unanswered"] == 0
    assert v["cost"] == "not_recorded" and v["source"] == "openai-evals"


def test_a_criterion_is_found_by_the_name_openai_shows_without_its_id_suffix():
    v = check(page([item(i, i >= 15) for i in range(N)]), scorer="String check")
    assert v["lost"] == 15 and v["decision"] == "do_not_ship"


def test_errors_odd_statuses_and_missing_results_are_unanswered_never_guessed():
    rows = [item(i, True) for i in range(N)]
    rows[0] = item(0, True, error={"code": "rate_limit", "message": "x"})
    rows[1] = item(1, True, status="error")
    v = check(page(rows))
    assert v["unanswered"] == 2 and v["lost"] == 0
    assert {r["reason"] for r in v["unanswered_reasons"]} == {
        "the sample errored", "the item's status is 'error'"}
    v = check(page([item(i, True) for i in range(N)]), scorer="No such grader")
    assert v["cases"] == 0


def test_a_model_graded_run_asks_for_its_judge_numbers_before_it_can_ship():
    cand = page([item(i, True, rtype="label_model") for i in range(N)])
    v = check(cand)
    assert v["judge"]["graded_by"] == "model judge" and v["decision"] == "not_enough_evidence"
    assert "judge" not in check(page([item(i, True) for i in range(N)]))   # code check: no block


def test_one_file_is_one_run_and_other_json_is_refused():
    with pytest.raises(ValueError, match="one file is one run"):
        oe.parse(json.dumps(page([item(0, True, run="r1"), item(1, True, run="r2")])))
    with pytest.raises(ValueError, match="not OpenAI Evals output items"):
        oe.parse(json.dumps({"hello": 1}))
    lines = "\n".join(json.dumps(i) for i in BASE["data"])
    assert len(oe.parse(lines)) == N


def test_the_cli_reads_two_saved_runs(tmp_path, capsys):
    b, c = tmp_path / "before.json", tmp_path / "after.json"
    b.write_text(json.dumps(BASE))
    c.write_text(json.dumps(page([item(i, True) for i in range(N)])))
    code = cli.main(["check", str(b), str(c), "--source", "openai-evals", "--scorer", "status"])
    out = json.loads(capsys.readouterr().out)
    assert out["source"] == "openai-evals" and out["cases"] == N and code == 0
