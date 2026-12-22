"""`check --source benchrouter`: the referee's bar on results a BenchRouter route already stored."""
import json
import os

import pytest

from margin_referee import benchrouter_eval as br
from margin_referee import cli


def _export(model, outcomes, critical=(), errors=()):
    """The shape `benchrouter evals model <route> <model> --json` prints (CLI 0.4.5 render.mjs)."""
    rows = [{"case_id": f"c{i}", "outcome": "pass" if ok else "fail",
             "critical": f"c{i}" in critical,
             "result": {"error": "provider 500"} if f"c{i}" in errors else {"score": float(ok)}}
            for i, ok in enumerate(outcomes)]
    return {"route_key": "support/triage", "model": model, "label": "x",
            "detail": {"result": {"pass_count": sum(outcomes), "cases": len(outcomes),
                                  "actual_cost_usd": 0.01},
                       "latest_eval": {"model_run_id": f"run-{model}", "status": "complete",
                                       "quality_metric": "pass_rate", "results": rows}}}


def _write(tmp_path, name, doc):
    p = tmp_path / name
    p.write_text(json.dumps(doc))
    return str(p)


def test_a_switch_benchrouter_would_make_on_twenty_cases_is_too_close_to_call(tmp_path):
    # 16/20 -> 18/20: "matches or beats" in BenchRouter's rule, 2 points of noise in ours
    base = _export("a/old", [i % 5 != 0 for i in range(20)])
    cand = _export("b/new", [i % 10 != 0 for i in range(20)])
    v = br.compare(br.parse(json.dumps(base)), br.parse(json.dumps(cand)), scorer="outcome")
    assert v["decision"] == "not_enough_evidence"
    assert v["models"] == {"baseline": "a/old", "candidate": "b/new"}
    rc = cli.main(["check", _write(tmp_path, "b.json", base), _write(tmp_path, "c.json", cand),
                   "--source", "benchrouter", "--scorer", "outcome"])
    assert rc == 2


def test_a_real_loss_on_enough_cases_is_got_worse(tmp_path):
    base = _export("a", [True] * 200)
    cand = _export("b", [i % 4 != 0 for i in range(200)])          # loses 50 of 200
    v = br.compare(br.parse(json.dumps(base)), br.parse(json.dumps(cand)), scorer="outcome")
    assert v["decision"] == "do_not_ship"


def test_errored_cases_are_unanswered_not_failed():
    side = br.parse(json.dumps(_export("a", [True, True, False], errors=("c2",))))
    out, why, _ = br.cases(side, "outcome", 1.0)
    assert set(out) == {"c0", "c1"} and "c2" in why


def test_critical_rows_become_critical_cases():
    base = _export("a", [True] * 150, critical=("c3",))
    cand = _export("b", [i != 3 for i in range(150)], critical=("c3",))
    v = br.compare(br.parse(json.dumps(base)), br.parse(json.dumps(cand)), scorer="outcome")
    assert v["decision"] == "do_not_ship"


def test_score_scorer_reads_result_score_against_the_threshold():
    side = br.parse(json.dumps(_export("a", [True, False])))
    out, _, _ = br.cases(side, "score", 0.5)
    assert out == {"c0": (1.0, None), "c1": (0.0, None)}


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        br.parse(json.dumps({"detail": {"latest_eval": {"results": []}}}))
    with pytest.raises(ValueError):
        br.compare({"rows": [{"case_id": "x", "outcome": "pass"}]},
                   {"rows": [{"case_id": "x", "outcome": "pass"}]}, scorer="accuracy")


def _real():
    """What CLI 0.4.5 printed on 2026-12-22 for 100 made-up refund cases, trimmed to the fields read."""
    with open(os.path.join(os.path.dirname(__file__), "benchrouter_real.json")) as f:
        d = json.load(f)
    return br.parse(json.dumps(d["base"])), br.parse(json.dumps(d["cand"]))


def test_a_real_export_reads_its_wrong_answers_as_wrong_and_its_costs():
    base, cand = _real()
    assert "assertion_failure" in {r["outcome"] for r in base["rows"]}
    v = br.compare(base, cand, scorer="outcome")
    assert (v["cases"], v["unanswered"]) == (100, 0)
    assert (v["baseline_passed"], v["candidate_passed"], v["won"], v["lost"]) == (73, 100, 27, 0)
    assert (v["quality"], v["cost"]) == ("holds", "cheaper")
    assert v["baseline_cost_per_case"] == pytest.approx(0.000202, abs=1e-5)


def test_two_versions_of_a_case_are_not_compared():
    base, cand = _real()
    cand["rows"][5]["case_version"] = "sha256:other"
    with pytest.raises(ValueError, match="changed between"):
        br.compare(base, cand, scorer="outcome")
    base, cand = _real()                                     # two versions inside one export
    base["rows"].append({**base["rows"][5], "case_version": "sha256:other"})
    with pytest.raises(ValueError, match="changed between"):
        br.compare(base, cand, scorer="outcome")


def test_an_outcome_label_alone_still_reads():
    side = {"rows": [{"case_id": "a", "outcome": "assertion_failure"}, {"case_id": "b", "outcome": "?"}]}
    out, why, _ = br.cases(side, "outcome", 1.0)
    assert out == {"a": (0.0, None)} and set(why) == {"b"}
