"""Both halves of a verdict's bill: what the models cost, and what grading them cost.

Build list item 7 (2026-12-01, from Braintrust's cost docs): a team can spend more on the judge
than on the change it is testing, and that share is invisible in a report that counts only model
calls. The rule this file holds is the honesty one: a scorer that was not measured is reported as
not measured, never as $0.00, because only one of those is a claim about the world.
"""
import json
import pathlib

from margin_referee import receipt, scoring
from margin_referee.decide import Evidence, decide

SPEC = pathlib.Path(__file__).resolve().parents[1] / "spec" / "verdict-receipt-v1.schema.json"


def _clean(n=120, lost=0, won=0):
    return [(f"c{i}", 1.0 if i >= won else 0.0, 0.0 if i < lost else 1.0) for i in range(n)]


def test_a_code_check_grades_for_nothing_and_says_so():
    s = scoring.report(300, judged=0, application_spend_usd=1.234)
    assert s["sampling_rate"] == 0.0 and s["scorer_share"] == 0.0
    assert s["scorer_spend_usd"] == 0.0
    assert s["graded_by"] == {"code_check": 300, "model_judge": 0}
    assert "code check" in s["summary"] and "$0.00" in s["summary"]
    assert "$1.23" in s["summary"]


def test_an_unrecorded_model_spend_is_not_a_zero():
    """A code check is free, but the models' spend being absent is not the same fact."""
    s = scoring.report(300, judged=0)
    assert s["application_spend_usd"] is None and s["scorer_share"] is None
    assert "not recorded" in s["summary"] and "no share of the bill is claimed" in s["summary"]


def test_a_model_judge_carries_its_own_spend_and_sampling_rate():
    s = scoring.report(300, scored_by=scoring.MODEL_JUDGE,
                   application_spend_usd=1.00, scorer_spend_usd=0.50)
    assert s["sampling_rate"] == 1.0 and s["scorer_spend_usd"] == 0.5
    assert s["scorer_share"] == round(0.5 / 1.5, 6)
    assert s["graded_by"] == {"code_check": 0, "model_judge": 300}
    assert "sampling rate" in s["summary"]


def test_a_partly_judged_suite_reports_the_sampling_rate_it_actually_had():
    s = scoring.report(200, scored_by=scoring.MODEL_JUDGE, judged=50,
                   application_spend_usd=2.0, scorer_spend_usd=0.25)
    assert s["sampling_rate"] == 0.25
    assert s["graded_by"] == {"code_check": 150, "model_judge": 50}


def test_a_judge_with_no_recorded_spend_claims_no_share():
    s = scoring.report(300, scored_by=scoring.MODEL_JUDGE, application_spend_usd=1.00)
    assert s["scorer_spend_usd"] is None and s["scorer_share"] is None
    assert s["sampling_rate"] == 1.0
    assert "spend was not recorded" in s["summary"]
    assert "no share of the bill is claimed" in s["summary"]
    assert s["note"]  # tells the reader what would make the number exist


def test_a_judge_whose_count_is_unknown_does_not_invent_one():
    """A source that will not say what graded it is reported as unknown, not as free."""
    s = scoring.report(300, scored_by=scoring.UNKNOWN, application_spend_usd=1.00)
    assert s["graded_by"] == {"code_check": None, "model_judge": None}
    assert s["sampling_rate"] is None and s["scorer_spend_usd"] is None
    assert "does not record whether" in s["summary"]
    assert "no scoring share of the bill is claimed" in s["summary"]


def test_a_judged_source_never_reads_as_a_free_code_check():
    """The bug this exists for: a DeepEval run is scored by model metrics, so reporting it as
    "graded by a code check, $0.00" is a false claim about the world, not a rounding choice."""
    s = scoring.report(126, scored_by=scoring.MODEL_JUDGE)
    assert s["graded_by"]["code_check"] == 0
    assert s["sampling_rate"] == 1.0
    assert "model judge scored 126" in s["summary"]
    assert "$0.00" not in s["summary"]


def test_grading_that_costs_more_than_the_models_is_called_out():
    s = scoring.report(400, scored_by=scoring.MODEL_JUDGE,
                   application_spend_usd=0.20, scorer_spend_usd=0.80)
    assert "Grading cost more than the models did" in s["summary"]
    assert "$0.20" in s["summary"]


def test_judged_answers_cannot_exceed_graded_answers():
    s = scoring.report(10, scored_by=scoring.MODEL_JUDGE, judged=99,
                   application_spend_usd=1.0, scorer_spend_usd=0.1)
    assert s["graded_by"] == {"code_check": 0, "model_judge": 10}
    assert s["sampling_rate"] == 1.0


def test_a_replay_verdict_carries_the_scoring_block():
    v = decide(Evidence(pairs=_clean(), cost={"baseline": 0.01, "candidate": 0.002},
                        spend_usd=1.44))
    assert v["scoring"]["graded"] == 240  # both sides of 120 paired cases
    assert v["scoring"]["sampling_rate"] == 0.0
    assert v["scoring"]["application_spend_usd"] == 1.44


def test_a_declared_judge_is_reported_as_unmeasured_not_as_a_code_check():
    """A team that gives a judge's false-pass rate has a model judge in the loop; the referee
    does not know how many answers it scored, so it says so instead of reporting 0."""
    v = decide(Evidence(pairs=_clean(), cost={"baseline": 0.01, "candidate": 0.002},
                        judge_false_pass_rate=0.2))
    # every graded answer was judged; what the judge cost is the team's to supply
    assert v["scoring"]["graded_by"] == {"code_check": 0, "model_judge": 240}
    assert v["scoring"]["sampling_rate"] == 1.0
    assert v["scoring"]["scorer_spend_usd"] is None
    assert "spend was not recorded" in v["scoring"]["summary"]


def test_the_receipt_carries_both_halves_of_the_bill():
    v = decide(Evidence(pairs=_clean(), cost={"baseline": 0.01, "candidate": 0.002},
                        spend_usd=2.5))
    st = receipt.statement(v, baseline="a", candidate="b", issuer="self",
                           assurance_level="self-run", created_at="2026-12-01T00:00:00Z")
    sc = st["predicate"]["scoring"]
    assert sc["applicationSpendUsd"] == 2.5 and sc["scorerSpendUsd"] == 0.0
    assert sc["gradedBy"] == {"codeCheck": 240, "modelJudge": 0}
    assert sc["says"] == v["scoring"]["summary"]


def test_a_receipt_without_a_scoring_block_still_builds():
    """Receipts written before this field existed must keep reading."""
    st = receipt.statement({"decision": "ship", "cases": 120}, baseline="a", candidate="b",
                           issuer="self", assurance_level="self-run",
                           created_at="2026-12-01T00:00:00Z")
    assert "scoring" not in st["predicate"]


def test_the_scoring_block_satisfies_the_published_schema():
    """Two states, and the true invariant in each: once the schema documents `scoring` the block
    must carry every field it requires; until then the block must not break a consumer of the
    published schema, which is what the extra property being allowed means."""
    pred = json.loads(SPEC.read_text())["properties"]["predicate"]
    v = decide(Evidence(pairs=_clean(), cost={"baseline": 0.01, "candidate": 0.002},
                        spend_usd=2.5))
    sc = receipt.statement(v, baseline="a", candidate="b", issuer="self",
                           assurance_level="self-run",
                           created_at="2026-12-01T00:00:00Z")["predicate"]["scoring"]
    schema = (pred["properties"].get("scoring"))
    if schema is None:
        # not yet documented: a receipt carrying it must still pass the published requirements
        assert pred.get("additionalProperties") is not False
        assert set(pred["required"]) <= set(receipt.statement(
            v, baseline="a", candidate="b", issuer="self", assurance_level="self-run",
            created_at="2026-12-01T00:00:00Z")["predicate"])
        return
    assert set(schema["required"]) <= set(sc)
    assert isinstance(sc["graded"], int) and sc["graded"] >= 0
    assert 0 <= sc["samplingRate"] <= 1 and 0 <= sc["scorerShare"] <= 1


def test_a_judge_audit_does_not_claim_a_code_check_graded_it():
    """The graders a judge audit compares are the old and new judge, and the audit cannot tell
    whether either is a model, a rubric or a parser -- so it must not report a free code check."""
    from margin_referee import judge
    v = judge.audit({f"c{i}": (True, i % 7 != 0) for i in range(120)}, old="old", new="new",
                    kind="judge")
    assert v["scoring"]["graded_by"] == {"code_check": None, "model_judge": None}
    assert v["scoring"]["summary"].startswith("the source does not record whether")


def test_a_cost_the_export_gives_is_shown_and_not_called_unrecorded(tmp_path, capsys):
    """Both files gave a cost per case, the bill doubled, and the screen said the models' spend was not recorded
    (2026-12-27)."""
    import json
    from margin_referee import cli
    for name, cost, bad in (("a", 0.05, 0), ("b", 0.10, 100)):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(
            {"input": {"task": i}, "scores": {"ok": int(i >= bad)}, "metrics": {"estimated_cost": cost}}) + "\n" for i in range(200)))
    cli.main(["check", str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl"), "--scorer", "ok"])
    out = capsys.readouterr()
    assert "Cost per case: $0.05 -> $0.1 (+100%); per right answer: $0.05 -> $0.2" in out.err
    assert "spend was not recorded" not in out.err
    assert json.loads(out.out)["scoring"]["application_spend_usd"] == 30.0


def test_a_part_of_the_bill_is_not_signed_as_the_bill():
    """With an unanswered case the recorded costs cover only the compared ones."""
    from margin_referee.decide import Evidence, decide
    kw = dict(pairs=[(f"c{i}", 1.0, 1.0) for i in range(150)], cost={"baseline": 0.05, "candidate": 0.05})
    assert decide(Evidence(**kw))["scoring"]["application_spend_usd"] == 15.0
    s = decide(Evidence(**kw, unanswered=[("x", "candidate", "HTTP 500")]))["scoring"]
    assert s["application_spend_usd"] is None
    assert "spend is known only for the compared cases" in s["summary"] and "not recorded" not in s["summary"].split(";")[1]
    unknown = decide(Evidence(**kw, scored_by=scoring.UNKNOWN, unanswered=[("x", "candidate", "HTTP 500")]))["scoring"]["summary"]
    assert "spend is known only for the compared cases, so" in unknown and "either" not in unknown
    judged = decide(Evidence(**kw, judge_false_pass_rate=0.05, unanswered=[("x", "candidate", "HTTP 500")]))["scoring"]["summary"]
    assert "its spend was not recorded" in judged and "compared cases" not in judged
