"""Rerun variance in the bound: variation from re-running a side is added to the case-to-case
variance and, unlike it, does not shrink as cases are added (Messing, 2026-11-28)."""
import json

import pytest

from margin_referee import cli, receipt, stats
from margin_referee.decide import Evidence, decide


def _ev(n, b_flips, c_flips, with_runs=True):
    """``n`` cases; in run j the first ``flips[j]`` cases fail. The verdict's score is strict
    (pass^k), exactly as ``replay`` builds it, so the pairs do not depend on ``with_runs``."""
    runs, pairs = {}, []
    for i in range(n):
        b = [0.0 if i < f else 1.0 for f in b_flips]
        c = [0.0 if i < f else 1.0 for f in c_flips]
        runs[f"c{i}"] = {"baseline": b, "candidate": c}
        pairs.append((f"c{i}", min(b), min(c)))
    return Evidence(pairs=pairs, cost={"baseline": 0.01, "candidate": 0.002},
                    runs=runs if with_runs else {})


def test_a_single_run_is_the_case_only_bound_and_carries_no_field():
    v = decide(_ev(400, [8], [8]))
    assert "rerun_variance" not in v and v["decision"] == "ship"
    assert stats.rerun_variance({}, ["c0"]) is None


def test_two_identical_runs_give_the_same_bound_as_one():
    same = decide(_ev(400, [8, 8], [8, 8]))
    once = decide(_ev(400, [8, 8], [8, 8], with_runs=False))
    assert same["quality_gap"] == once["quality_gap"] and same["decision"] == once["decision"]
    assert same["rerun_variance"]["included"] and same["rerun_variance"]["sd_points"] == 0.0
    assert same["rerun_variance"]["runs_per_side"] == 2


def test_two_runs_that_differ_widen_the_bound_and_can_turn_holds_into_too_close():
    # the same strict pairs both ways: 12 cases fail on each side, none lost, none won
    one = decide(_ev(400, [4, 12], [4, 12], with_runs=False))
    two = decide(_ev(400, [4, 12], [4, 12]))
    assert one["decision"] == "ship"
    assert two["decision"] == "not_enough_evidence"
    # worst_case_points is the candidate's worst case: lower is a wider bound
    assert two["quality_gap"]["worst_case_points"] < one["quality_gap"]["worst_case_points"]
    assert two["quality_gap"]["worst_case_points"] < two["quality_gap"]["bar_allows_points"]
    assert two["rerun_variance"]["sd_points"] == pytest.approx(2.0)
    assert "re-run variance" in cli._plain(two) and "2 runs per side" in cli._plain(two)


def test_the_rerun_term_does_not_shrink_with_n():
    rv = 0.02 ** 2  # a 2-point sd of the gap from reruns
    floor = stats.EVIDENCE_Z * rv ** 0.5
    for n in (200, 2_000, 20_000):
        pb = stats.bound_from_counts(n, n, 0, 0, rerun_var=rv)
        assert pb.upper - pb.shortfall >= floor - 1e-12, n
    # and through the verdict: at 4,000 cases a 2-point drift between runs (80 cases flip) still
    # keeps a candidate that ties the baseline from shipping, where the case-only bound ships it
    big = decide(_ev(4000, [0, 80], [0, 80]))
    assert decide(_ev(4000, [0, 80], [0, 80], with_runs=False))["decision"] == "ship"
    assert big["decision"] == "not_enough_evidence"


def test_the_estimator_is_the_sum_of_the_sample_variances_of_each_side():
    runs = {"a": {"baseline": [1.0, 0.0, 1.0], "candidate": [1.0, 1.0, 1.0]},
            "b": {"baseline": [1.0, 1.0, 1.0], "candidate": [0.0, 1.0, 1.0]}}
    rr = stats.rerun_variance(runs, ["a", "b"])
    # baseline run rates 1, .5, 1 -> mean 5/6, s^2 = (1/36 + 1/9 + 1/36) / 2 = 1/12
    # candidate run rates .5, 1, 1 -> the same
    assert rr["k"] == 3 and rr["baseline"] == pytest.approx(1 / 12)
    assert rr["var"] == pytest.approx(1 / 6)


def test_the_receipt_says_which_case_applies_and_an_old_receipt_still_reads():
    kw = dict(baseline="a", candidate="b", issuer="self", assurance_level="self-run",
              created_at="2026-11-29T00:00:00+00:00")
    plain = receipt.statement(decide(_ev(400, [8], [8])), **kw)["predicate"]
    assert "rerunVariance" not in plain and plain["nonClaims"] == list(receipt.NON_CLAIMS) + [
        receipt.CASE_ONLY_NON_CLAIM]
    rep = receipt.statement(decide(_ev(400, [4, 12], [4, 12])), **kw)
    assert rep["predicate"]["rerunVariance"] == {"included": True, "runsPerSide": 2,
                                                 "sdPoints": 2.0}
    assert receipt.RERUN_NON_CLAIM in rep["predicate"]["nonClaims"]
    env = receipt.envelope(rep)
    assert receipt.decode(json.loads(json.dumps(env))) == rep
