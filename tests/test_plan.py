"""The evidence planner: every verdict says how many cases (and repeats) would settle the gap it
saw, estimated under stated assumptions, read from ``stats.reach`` and never a second search."""
from __future__ import annotations

import pytest

from margin_referee import cases as cases_mod
from margin_referee import replay, stats
from margin_referee.decide import Evidence, decide

CHEAP = {"baseline": 0.01, "candidate": 0.002}


def _pairs(n, lost=0, won=0, both_fail=0):
    out = []
    for i in range(n):
        b = 0.0 if lost <= i < lost + won or i >= n - both_fail else 1.0
        c = 0.0 if i < lost or i >= n - both_fail else 1.0
        out.append((f"c{i}", b, c))
    return out


KINDS = {
    "ship": dict(pairs=_pairs(120), cost=CHEAP),
    "ship_if_worth_the_cost": dict(pairs=_pairs(120), cost={"baseline": 0.001,
                                                            "candidate": 0.01}),
    "do_not_ship": dict(pairs=_pairs(200, lost=30), cost=CHEAP),
    "not_enough_evidence": dict(pairs=_pairs(95), cost=CHEAP),
    "refused_before_spend": dict(pairs=[], refused="30 cases are too few"),
}


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_every_decision_kind_carries_a_plan(kind):
    v = decide(Evidence(**KINDS[kind]))
    assert v["decision"] == kind
    p = v["plan"]
    assert p["estimate"] is True and p["summary"].startswith("estimated under stated assumptions")
    a = p["assumptions"]
    assert a["confidence"] == "95%, one-sided" and "97%" in a["bar"]
    assert a["candidates_tried"] == 1 and a["family_correction"] == "none: one candidate tried"
    for word in ("will settle", "guarantee", "power"):
        assert word not in p["summary"]


@pytest.mark.parametrize("n, lost, won, k", [(95, 0, 0, 1), (120, 2, 0, 1), (300, 6, 1, 1),
                                              (200, 30, 0, 1), (150, 0, 0, 4), (120, 3, 3, 2)])
def test_the_plan_is_reach_on_the_verdicts_counts(n, lost, won, k):
    pairs = _pairs(n, lost, won)
    v = decide(Evidence(pairs=pairs, cost=CHEAP, candidates_tried=k))
    r = stats.reach(n, sum(b for _, b, _ in pairs), lost, won, candidates=k, limit=2000)
    assert (v["plan"]["cases_to_hold"], v["plan"]["cases_to_show_worse"]) == \
        (r.settles_at, r.worse_at)
    assert v["plan"]["assumptions"]["z"] == round(stats.family_z(k), 3)
    assert v["plan"]["assumptions"]["cases_needed_at_least"] == stats.gate_floor(k)


def test_known_answers():
    v = decide(Evidence(pairs=_pairs(95), cost=CHEAP))
    assert v["plan"]["cases_to_hold"] == 100
    assert "about 100 cases at the observed rates would show it holds" in v["plan"]["summary"]
    v = decide(Evidence(pairs=_pairs(200, lost=30), cost=CHEAP))
    assert v["plan"]["cases_to_show_worse"] == 200 and "already show it is worse" in \
        v["plan"]["summary"]
    v = decide(Evidence(pairs=_pairs(150), cost=CHEAP, candidates_tried=4))
    fam = v["plan"]["assumptions"]["family_correction"]
    assert fam.startswith("Bonferroni over 4 candidates") and "becomes 163" in fam


def test_a_gap_at_the_bar_is_said_to_be_unresolvable():
    # the candidate loses 3% of a perfect baseline's cases: the shortfall sits on the bar
    v = decide(Evidence(pairs=_pairs(200, lost=6), cost=CHEAP))
    p = v["plan"]
    assert p["cases_to_hold"] is None and p["cases_to_show_worse"] is None
    assert "no suite up to 2000 cases settles it" in p["summary"]
    assert "too close to what the bar allows" in p["summary"]


def test_with_repeats_the_plan_names_repeats():
    pairs = _pairs(120)
    runs = {cid: {"baseline": [1.0, 1.0], "candidate": [1.0, 0.0 if i < 10 else 1.0]}
            for i, (cid, _, _) in enumerate(pairs)}
    v = decide(Evidence(pairs=pairs, cost=CHEAP, runs=runs))
    rep = v["plan"]["repeats"]
    assert rep["needed"] == cases_mod.runs_needed(0.0, rep["flip_rates"]["candidate"],
                                                  120)["repeats"]
    assert "run(s) per case" in v["plan"]["summary"]
    assert "repeats_note" in decide(Evidence(pairs=pairs, cost=CHEAP))["plan"]


def test_a_refused_run_still_plans_from_the_floor():
    v = decide(Evidence(pairs=[], refused="30 cases are too few", candidates_tried=3))
    assert v["plan"]["cases_now"] == 0 and "at least 147 cases" in v["plan"]["summary"]
    res = replay.Result()
    assert "plan" in replay.verdict(res)


def _repeats(flip):
    return {f"c{i}": {"baseline": [1.0, 1.0], "candidate": [1.0, 0.0] if i < flip else [1.0, 1.0]}
            for i in range(95)}


def test_settle_names_cases_and_compares_the_gap_to_run_noise():
    v = decide(Evidence(**KINDS["not_enough_evidence"], runs=_repeats(10)))
    s = v["settle"]
    assert s["cases_now"] == 95 and s["cases_to_hold"] == v["plan"]["cases_to_hold"]
    g = s["gap_vs_noise"]
    # ten cases lost one of their two runs: 5.26 points over every run, though no whole case is lost
    assert g["gap_points"] == 5.26 and g["gap_smaller_than_noise"] is True
    assert g["flip_rates"]["candidate"] > 0
    assert "settle" not in decide(Evidence(**KINDS["ship"]))
    assert "gap_vs_noise" not in decide(Evidence(**KINDS["not_enough_evidence"]))["settle"]


def test_capped_candidate_answers_are_named_and_the_decision_is_unchanged():
    cut = [("u1", "candidate", "cut off by the output limit"),
           ("u2", "candidate", "cut off by the output limit")]
    other = ("u3", "baseline", "TimeoutError: slow")
    v0 = decide(Evidence(**KINDS["do_not_ship"]))
    v1 = decide(Evidence(**KINDS["do_not_ship"], unanswered=cut))
    assert v1["capped_failures"] == ["u1", "u2"] and v0["capped_failures"] == []
    assert v1["decision"] == v0["decision"]
    assert "all 2 unanswered case(s) hit the output limit" in v1["why"]
    v2 = decide(Evidence(**KINDS["do_not_ship"], unanswered=[*cut, other]))
    assert "2 of 3 unanswered" in v2["why"]
