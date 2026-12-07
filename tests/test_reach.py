"""reach: every "how many cases would it take" question, from counts (release-gate step 7)."""
import math
import random

import pytest

from margin_referee import cases, stats
from margin_referee.decide import Evidence, decide


def test_a_perfect_result_holds_exactly_from_the_floor_the_preflight_uses():
    """The preflight refuses below ``gate_floor``; this pins that it is reach's own answer."""
    for k in (1, 2, 3, 4):
        floor = stats.gate_floor(k)
        assert stats.reach(1, 1, candidates=k).floor == floor
        for u in range(1, 260):
            assert stats.reach(u, u, candidates=k).holds == (u >= floor), (k, u)
            assert (cases.size_refusal(u, floor) == "") == (u >= floor)


def test_reach_says_what_the_verdict_says_on_the_same_counts():
    rng = random.Random(7)
    for _ in range(400):
        n = rng.choice([40, 95, 100, 150, 400])
        lost, won = rng.randint(0, 12), rng.randint(0, 8)
        k = rng.choice([1, 1, 2, 4])
        pairs = [(f"c{i}", 0.0 if lost <= i < lost + won else 1.0, 0.0 if i < lost else 1.0)
                 for i in range(n)]
        v = decide(Evidence(pairs=pairs, cost={"baseline": 1.0, "candidate": 0.5},
                            candidates_tried=k))
        r = stats.reach(n, n - won, lost, won, candidates=k)
        assert r.holds == (v["quality"] == "holds"), (n, lost, won, k)
        assert r.worse == (v["quality"] == "worse"), (n, lost, won, k)


def test_a_candidate_that_loses_too_often_settles_at_no_size():
    assert stats.reach(150, 140, 10, 0).settles_at is None
    # MAR-2315: 1 lost of 150 no longer holds under the exact bound; it needs a larger suite
    assert stats.reach(150, 150, 1, 0).settles_at > 150
    assert stats.reach(400, 400, 1, 0).settles_at == 400  # it holds now


def test_groups_count_for_the_preflight_and_for_futility():
    grouped = [cases.Case(f"c{i}", [], "equals", "yes", group=f"g{i // 10}") for i in range(300)]
    why = cases.size_refusal(300, stats.gate_floor(1), cases.units(grouped))
    assert why.startswith("300 gradable case(s) in 30 declared group(s) cannot prove")
    assert cases.size_refusal(300, stats.gate_floor(1)) == ""  # as 300 independent cases
    # 1,200 cases in 120 groups; 300 cases of 30 groups failed for good: 90 groups are left
    many = [cases.Case(f"c{i}", [], "equals", "yes", group=f"g{i // 10}") for i in range(1200)]
    dead = [(f"c{i}", "candidate", "HTTP 404 not found") for i in range(300)]
    stop = cases.stop_reason(dead, 400, 1200, 100, 8192, many)
    assert "at most 90 group(s) of cases can still be judged and the gate needs 100" in stop
    assert cases.stop_reason(dead, 400, 1200, 100, 8192) == ""  # 900 cases would be plenty


def _panel_clears(m, rates, k=1):
    """The whole-number panel of m cases at these rates, rounded against the candidate."""
    return stats.reach(m, math.floor(rates[0] * m + 1e-9), math.ceil(rates[1] * m - 1e-9),
                       math.floor(rates[2] * m + 1e-9), candidates=k).holds


def test_the_named_size_is_a_real_panel_that_clears_and_the_one_before_does_not():
    """Review of step 7: the size came from a bisection on fractional counts, and the
    whole-number panel at it failed the gate in 30 of 312 probes, by up to 19 cases. Over a
    seeded sweep, the panel at settles_at clears and the panel one case smaller does not."""
    rng = random.Random(2313)
    named = 0
    for _ in range(312):
        n = rng.choice([40, 60, 95, 120, 150, 200])
        bp = n - rng.randint(0, n // 8)
        lost, won = rng.randint(0, 6), rng.randint(0, 6)
        lost, won = min(lost, bp), min(won, n - bp)
        k = rng.choice([1, 1, 2, 3])
        r = stats.reach(n, bp, lost, won, candidates=k)
        if r.settles_at is None or r.holds:
            continue
        named += 1
        rates = (bp / n, lost / n, won / n)
        m = r.settles_at
        assert _panel_clears(m, rates, k), (n, bp, lost, won, k, m)
        assert not _panel_clears(m - 1, rates, k), (n, bp, lost, won, k, m)
    assert named > 100


def test_first_size_is_the_one_monotone_search():
    assert stats.first_size(lambda n: n >= 5, 1, 10) == 5
    assert stats.first_size(lambda n: n >= 5, 1) == 5           # doubling when unbounded
    assert stats.first_size(lambda n: n >= 5, 1, 4) is None     # not within the range: None
    assert stats.first_size(lambda n: n >= 5, 6, 3) is None
    assert stats.first_size(lambda n: n >= 77, 3) == 77


def _favourable(m, rates):
    """A whole-number panel of m cases at these rates, every count rounded in the candidate's
    favour: baseline passes and wins up, losses down."""
    return (math.ceil(rates[0] * m - 1e-9), math.floor(rates[1] * m + 1e-9),
            math.ceil(rates[2] * m - 1e-9))


def test_worse_at_names_a_whole_panel_that_is_really_a_loss():
    """``worse_at`` (the evidence plan's "cases to show worse"): the named size is a real
    whole-number panel that is a proven loss even rounded in the candidate's favour, no smaller
    size from where the exact rates turn is, and it is never set beside ``settles_at``."""
    assert stats.reach(200, 200, 8, 0).worse_at == 1100
    assert stats.reach(1000, 1000, 40, 0, candidates=3).worse_at == 1825
    assert stats.reach(200, 200, 30, 0).worse_at == 200  # proven worse already
    assert stats.reach(150, 150, 0, 0).worse_at is None
    rng = random.Random(11)
    for _ in range(150):
        n = rng.choice([60, 120, 250])
        lost, won, k = rng.randint(0, 20), rng.randint(0, 4), rng.choice([1, 3])
        r = stats.reach(n, n - won, lost, won, candidates=k)
        assert not (r.settles_at is not None and r.worse_at is not None)
        if r.worse_at is None or r.worse_at == n:
            continue
        rates, z = ((n - won) / n, lost / n, won / n), stats.family_z(k)

        def worse(m):
            pb = stats.bound_from_counts(m, *_favourable(m, rates), z=z)
            return pb.worse
        assert worse(r.worse_at), (n, lost, won, k, r.worse_at)


def test_the_floor_at_a_zero_bar_is_the_rule_of_three_not_a_crash():
    """At a bar of 0 the old search started at 0 cases, where there is no bound, and raised an
    AttributeError. Three all-agreeing cases is the honest answer: the rule-of-three floor."""
    assert stats.gate_floor(1, 0.0) == 3
    assert stats.bound_from_counts(3, 3, 0, 0, threshold=0.0, z=stats.family_z(1)).supported


def test_a_bar_outside_zero_to_one_is_refused_plainly():
    for bad in (-0.1, 1.0, 1.5):
        with pytest.raises(ValueError):
            stats.gate_floor(1, bad)
