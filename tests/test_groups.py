"""Clustered cases (MAR-2317): when cases come in declared groups, the bound is taken over groups.

Cases from one conversation, one document or one player are not independent: a change that breaks
one of them tends to break its neighbours. Counting them as independent overstates the evidence.
"""
import random

import pytest

from margin_referee import replay, stats

COST = {"baseline": 0.01, "candidate": 0.002}


def _panel(n_groups, size, losing_groups, losses_each):
    pairs, groups = [], []
    for g in range(n_groups):
        for i in range(size):
            lost = g < losing_groups and i < losses_each
            pairs.append((1.0, 0.0 if lost else 1.0))
            groups.append(f"g{g}")
    return pairs, groups


def test_singleton_groups_give_exactly_the_ungrouped_bound():
    rng = random.Random(7)
    for _ in range(200):
        n = rng.choice([5, 60, 100, 150, 352])
        pairs = [(float(rng.random() < 0.9), float(rng.random() < 0.88)) for _ in range(n)]
        k = rng.choice([1, 2, 4])
        z = stats.family_z(k)
        assert stats.paired_bound(pairs, z=z, groups=[f"c{i}" for i in range(n)]) == \
            stats.paired_bound(pairs, z=z)
        assert stats.paired_bound(pairs, z=z, groups=[None] * n) == stats.paired_bound(pairs, z=z)


def test_clustered_losses_turn_a_ship_into_not_enough_evidence():
    """Known answer: 2,000 cases in 200 groups of 10; the candidate loses 40, all in 4 groups.
    As 2,000 independent cases the bound is 2.60 points against the 3 the bar allows: ship. Over
    200 groups the four broken groups carry the variance: 3.67 points, not enough evidence."""
    pairs, groups = _panel(200, 10, 4, 10)
    flat = stats.paired_bound(pairs)
    grouped = stats.paired_bound(pairs, groups=groups)
    assert flat.supported and round(100 * flat.upper, 2) == 2.6 and flat.groups == 2000
    assert not grouped.supported and abs(grouped.upper - 0.0367) < 1e-9
    assert grouped.groups == 200 and grouped.paired == 2000 and grouped.baseline_only == 40
    ids = [(f"c{i}", b, c) for i, (b, c) in enumerate(pairs)]
    floor = stats.gate_floor(1)
    assert replay.decision_terms(flat, True, COST, 2000, floor, ids)["decision"] == "ship"
    assert replay.decision_terms(grouped, True, COST, 2000, floor, ids)["decision"] == \
        "not_enough_evidence"


def test_the_evidence_floors_count_groups_not_cases():
    """300 cases that never disagree prove parity as 300 cases, not as 30 groups of 10."""
    pairs, groups = _panel(30, 10, 0, 0)
    assert stats.paired_bound(pairs).supported
    grouped = stats.paired_bound(pairs, groups=groups)
    assert not grouped.supported and grouped.upper == 3 / 30


def test_wins_cannot_buy_past_the_trials_floor_with_too_few_groups():
    """80 groups of 2, the candidate wins one case in 10 of them: the interval clears, but 80
    groups are fewer than the 88 the bar needs, so it is not supported (as 160 cases it would
    be)."""
    pairs, groups = [], []
    for g in range(80):
        for i in range(2):
            win = g < 10 and i == 0
            pairs.append((0.0, 1.0) if win else (1.0, 1.0))
            groups.append(f"g{g}")
    flat, grouped = stats.paired_bound(pairs), stats.paired_bound(pairs, groups=groups)
    assert flat.supported and grouped.upper <= grouped.margin
    assert grouped.groups == 80 and not grouped.supported


def test_a_loss_and_a_win_in_one_group_cancel_in_that_group():
    """The variance is over group SUMS: a group where the change broke one case and fixed another
    contributes nothing, so 100 such groups among 2,000 leave only the 3/2000 floor."""
    pairs, groups = [], []
    for g in range(2000):
        mixed = g < 100
        pairs += [(1.0, 0.0) if mixed else (1.0, 1.0), (0.0, 1.0) if mixed else (1.0, 1.0)]
        groups += [f"g{g}", f"g{g}"]
    grouped = stats.paired_bound(pairs, groups=groups)
    assert grouped.baseline_only == grouped.candidate_only == 100
    assert grouped.upper == 3 / 2000


def test_a_case_file_declares_its_group_and_an_id_never_does():
    import json
    from margin_referee import cases
    rows = [{"id": "a", "input": "q", "expected": "yes", "group": "conv-1"},
            {"id": "b", "input": "q", "expected": "yes", "metadata": {"group": 7}},
            {"id": "conv-2#3", "input": "q", "expected": "yes"},
            {"id": "c", "input": "q", "check": "regex", "expected": "^y", "group": " g "},
            {"id": "d", "input": "q", "expected": {"x": "1", "y": "2"}, "group": True}]
    got = {c.id: c.group for c in cases.parse("\n".join(json.dumps(r) for r in rows)).cases}
    assert got == {"a": "conv-1", "b": "7", "conv-2#3": "", "c": "g", "d": ""}


def test_early_stopping_counts_groups_too():
    """10 losses in 100 cases stop the run as a proven loss when the cases are independent; when
    all 10 sit in one of 10 declared groups that is one bad group, not proof."""
    from margin_referee import cases
    pairs = [(f"c{i}", 1.0, 0.0 if i < 10 else 1.0) for i in range(100)]
    group_of = {f"c{i}": f"g{i // 10}" for i in range(100)}

    def flat(ps, family):
        return stats.bound_over(ps, z=stats.family_z(family))

    def grouped(ps, family):
        return stats.bound_over(ps, z=stats.family_z(family), group_of=group_of)
    assert cases.stop_early(pairs, 300, 1, flat) is not None
    assert cases.stop_early(pairs, 300, 1, grouped) is None


def test_the_verdict_says_what_its_bound_was_taken_over():
    pairs, groups = _panel(200, 10, 4, 10)
    ids = [(f"c{i}", b, c) for i, (b, c) in enumerate(pairs)]
    res = replay.Result(pairs=ids, cost={"baseline": 20.0, "candidate": 4.0})
    assert replay.verdict(res)["basis"] == "bound over 2000 cases"
    v = replay.verdict(res, group_of={cid: g for (cid, _, _), g in zip(ids, groups)})
    assert v["basis"] == "bound over 200 groups (2000 cases)"
    assert v["decision"] == "not_enough_evidence" and not v["promoted"]
    assert replay.verdict(res)["decision"] == "ship"


def test_a_segment_is_read_over_its_own_groups():
    """Segment A: 200 cases in 20 groups, 30 losses packed into 3 groups. As independent cases A
    is proven worse; as 20 groups it is not. Segment B is clean."""
    ids, group_of, seg_of = [], {}, {}
    for i in range(400):
        seg = "A" if i < 200 else "B"
        ids.append((f"c{i}", 1.0, 0.0 if i < 30 else 1.0))
        group_of[f"c{i}"], seg_of[f"c{i}"] = f"g{i // 10}", seg
    res = replay.Result(pairs=ids, cost={"baseline": 4.0, "candidate": 0.8})
    flat = {s["segment"]: s for s in replay.verdict(res, seg_of=seg_of)["segments"]}
    grouped_v = replay.verdict(res, seg_of=seg_of, group_of=group_of)
    grouped = {s["segment"]: s for s in grouped_v["segments"]}
    assert flat["A"]["worse"] and not grouped["A"]["worse"]
    assert not flat["B"]["worse"] and not grouped["B"]["worse"]


def test_holding_needs_enough_groups_not_enough_cases():
    """95 groups of 2 (190 cases), the candidate fixing one case in 10 groups: the bound holds
    over 95 groups, but 95 groups are under the 100 the gate needs, so it is not a ship."""
    ids, group_of = [], {}
    for i in range(190):
        g = i // 2
        win = g < 10 and i % 2 == 0
        ids.append((f"c{i}", 0.0 if win else 1.0, 1.0))
        group_of[f"c{i}"] = f"g{g}"
    res = replay.Result(pairs=ids, cost={"baseline": 1.9, "candidate": 0.38})
    pb = stats.bound_over(ids, group_of=group_of)
    assert pb.supported and pb.groups == 95
    v = replay.verdict(res, group_of=group_of)
    assert v["decision"] == "not_enough_evidence" and not v["promoted"]
    assert "95 groups of cases are too few to prove a switch: it needs about 100" in v["why"]
    assert replay.verdict(res)["decision"] == "ship"  # as 190 independent cases it would ship


def test_an_unanswered_case_does_not_hide_that_losses_came_in_groups():
    """200 cases in 8 groups of 25; the candidate loses both of 2 groups; one more case got no
    answer. Read as independent cases the loss survives the most favourable fill (worse); read as
    groups it does not, so the verdict stays unclear."""
    ids = [(f"c{i}", 1.0, 0.0 if i < 50 else 1.0) for i in range(200)]
    group_of = {f"c{i}": f"g{i // 25}" for i in range(200)}
    res = replay.Result(pairs=ids, unanswered=[("c200", "candidate", "HTTP 500")],
                        cost={"baseline": 2.0, "candidate": 0.4})
    assert replay.verdict(res)["quality"] == "worse"
    assert replay.verdict(res, group_of=group_of)["quality"] == "unclear"


def test_a_promptfoo_case_declares_its_group_in_metadata_only():
    import json
    from margin_referee import cases
    doc = {"results": {"results": [
        {"testCase": {"description": "a", "assert": [{"type": "equals", "value": "y"}],
                      "metadata": {"group": "thread-9"}, "vars": {"group": "not this"}},
         "prompt": {"raw": "q"}},
        {"testCase": {"description": "b", "assert": [{"type": "equals", "value": "y"}],
                      "vars": {"group": "a prompt variable"}}, "prompt": {"raw": "q"}}]}}
    got = {c.id: c.group for c in cases.parse(json.dumps(doc)).cases}
    assert got == {"a": "thread-9", "b": ""}


def _graded_panel():
    """500 tasks scored as a mean of three repeats. The candidate breaks 50 outright and gains one
    repeat on 80 others: 50 lost, 80 won by sign, but 3.0 points behind on a 0.833 baseline,
    beyond the 2.5 points the bar allows (MAR-2325)."""
    pairs = []
    for i in range(500):
        b = 1.0 if i < 250 else 2 / 3
        c = 0.0 if (i < 25 or 250 <= i < 275) else 1.0 if 275 <= i < 355 else b
        pairs.append((b, c))
    return pairs


def test_a_graded_score_is_bounded_on_its_real_gap_not_its_sign():
    pb = stats.paired_bound(_graded_panel())
    assert (pb.baseline_only, pb.candidate_only) == (50, 80)
    assert pb.shortfall == pytest.approx(15 / 500)  # the real gap, not (50 - 80) / 500
    assert pb.shortfall > pb.margin and not pb.supported


def test_binary_scores_are_unchanged_by_the_graded_path():
    pairs = [(1.0, 0.0)] * 7 + [(0.0, 1.0)] * 3 + [(1.0, 1.0)] * 190
    assert stats.paired_bound(pairs) == stats.bound_from_counts(200, 197, 7, 3)
    pb = stats.bound_from_counts(200, 197, 7, 3, exact=False)  # the normal reading on its own
    assert pb.shortfall == pytest.approx(4 / 200)
    assert pb.upper == pytest.approx(4 / 200 + (1.645 * 10 ** 0.5 + stats.CONTINUITY) / 200)


def test_the_continuity_correction_widens_the_bound_by_half_a_case_and_moves_no_floor():
    """MAR-2328: disagreements are whole cases, so half a case is added to the normal half-width.
    Without it a candidate exactly at the bar shipped 5.4-5.8% of the time against a 95% pass
    rate; with it 4.5-4.9%. The floors are set by the rule of three and must not move."""
    pb = stats.bound_from_counts(200, 190, 12, 0, exact=False)  # the normal reading on its own
    assert pb.upper == pytest.approx(12 / 200 + (1.645 * 12 ** 0.5 + 0.5) / 200)
    # the proven-worse side keeps the plain bound: the correction guards a ship, never hides a loss
    assert pb.lower == pytest.approx(12 / 200 - 1.645 * 12 ** 0.5 / 200)
    assert [stats.gate_floor(k) for k in (1, 2, 3, 4)] == [100, 125, 147, 163]
    assert [stats.smallest_suite(r) for r in (1.0, 0.95, 0.9, 0.8)] == [100, 105, 111, 125]


def test_the_exact_bound_decides_at_every_count():
    """MAR-2391 (owner, 2026-12-22): the exact reading used to stop at ten differing cases, and a
    candidate exactly at the bar that only lost cases shipped 8.3% of the time at 525 cases."""
    old = stats.bound_from_counts(525, 525, 10, 0, exact=False)
    now = stats.bound_from_counts(525, 525, 10, 0)
    assert old.supported and round(-100 * old.upper, 2) == -2.99
    assert not now.supported and round(-100 * now.upper, 2) == -3.21
    assert now.lower == old.lower  # the proven-worse side does not move
    # the size search skips the exact reading when the normal one already fails: same answer
    for n in range(100, 900, 25):
        for lost in range(0, 30, 3):
            want = stats.bound_from_counts(n, n, lost, 0).supported and n >= 100
            assert stats._clears(n, n, lost, 0, stats.EVIDENCE_Z, 100) == want, (n, lost)


def test_with_few_differing_cases_the_exact_bound_decides():
    """MAR-2315 (owner, 2026-12-02): at 1 lost of 150 the normal bound (-2.67) cleared a -3.0 bar
    on its 3/n floor while the exact Clopper-Pearson bound (-3.12) did not. The stricter decides."""
    pb = stats.bound_from_counts(150, 150, 1, 0)
    assert round(-pb.upper * 100, 2) == -3.12 and not pb.supported
    assert stats.bound_from_counts(400, 400, 1, 0).supported      # a larger suite still clears
    # never looser than the normal bound
    n = stats.bound_from_counts(200, 190, 6, 0)
    assert n.upper >= 6 / 200 + (1.645 * 6 ** 0.5 + 0.5) / 200
    assert stats.exact_upper(1, 150, 0.05) == pytest.approx(0.031234, abs=1e-5)


def test_the_receipt_says_the_bound_was_taken_over_groups():
    """MAR-2317 acceptance: the receipt states the basis. Without it a verifier reading
    ``paired.cases`` = 190 would assume a bound over 190 independent cases."""
    from margin_referee import receipt
    ids = [(f"c{i}", 1.0, 1.0) for i in range(190)]
    group_of = {f"c{i}": f"g{i // 2}" for i in range(190)}
    res = replay.Result(pairs=ids, cost={"baseline": 1.9, "candidate": 0.38})

    def basis(v):
        return receipt.statement(v, baseline="b", candidate="c", issuer="t",
                                 assurance_level="self-run",
                                 created_at="2026-12-17T00:00:00Z")["predicate"]["boundBasis"]
    assert basis(replay.verdict(res, group_of=group_of)) == "bound over 95 groups (190 cases)"
    assert basis(replay.verdict(res)) == "bound over 190 cases"
    assert basis({}) is None  # a figure the verdict does not carry is null, never a default


def test_the_advice_counts_groups_when_the_gate_does():
    """2026-12-29: 108 cases in 18 groups read "18 groups ... needs about 100" and, one line on,
    "Add about 54 more cases". More cases in the same 18 groups could never settle it."""
    from margin_referee.said import size_line
    from margin_referee.decide import Evidence, decide
    ps = [(f"c{i}", float(i >= 14), float(i >= 12)) for i in range(108)]
    v = decide(Evidence(pairs=ps, group_of={f"c{i}": f"g{i % 18}" for i in range(108)}))
    assert v["decision"] == "not_enough_evidence"
    assert v["settle"]["groups_now"] == 18 and v["settle"]["groups_needed"] == 100
    assert "at least 82 more groups" in v["next"] and "more cases, then" not in v["next"]
    assert v["plan"]["cases_to_hold"] == 600 and "(82 more)" in size_line(v)
    alone = decide(Evidence(pairs=ps[:80]))  # no groups: the words and fields are as before
    assert "groups_needed" not in alone["settle"] and "more cases, then" in alone["next"]


def test_no_size_is_made_up_when_none_would_settle_it():
    from margin_referee.decide import Evidence, decide
    for n, lost, won in ((60, 6, 4), (150, 12, 6), (60, 3, 1)):
        ps = [(f"c{i}", float(not lost <= i < lost + won), float(i >= lost)) for i in range(n)]
        plain = decide(Evidence(pairs=ps))["plan"]
        v = decide(Evidence(pairs=ps, group_of={f"c{i}": f"g{i % 18}" for i in range(n)}))
        assert plain["cases_to_hold"] is None and v["plan"]["cases_to_hold"] is None, (n, lost)
        assert "groups_needed" not in v["plan"] and "more groups" not in v["next"]
