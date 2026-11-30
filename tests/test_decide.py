"""The decision rule as one function (release-gate step 5).

Known answers for what used to be patched in after the verdict, plus a snapshot of the whole
verdict on 40 seeded inputs so a later refactor cannot move a word unnoticed. Regenerate the
snapshot only for a deliberate change, and say which in the commit: from oss/margin-referee,
run ``_write()`` with ``.`` and ``tests`` on the import path.
"""
import json
import pathlib
import random

import pytest

from margin_referee import replay
from margin_referee.decide import Evidence, decide

SNAPSHOT = pathlib.Path(__file__).parent / "decide_snapshot.json"


def _clean(n=120, lost=0, won=0):
    return [(f"c{i}", 1.0 if i >= won else 0.0, 0.0 if i < lost else 1.0) for i in range(n)]


def test_88_to_99_supported_cases_are_not_a_ship_and_not_promoted():
    """95 cases, the candidate fixing 5 and losing none: the bound is supported, but the gate
    needs 100 cases, so the answer is not_enough_evidence and nothing is promoted. The old
    verdict promoted it while saying not_enough_evidence."""
    v = decide(Evidence(pairs=_clean(95, won=5), cost={"baseline": 0.01, "candidate": 0.002}))
    assert v["decision"] == "not_enough_evidence" and v["promoted"] is False
    assert v["why"] == "95 cases are too few to prove a switch: it needs about 100"


def test_unknown_cost_is_said_and_never_read_as_dearer():
    v = decide(Evidence(pairs=_clean(), cost=None, cost_missing_why="the exports carry no "
                        "estimated_cost"))
    assert (v["decision"], v["cost"], v["promoted"]) == ("ship", "unknown", False)
    assert v["baseline_cost_per_case"] is None and "no estimated_cost" in v["why"]
    assert "costs more" not in v["why"]
    zero = decide(Evidence(pairs=_clean(), cost={"baseline": 0.0, "candidate": 0.0}))
    assert zero["cost"] == "unknown" and not zero["promoted"] and "costs more" not in zero["why"]


def test_an_added_layer_ships_only_on_a_proven_gain():
    tie = decide(Evidence(pairs=_clean(), cost=None, cost_missing="not_recorded",
                          added_layer="arm uses 2.0x the tokens per question"))
    assert tie["decision"] == "not_enough_evidence" and "no gain is proven" in tie["why"]
    gain = decide(Evidence(pairs=_clean(300, won=60), cost=None, cost_missing="not_recorded",
                           added_layer="arm uses 2.0x the tokens per question"))
    assert gain["decision"] == "ship_if_worth_the_cost" and gain["cost"] == "not_recorded"
    assert "a proven gain" in gain["why"] and "2.0x the tokens" in gain["why"]
    cheaper = decide(Evidence(pairs=_clean(), cost={"baseline": 0.01, "candidate": 0.002},
                              added_layer="arm costs more per question"))
    assert cheaper["decision"] == "ship" and cheaper["promoted"]


def test_a_read_cut_short_is_incomplete():
    v = decide(Evidence(pairs=_clean(), cost={"baseline": 0.01, "candidate": 0.002},
                        stopped="the candidate experiment was read only in part"))
    assert v["decision"] == "not_enough_evidence" and not v["promoted"]
    assert v["why"] == ("the candidate experiment was read only in part, so the comparison is "
                        "incomplete")


def _inputs():
    rng = random.Random(2313)
    out = []
    for i in range(40):
        n = rng.choice([30, 95, 120, 250, 400, 1000, 1000])
        lost, won = rng.choice([0, 0, 1, 2, 4, 12, 40]), rng.randint(0, 6)
        pairs = [(f"c{j}", 0.0 if lost <= j < lost + won else 1.0, 0.0 if j < lost else 1.0)
                 for j in range(n)]
        cost = rng.choice([None, {"baseline": 0.01, "candidate": 0.002},
                           {"baseline": 0.002, "candidate": 0.01}])
        unanswered = [(f"u{j}", "candidate", "HTTP 500") for j in range(rng.choice([0, 0, 2]))]
        seg = ({f"c{j}": "a" if j % 3 else "b" for j in range(n)} if i % 4 == 0 else None)
        group = ({f"c{j}": f"g{j // 5}" for j in range(n)} if i % 5 == 0 else None)
        out.append(dict(pairs=pairs, cost=cost, unanswered=unanswered, seg_of=seg,
                        group_of=group, candidates_tried=rng.choice([1, 1, 3]),
                        critical=("b",) if i % 8 == 0 else ()))
    return out


def _verdicts():
    return [decide(Evidence(**kw)) for kw in _inputs()]


def _write():
    SNAPSHOT.write_text(json.dumps(_verdicts(), indent=1, sort_keys=True) + "\n")


def test_the_whole_verdict_matches_the_snapshot():
    assert json.loads(json.dumps(_verdicts())) == json.loads(SNAPSHOT.read_text())


def test_a_replay_verdict_is_decide_on_its_evidence():
    res = replay.Result(pairs=_clean(), cost={"baseline": 1.2, "candidate": 0.24})
    assert replay.verdict(res) == decide(Evidence(pairs=_clean(), cost={"baseline": 0.01,
                                                                        "candidate": 0.002}))


def test_an_unanswered_case_elsewhere_does_not_hide_a_worse_segment():
    """Customer zero, 2026-11-27: one segment lost 53 of 78 and read ``worse: false`` because 3
    answers were cut off elsewhere. With each segment's own unanswered cases given to the
    candidate, a segment that still misses the bar is a proven loss, whatever the rest says."""
    bad = [(f"a{i}", 1.0, 0.0 if i < 20 else 1.0) for i in range(40)]
    clean = [(f"b{i}", 1.0, 1.0) for i in range(1000)]
    seg = {**{c: "billing" for c, _, _ in bad}, **{c: "other" for c, _, _ in clean},
           "b-missing": "other"}
    kw = dict(pairs=bad + clean, cost={"baseline": 0.01, "candidate": 0.002}, seg_of=seg)
    v = decide(Evidence(**kw, unanswered=[("b-missing", "candidate", "HTTP 500")]))
    assert (v["decision"], v["quality"]) == ("do_not_ship", "worse_in_segment"), v["why"]
    assert [s["segment"] for s in v["segments"] if s["worse"]] == ["billing"]
    assert "billing" in v["why"]
    # the segment's own unanswered cases go to the candidate: 20 lost of 40 plus 25 unanswered
    # in billing cannot be called a proven loss
    own = [(f"a-missing{i}", "candidate", "HTTP 500") for i in range(25)]
    seg.update({u: "billing" for u, _, _ in own})
    v = decide(Evidence(**kw, unanswered=own))
    assert not [s for s in v["segments"] if s["worse"]]
    # a run stopped by its cap never ran the rest: no segment is called worse
    v = decide(Evidence(**kw, stopped="stopped at the $1.00 cap after 1040 cases"))
    assert not [s for s in v["segments"] if s["worse"]] and v["decision"] != "ship"


def test_a_noisy_judge_holds_the_bar_on_true_pass_rates():
    """4,000 cases graded by a judge that passes 20% of failing outputs: 60 lost, none won, the
    baseline at 68% as graded. Read on the grades the bar allows 2.04 points and the candidate
    ships; on true rates it allows 1.44 and the 1.5-point gap does not (MAR-2326)."""
    from margin_referee import stats
    plain = stats.bound_from_counts(4000, 2720, 60, 0)
    held = stats.bound_from_counts(4000, 2720, 60, 0, judge_false_pass=0.2)
    assert plain.supported and not held.supported
    assert held.margin == pytest.approx(0.03 * (0.68 - 0.2))
    pairs = ([(f"l{i}", 1.0, 0.0) for i in range(60)] + [(f"p{i}", 1.0, 1.0) for i in range(2660)]
             + [(f"f{i}", 0.0, 0.0) for i in range(1280)])
    cost = {"baseline": 1.0, "candidate": 1.0}
    assert decide(Evidence(pairs=pairs, cost=cost))["decision"] == "ship"
    v = decide(Evidence(pairs=pairs, cost=cost, judge_false_pass_rate=0.2))
    assert v["decision"] == "not_enough_evidence" and v["judge_false_pass_rate"] == 0.2
    with pytest.raises(ValueError):
        stats.bound_from_counts(10, 10, 0, 0, judge_false_pass=1.0)


def test_next_step_names_max_tokens_only_when_the_output_limit_cut_answers():
    from margin_referee.decide import next_step
    from types import SimpleNamespace
    ev, base = SimpleNamespace(forced=False), {"unanswered": 2, "settle": {}}
    capped = next_step(ev, {**base, "capped_failures": ["c1", "c2"]})
    errored = next_step(ev, {**base, "capped_failures": []})
    assert "--max-tokens" in capped
    assert "--max-tokens" not in errored and "errored or were skipped" in errored
