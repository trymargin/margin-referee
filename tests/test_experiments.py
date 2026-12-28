"""`margin-referee check`: the verdict on two experiments a team already scored."""
import json

import pytest

from margin_referee import cli, experiments


def ev(rid, score, cost=0.01, **extra):
    e = {"span_id": rid, "root_span_id": rid, "origin": {"id": rid},
         "scores": {"correct": score}, "metrics": {"estimated_cost": cost}}
    e.update(extra)
    return e


BASE = [ev(f"r{i}", 1) for i in range(120)]
CHEAP = [ev(f"r{i}", 1, 0.002) for i in range(120)]


def check(b, c, **kw):
    return experiments.compare(b, c, scorer="correct", **kw)


def test_a_held_cheaper_candidate_is_promoted():
    v = check(BASE, CHEAP)
    assert v["promoted"] and v["cases"] == 120 and v["spend_usd"] == 0.0


def test_two_losses_in_120_look_like_a_tie_and_are_not_proven():
    v = check(BASE, [ev(f"r{i}", 1 if i >= 2 else 0, 0.002) for i in range(120)])
    assert v["lost"] == 2 and not v["promoted"] and "bound" in v["why"]


def test_too_few_cases_cannot_promote():
    v = check(BASE[:30], CHEAP[:30])
    assert not v["promoted"] and "too few" in v["why"]


def test_several_models_tried_raise_the_bar():
    assert check(BASE, CHEAP)["promoted"]
    v = check(BASE, CHEAP, candidates=8)
    assert not v["promoted"] and v["cases_needed"] > 120


def test_a_case_missing_from_one_side_blocks_promotion():
    v = check(BASE, CHEAP[:-1])
    assert v["unanswered"] == 1 and not v["promoted"]


def test_no_logged_cost_means_no_saving_is_claimed():
    v = check(BASE, [dict(e, metrics={}) for e in CHEAP])
    assert not v["promoted"] and v["candidate_cost_per_case"] is None
    assert "no estimated_cost" in v["why"]


def test_a_partial_cost_sum_never_promotes():
    cand = [dict(e, metrics={}) if i == 0 else e for i, e in enumerate(CHEAP)]
    assert not check(BASE, cand)["promoted"]


def test_only_root_spans_are_cases():
    child = {"span_id": "c1", "root_span_id": "r0", "scores": {"correct": 0}}
    assert check(BASE, CHEAP + [child])["promoted"]


def test_repeated_trials_keep_the_worst():
    again = [ev("r0", 0, 0.002)]
    v = check(BASE, CHEAP + again)
    assert v["lost"] == 1


def test_unscored_cases_are_counted_not_guessed():
    cand = [ev(f"r{i}", None if i == 0 else 1, 0.002) for i in range(120)]
    v = check(BASE, cand)
    assert v["unscored"]["candidate"] == 1 and v["unanswered"] == 1 and not v["promoted"]


def test_a_partial_score_is_a_fail_at_the_default_threshold():
    cand = [ev(f"r{i}", 0.9, 0.002) for i in range(120)]
    assert check(BASE, cand)["candidate_passed"] == 0
    assert check(BASE, cand, threshold=0.9)["candidate_passed"] == 120


def test_pairs_by_input_when_there_is_no_dataset_record():
    b = [{"input": {"q": i}, "scores": {"correct": 1}, "metrics": {"estimated_cost": 0.01}}
         for i in range(120)]
    c = [{"input": {"q": i}, "scores": {"correct": 1}, "metrics": {"estimated_cost": 0.001}}
         for i in reversed(range(120))]
    assert check(b, c)["promoted"]


def test_reads_array_jsonl_and_the_fetch_page():
    rows = BASE[:3]
    assert len(experiments.parse_events(json.dumps(rows))) == 3
    assert len(experiments.parse_events("\n".join(json.dumps(r) for r in rows))) == 3
    assert len(experiments.parse_events(json.dumps({"events": rows, "cursor": None}))) == 3


def test_cli_exit_code_is_the_verdict(tmp_path, capsys):
    b, c, bad = tmp_path / "b.jsonl", tmp_path / "c.jsonl", tmp_path / "bad.jsonl"
    b.write_text("\n".join(json.dumps(e) for e in BASE))
    c.write_text("\n".join(json.dumps(e) for e in CHEAP))
    bad.write_text("\n".join(json.dumps(e) for e in CHEAP[:40]))
    assert cli.main(["check", str(b), str(c), "--scorer", "correct"]) == 0
    assert json.loads(capsys.readouterr().out)["promoted"]
    assert cli.main(["check", str(b), str(bad), "--scorer", "correct"]) == 2  # 80 missing
    assert json.loads(capsys.readouterr().out)["decision"] == "not_enough_evidence"


def test_cli_holds_the_bar_on_true_rates_given_a_judge_false_pass_rate(tmp_path, capsys):
    """A clean sweep on 120 cases ships; told the judge passes half of failing outputs, the bar
    on true rates is 1.5 points and 120 cases cannot show it (MAR-2326)."""
    b, c = tmp_path / "b.jsonl", tmp_path / "c.jsonl"
    b.write_text("\n".join(json.dumps(e) for e in BASE))
    c.write_text("\n".join(json.dumps(e) for e in CHEAP))
    assert cli.main(["check", str(b), str(c), "--scorer", "correct",
                     "--judge-false-pass-rate", "0.5"]) == 2
    v = json.loads(capsys.readouterr().out)
    assert v["judge_false_pass_rate"] == 0.5 and v["decision"] == "not_enough_evidence"


def test_price_adds_gross_margin_per_resolved_outcome_and_leaves_the_decision(tmp_path, capsys):
    """MAR-2394: a team that charges per outcome pays for every attempt. --price adds the margin
    per RESOLVED outcome on each side; the decision is the same as without it."""
    b, c = tmp_path / "b.jsonl", tmp_path / "c.jsonl"
    b.write_text("\n".join(json.dumps(e) for e in BASE))
    c.write_text("\n".join(json.dumps(e) for e in CHEAP))
    assert cli.main(["check", str(b), str(c), "--scorer", "correct"]) == 0
    plain = json.loads(capsys.readouterr().out)
    assert "margin" not in plain
    assert cli.main(["check", str(b), str(c), "--scorer", "correct", "--price", "0.05"]) == 0
    out = capsys.readouterr()
    v = json.loads(out.out)
    assert v["decision"] == plain["decision"]
    m = v["margin"]
    assert m["baseline"]["gross_margin"] == 0.8 and m["candidate"]["gross_margin"] == 0.96
    assert "Margin: at $0.05 an outcome: gross margin 80% today, 96% with the change" in out.err


def test_margin_charges_failed_attempts_to_the_outcomes_that_pass():
    from margin_referee.decide import margin_terms
    v = {"cases": 100, "baseline_passed": 50, "candidate_passed": 0,
         "baseline_cost_per_case": 0.01, "candidate_cost_per_case": 0.001}
    m = margin_terms(v, 0.10)
    assert m["baseline"]["cost_per_outcome"] == 0.02  # two attempts per resolved outcome
    assert m["baseline"]["gross_margin"] == 0.8
    assert m["baseline"]["break_even_cost_per_case"] == 0.05
    assert m["candidate"] is None  # nothing resolved, no margin to state
    assert margin_terms(v, None) is None
    import pytest
    with pytest.raises(ValueError):
        margin_terms(v, 0)


def _side(tmp_path, name, rows):
    f = tmp_path / name
    f.write_text("\n".join(json.dumps(r) for r in rows))
    return str(f)


def _scored(n, lost, **shape):
    return [{**{k: v.format(i) for k, v in shape.items()}, "scores": {"passed": int(i >= lost)}} for i in range(n)]


@pytest.mark.parametrize("shape", [{"id": "c{}"}, {"input": "q{}"}, {"dataset_record_id": "r{}"},
                                   {"id": "same", "input": "q{}"}])
def test_rows_named_any_of_these_ways_are_all_compared(tmp_path, shape):
    """120 rows with an id and no input were read as ONE case, so 31 lost cases said "too close"."""
    v = experiments.compare(experiments.load(_side(tmp_path, "a", _scored(120, 0, **shape))),
                   experiments.load(_side(tmp_path, "b", _scored(120, 31, **shape))), scorer="passed")
    assert (v["cases"], v["lost"], v["decision"]) == (120, 31, "do_not_ship")


def test_rows_nothing_can_tell_apart_are_refused_and_never_read_as_got_worse(tmp_path, capsys):
    bare = _side(tmp_path, "a", _scored(5, 0))
    with pytest.raises(ValueError, match="5 rows have no input"):
        experiments.cases(experiments.load(bare), "passed", 1.0)
    broken = tmp_path / "bad"
    broken.write_text("{not json")
    for f in (bare, str(broken)):
        assert cli.main(["check", f, f, "--scorer", "passed"]) == 3
        assert "nothing was judged" in capsys.readouterr().err


def test_a_file_with_one_row_is_one_case(tmp_path):
    assert len(experiments.load(_side(tmp_path, "a", _scored(1, 0, input="q")))) == 1
    assert experiments.parse_events('{"events": [], "scores": {}}') == [] == experiments.parse_events('{"other": 1}')


def test_ids_made_anew_for_each_run_are_said_to_be_the_problem(tmp_path, capsys):
    rows = [[{"id": f"{run}-{i}", "scores": {"passed": 1}} for i in range(5)] for run in "ab"]
    a, b = (_side(tmp_path, n, r) for n, r in zip("ab", rows))
    assert cli.main(["check", a, b, "--scorer", "passed"]) == 3
    assert "no row id is in both runs" in capsys.readouterr().err


def test_judge_does_not_read_a_broken_file_as_a_moved_grader(tmp_path, capsys):
    bad = tmp_path / "bad"
    bad.write_text("{not json")
    ok = _side(tmp_path, "ok", _scored(5, 0, input="q{}"))
    assert cli.main(["judge", str(bad), ok, "--scorer", "passed"]) == 2
    assert "nothing was judged" in capsys.readouterr().err


def test_an_unfinished_case_is_named_as_ungraded_and_never_flatters_the_new_model():
    """A leaderboard ranked a model first by leaving out the conversations it never finished."""
    old = [{"id": f"c{i}", "scores": {"s": int(i >= 12)}} for i in range(300)]
    new = [{"id": f"c{i}", "scores": {"s": int(i >= 6) if i < 280 else None}} for i in range(300)]
    v = experiments.compare(old, new, scorer="s")
    assert not v["promoted"] and v["unanswered"] == 20
    assert v["unanswered_reasons"] == [{"reason": "no usable score", "cases": 20}]
    assert "score that case 0" in v["next"]
    gone = experiments.compare(old, new[:280], scorer="s")
    assert gone["unanswered_reasons"] == [{"reason": "not in export", "cases": 20}]
    # neither run scored it: the scorer may not apply, so it is counted and does not block
    both = experiments.compare([*old[:280], *new[280:]], new, scorer="s")
    assert both["unanswered"] == 0 and both["unscored"] == {"baseline": 20, "candidate": 20}


def test_a_repeat_with_no_score_is_not_a_pass():
    old = [{"id": f"c{i}", "scores": {"s": 1}} for i in range(200)]
    gap = {"id": "c0", "scores": {"s": None}}
    assert experiments.compare(old, old, scorer="s")["decision"] == "ship"
    for b, c in ((old, [*old, gap]), ([*old, gap], old), ([*old, gap], [gap, *old])):
        v = experiments.compare(b, c, scorer="s")
        assert v["decision"] == "not_enough_evidence" and v["unanswered"] == 1
        assert v["unanswered_reasons"][0]["reason"] == "a repeat has no usable score"
    # a repeat that failed decides the case, whatever the other did
    new = [{"id": "c0", "scores": {"s": 0}}, {"id": "c0", "scores": {}}, *old[1:]]
    v = experiments.compare(old, new, scorer="s")
    assert v["unanswered"] == 0 and v["lost"] == 1


def test_a_clear_loss_stays_a_loss_when_a_repeat_has_no_score():
    old = [{"id": f"c{i}", "scores": {"s": 1}} for i in range(200)]
    new = [{"id": f"c{i}", "scores": {"s": int(i < 20)}} for i in range(200)]
    v = experiments.compare(old, [*new, {"id": "c0", "scores": {}}], scorer="s")
    assert v["decision"] == "do_not_ship" and v["unanswered"] == 1


def test_a_run_read_only_in_part_is_told_to_complete_it_first():
    old = [{"id": f"c{i}", "scores": {"s": 1}} for i in range(200)]
    v = experiments.compare(old, old, scorer="s", stopped="the export was cut short")
    assert v["decision"] == "not_enough_evidence" and "Add about" not in v["next"]
    assert v["next"].startswith("This comparison is incomplete: the export was cut short.")
