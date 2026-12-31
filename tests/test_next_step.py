"""A too-close-to-call answer says what to do next, by reason: size, noise, unanswered, and
whether the change is forced."""
from __future__ import annotations

import json

from margin_referee import cli
from margin_referee.decide import OPTIONAL_NEXT, Evidence, decide
from test_plan import CHEAP, KINDS, _pairs, _repeats


def _close(**kw):
    return decide(Evidence(**{**KINDS["not_enough_evidence"], **kw}))


def test_size_says_how_many_cases_to_add():
    v = _close()
    assert v["decision"] == "not_enough_evidence"
    more = v["plan"]["cases_to_hold"] - 95
    assert v["next"].startswith(f"Add about {more} more cases, then run it again.")
    assert "no evidence either way" in v["next"] and v["next"].endswith(OPTIONAL_NEXT)


def test_size_with_no_settling_suite_says_more_cases_like_these_will_not_help():
    v = decide(Evidence(pairs=_pairs(200, lost=8, won=2), cost=CHEAP))
    assert v["decision"] == "not_enough_evidence" and v["plan"]["cases_to_hold"] is None
    assert v["plan"]["cases_to_show_worse"] is None
    assert v["next"].startswith("More cases like these will not settle it")


def test_noise_names_the_flaky_cases_and_does_not_ask_for_more_cases():
    v = _close(runs=_repeats(10))
    assert v["settle"]["gap_vs_noise"]["gap_smaller_than_noise"]
    assert v["next"].startswith("Your grader or the model gives different answers")
    assert "c0" in v["next"] and "adding cases will not settle it" in v["next"]
    assert "Add about" not in v["next"]


def test_unanswered_cases_come_first_and_say_how_many():
    v = _close(unanswered=[("u1", "candidate", "cut off by the output limit"),
                           ("u2", "baseline", "timeout")], runs=_repeats(10))
    assert v["decision"] == "not_enough_evidence"
    assert v["next"].startswith("2 cases got no gradable answer.")
    assert "--max-tokens" in v["next"] and "Add about" not in v["next"]


def test_forced_gives_the_move_anyway_steps_and_drops_the_keep_advice():
    v = _close(forced=True)
    assert v["next"].startswith("You have to move anyway.")
    for step in ("(1) review the cases that changed", "(2)", "smallest worst-case drop",
                 "(3) ship with a way to roll back"):
        assert step in v["next"]
    assert "safe default" not in v["next"]
    assert v["decision"] == _close()["decision"]  # the flag never moves the verdict


def test_changed_cases_list_both_directions():
    pairs = _pairs(95)
    pairs[0], pairs[1] = ("lost1", 1.0, 0.0), ("won1", 0.0, 1.0)
    v = decide(Evidence(pairs=pairs, cost=CHEAP))
    assert v["changed_cases"] == {"old_pass_new_fail": ["lost1"], "old_fail_new_pass": ["won1"]}


def test_only_a_too_close_answer_carries_next():
    for kind in ("ship", "do_not_ship"):
        v = decide(Evidence(**KINDS[kind]))
        assert "next" not in v and "changed_cases" not in v


def test_check_forced_flag_changes_only_the_advice(tmp_path, capsys):
    for name, flip in (("a", set()), ("b", {3, 7})):
        (tmp_path / f"{name}.jsonl").write_text("".join(
            json.dumps({"input": {"task": f"t{i}"}, "scores": {"correct": 0 if i in flip else 1}})
            + "\n" for i in range(150)))
    argv = ["check", str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl"), "--scorer", "correct"]
    cli.main(argv)
    plain = json.loads(capsys.readouterr().out)
    cli.main(argv + ["--forced"])
    forced = json.loads(capsys.readouterr().out)
    assert plain["decision"] == forced["decision"] == "not_enough_evidence"
    assert plain["next"].endswith(OPTIONAL_NEXT)
    assert forced["next"].startswith("You have to move anyway.")
    assert forced["changed_cases"]["old_pass_new_fail"] == ['input:{"task": "t3"}',
                                                            'input:{"task": "t7"}']


def test_the_cli_prints_next_and_changed_cases_before_the_answer_line(capsys):
    pairs = _pairs(95)
    pairs[0] = ("lost1", 1.0, 0.0)
    cli._report(decide(Evidence(pairs=pairs, cost=CHEAP, forced=True)))
    lines = capsys.readouterr().err.splitlines()
    assert lines[0].startswith("Next: You have to move anyway.")
    assert lines[1] == "  passed before, fails now: lost1"
    assert lines[-1].startswith("TOO CLOSE TO CALL")  # the answer stays the last line


def test_cases_that_would_show_it_worse_are_not_offered_as_a_way_to_prove_it():
    """7 of 8 said "Add about 32 more" beside "it needs about 100": 32 would show it got WORSE."""
    pairs = [(f"c{i}", True, i != 0) for i in range(8)]
    v = decide(Evidence(pairs=pairs))
    assert v["settle"]["cases_to_hold"] is None and v["settle"]["cases_to_show_worse"]
    assert "more cases would show it got worse" in v["next"] and "Add about" not in v["next"]
