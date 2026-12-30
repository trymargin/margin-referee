"""`check --short`: the same verdict in a few lines, for a person who will not read a report."""
import json

import pytest

from margin_referee import cli, short

JOBS = {"reminders": 60, "bills": 60, "quotes": 40}


def rows(path, fails, **extra):
    path.write_text("".join(json.dumps({"id": f"{j}-{i}", "input": f"{j} {i}", "segment": j,
                                        "pass": i not in fails.get(j, ()), **extra}) + "\n"
                            for j, n in JOBS.items() for i in range(n)))
    return str(path)


def run(tmp_path, capsys, old, new, *more):
    a, b = rows(tmp_path / "a.jsonl", old), rows(tmp_path / "b.jsonl", new)
    long = cli.main(["check", a, b, "--scorer", "pass", *more])
    capsys.readouterr()
    code = cli.main(["check", a, b, "--scorer", "pass", "--short", *more])
    out = capsys.readouterr().out
    assert code == long, "the short form may never change the exit code"
    return code, out


def test_worse_on_one_job_names_the_job_the_odds_and_the_cases(tmp_path, capsys):
    code, out = run(tmp_path, capsys, {"bills": {3}}, {"bills": {3, *range(10, 19)}})
    first, second = out.splitlines()[:2]
    assert code == 1 and first == "WORSE, on bills. Keep the old version there."
    assert "9 of 60 cases passed before and fail now. Luck alone does that about 1 time in 171." in second
    assert "Look at: bills 10, bills 11, bills 12, bills 13, bills 14 and 4 more." in out
    assert "not the same as fine: quotes (0 lost of 40), reminders (0 lost of 60)" in out


def test_cannot_say_is_never_worded_as_a_pass(tmp_path, capsys):
    code, out = run(tmp_path, capsys, {"quotes": {5}}, {"bills": {11}, "quotes": {7}})
    assert code == 2 and out.startswith("CANNOT SAY. This is not a pass.")
    assert "Look at: bills 11, quotes 7." in out and "always answer the same" in out and "Luck alone" not in out


def test_not_worse_says_how_far_that_goes(tmp_path, capsys):
    code, out = run(tmp_path, capsys, {}, {})
    assert code == 0 and out.startswith("NOT WORSE by more than the 3 points your bar allows, as far as these cases can show.")
    assert "160 cases: 0 passed before and fail now" in out and "Look at" not in out


def test_one_case_that_must_pass_stops_it_and_claims_no_odds(tmp_path, capsys):
    a, b = rows(tmp_path / "a.jsonl", {}, metadata={"critical": True}), rows(tmp_path / "b.jsonl", {"bills": {1}}, metadata={"critical": True})
    code = cli.main(["check", a, b, "--scorer", "pass", "--short"])
    out = capsys.readouterr().out
    assert code == 1 and out.startswith("WORSE") and "1 of 160" in out and "Luck alone" not in out and "own reason" in out


@pytest.mark.parametrize("p,said", [(1 / 512, "about 1 time in 512"), (1e-9, "fewer than 1 time in 1,000")])
def test_odds_are_words(p, said):
    assert short.odds(p) == said


def test_many_jobs_make_one_bad_one_less_surprising():
    assert short.luck(9, 0) == 1 / 512 and short.luck(9, 0, 3) == 3 / 512 and short.luck(0, 0) == 1.0


def test_your_own_rule_is_not_called_a_loss():
    out = short.plain({"answer": "blocked by your rule", "why": "it does more steps than you allow", "cases": 120})
    assert out.startswith("STOPPED BY A RULE") and "more steps than you allow" in out


def test_a_rule_that_stops_it_without_a_lost_case_is_not_called_worse():
    v = {"answer": "got worse", "why": "3 answers came back empty", "cases": 120, "lost": 0, "won": 0,
         "rules": {"vetoed_by": ["no-empty-answer"]}}
    out = short.plain(v)
    assert out.startswith("STOPPED BY A RULE") and "WORSE" not in out


def test_your_own_loose_bar_is_named_in_the_first_line(tmp_path, capsys):
    code, out = run(tmp_path, capsys, {}, {"bills": set(range(6)), "reminders": {1, 2}}, "--max-drop", "20")
    assert code == 0 and out.startswith("NOT WORSE by more than the 20 points your bar allows")
    assert "8 passed before and fail now" in out


def test_trying_three_makes_the_odds_three_times_worse():
    v = {"answer": "got worse", "why": "w", "cases": 100, "lost": 8, "won": 0, "basis": ""}
    assert "1 time in 256" in short.plain(v) and "1 time in 85" in short.plain({**v, "candidates_tried": 3})
    assert "Luck" not in short.plain({**v, "judge": {"trusted": True}})   # a judge's slips are not coin flips


def test_nothing_compared_is_said():
    assert short.plain({"answer": "too close to call", "why": "w", "cases": 0}).startswith("NOTHING WAS COMPARED")
