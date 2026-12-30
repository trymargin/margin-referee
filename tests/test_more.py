"""`more`: is the next batch worth paying for? It may stop a bad trial early and never pass one."""
import json

import pytest

from margin_referee import cli, more


def rows(path, passed, **extra):
    path.write_text("".join(json.dumps({"id": f"c{i}", "input": f"q{i}", "passed": bool(p), **extra}) + "\n"
                            for i, p in enumerate(passed)))
    return str(path)


def ask(tmp_path, capsys, now, new, *more_args, **extra):
    a, b = rows(tmp_path / "a.jsonl", now, **extra), rows(tmp_path / "b.jsonl", new, **extra)
    code = cli.main(["more", a, b, *more_args])
    said = capsys.readouterr()
    return code, said.out, said.err


def test_a_clearly_worse_model_is_stopped_and_the_rest_is_not_paid(tmp_path, capsys):
    code, out, _ = ask(tmp_path, capsys, [1] * 120, [i % 3 for i in range(40)], "--cost-per-case", "0.004")
    assert code == 1 and out.startswith("STOP: it is worse. 40 of 120 cases so far: 14 passed before")
    assert "80 cases unpaid, about $0.32." in out


def test_nothing_is_said_before_forty_cases_however_bad(tmp_path, capsys):
    code, out, _ = ask(tmp_path, capsys, [1] * 120, [0] * 20)
    assert code == 0 and out.startswith("GO ON with the next 20.") and "luck" in out


def test_a_perfect_start_is_still_only_a_forecast(tmp_path, capsys):
    code, out, _ = ask(tmp_path, capsys, [1] * 120, [1] * 100)
    assert code == 0 and out.startswith("GO ON with the next 20.") and "A forecast, not a verdict." in out


def test_a_trial_that_cannot_be_settled_is_stopped_and_not_passed(tmp_path, capsys):
    new = [1] * 100
    for i in (3, 30, 60, 90):
        new[i] = 0
    code, out, _ = ask(tmp_path, capsys, [1] * 120, new)
    assert code == 3 and "This is not a pass." in out


def test_when_every_case_is_in_it_hands_over_to_check(tmp_path, capsys):
    code, out, _ = ask(tmp_path, capsys, [1] * 120, [1] * 120)
    assert code == 4 and out.startswith("ALL IN.") and "`check`" in out


@pytest.mark.parametrize("now,new,args,extra,said", [
    ([1] * 50, [1] * 60, [], {}, "10 cases in"), ([1] * 50, [1] * 40, ["--batch", "0"], {}, "--batch"),
    ([1] * 50, [1] * 40, ["--scorer", "other"], {}, "no scored case"),
    ([1] * 50, [1] * 40, [], {"metadata": {"group": "g"}}, "declare groups")])
def test_what_it_cannot_judge_is_exit_2_with_a_sentence(now, new, args, extra, said, tmp_path, capsys):
    code, out, err = ask(tmp_path, capsys, now, new, *args, **extra)
    assert code == 2 and not out and said in err


def test_looking_often_does_not_condemn_an_equal_model():
    """300 trials of a model exactly as good, looked at after every 20 cases: 5 in 100 at most are stopped as worse."""
    import random
    r, worse = random.Random(11), 0
    for _ in range(300):
        now = {i: int(r.random() < 0.9) for i in range(100)}
        new = {i: int(r.random() < 0.9) for i in now}
        done = 0
        while done < 100:
            done += 20
            got = more.look(now, {i: new[i] for i in range(done)}, batch=20, least=0)
            if got["answer"] == "worse":
                worse += 1
                break
    assert worse <= 15


def test_a_case_that_ran_with_no_score_is_paid_for_and_never_asked_for_again(tmp_path, capsys):
    now = rows(tmp_path / "a.jsonl", [1] * 60)
    new = tmp_path / "b.jsonl"
    new.write_text("".join(json.dumps({"id": f"c{i}", "input": f"q{i}", **({"passed": True} if i < 57 else {})}) + "\n"
                           for i in range(60)))
    assert cli.main(["more", now, str(new)]) == 4
    out = capsys.readouterr().out
    assert out.startswith("ALL IN.") and "3 more ran and came back with no score" in out


def test_cases_that_can_never_be_compared_do_not_make_a_clear_answer_likely():
    now = {i: 1 for i in range(100)}
    r = more.look(now, {i: 1 for i in range(50)}, batch=20, unscored=30)   # 20 still to run: 70 at most
    assert r["can_be_compared"] == 70 and r["next_batch"] == 20 and r["answer"] == "pointless"
    said = more.plain(r)
    assert "A clear answer at 70 cases has about a 0% chance" in said and "This is not a pass" in said
