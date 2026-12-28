"""`strategy`: what a finished job costs, and whether a cheaper model should try first."""
import json
import random

import pytest

from margin_referee import cli, strategy as st


def run(capsys, *args):
    code = cli.main(["strategy", *args])
    out = capsys.readouterr()
    return code, out.out, out.err


def test_the_arithmetic_agrees_with_jobs_played_one_by_one():
    rng, p1, q, caught, jobs = random.Random(3), .6, .5, .8, 200_000
    spend = finished = failed = 0
    for _ in range(jobs):
        spend += 1
        if rng.random() < p1:
            finished += 1
        elif rng.random() < caught:
            spend += 4
            if rng.random() < q:
                finished += 1
            elif rng.random() < caught:
                failed += 1
    got = st.outcome(p1, 1, q, 4, caught=caught)
    assert got["spend"] == pytest.approx(spend / jobs, abs=.02)
    assert got["finished"] == pytest.approx(finished / jobs, abs=.01)
    assert got["failed"] == pytest.approx(failed / jobs, abs=.01)
    assert got["finished"] + got["failed"] + got["unnoticed"] == pytest.approx(1)


@pytest.mark.parametrize("caught", [1.0, .7])
def test_trying_cheap_first_breaks_even_where_it_says(caught):
    cheap, strong = st.parse("a=0.5@3"), st.parse("b=0.9@10")
    need = st.look([cheap, strong], caught=caught)["first_tries"][0]["has_to_pass"]
    if caught == 1:
        assert need == pytest.approx(.3)  # its cost as a share of the stronger one's
        assert st.outcome(need, 3, .9, 10)["spend"] == pytest.approx(10)
    for p, less in ((need + .01, True), (need - .01, False)):
        if 0 <= p <= 1:
            assert (st.outcome(p, 3, .9, 10, caught=caught)["spend"] < 10) is less


def test_what_the_stronger_model_rescues_is_measured_when_both_ran_the_same_cases(tmp_path):
    def write(name, passes):
        path = tmp_path / name
        path.write_text("".join(json.dumps({"id": f"c{i}", "passed": i in passes}) + "\n" for i in range(10)))
        return path
    a = write("a.jsonl", set(range(6)))         # fails 6, 7, 8, 9
    b = write("b.jsonl", {0, 1, 2, 3, 4, 5, 6})  # rescues one of the four
    small, large = st.parse(f"a={a}@1"), st.parse(f"b={b}@5")
    assert (small.rate, large.rate) == (.6, .7)
    assert st.rescue(small, large, .6, .7) == (*st.span(1, 4), 4)
    least, most, measured = st.rescue(st.parse("a=6/10@1"), st.parse("b=7/10@5"), .6, .7)
    assert (least, most, measured) == (pytest.approx(.25), .7, 0)


def test_a_failure_has_a_price_that_picks_the_stronger_model(capsys):
    code, out, _ = run(capsys, "a=800/1000@1", "b=900/1000@3", "--json")
    r = json.loads(out)
    assert code == 1 and r["best"] is None and r["break_even"][0]["failure_costs"] == pytest.approx(20)
    for by_hand, spends in (("19", 1), ("21", 3)):
        p = {x["plan"]: x for x in json.loads(run(capsys, "a=800/1000@1", "b=900/1000@3", "--by-hand", by_hand,
                                                  "--json")[1])["plans"]}
        assert (p["a"]["total_per_job"] < p["b"]["total_per_job"]) is (spends == 1)


def test_it_says_when_too_few_cases_could_change_the_answer(capsys):
    few = run(capsys, "a=17/20@3", "b=19/20@9", "--by-hand", "60")
    many = run(capsys, "a=8500/10000@3", "b=9500/10000@9", "--by-hand", "60")
    assert few[0] == 1 and "test more cases" in few[1]
    assert many[0] == 0 and "test more cases" not in many[1]
    bare = run(capsys, "a=0.85@3", "b=0.95@9", "--by-hand", "60")
    assert bare[0] == 1 and "does not say how sure it is" in bare[1]


def test_a_weekly_limit_is_a_unit_like_any_other(capsys):
    out = run(capsys, "a=17/20@3", "b=19/20@9", "--unit", "% of the week")[1]
    assert "spends 3.00% of the week a job" in out and "$" not in out


@pytest.mark.parametrize("args", [
    ["a=5/4@1"], ["a=0/0@1"], ["a=1.2@1"], ["a=0.5@-1"], ["a=0.5@nan"], ["a=0.5"], ["0.5@1"], ["a=missing.jsonl@1"],
    ["a=0.5@1", "a=0.6@2"], ["a=0.5@1", "--by-hand", "-1"], ["a=0.5@1", "--caught", "2"],
    ["a=0.5@1", "--by-hand", "1", "--caught", "0.5"]])
def test_input_it_cannot_use_is_refused(capsys, args):
    code, out, err = run(capsys, *args)
    assert code == 2 and not out and err.startswith("strategy: ") and "Traceback" not in err


@pytest.mark.parametrize("args", [["a=0/10@1"], ["a=10/10@0", "b=10/10@0"], ["a=0/5@0", "b=0/5@2", "--by-hand", "3"],
                                  ["a=5/5@1", "b=5/5@2", "--by-hand", "0"], ["a=0.5@1", "b=0.6@2", "--caught", "0"]])
def test_extremes_do_not_break_it(capsys, args):
    code, out, err = run(capsys, *args)
    assert code in (0, 1) and out and not err
    json.loads(run(capsys, *args, "--json")[1], parse_constant=lambda c: pytest.fail(c))


def test_a_scored_run_it_cannot_use_is_refused_not_a_stack_trace(capsys, tmp_path):
    from test_cli_bad_input import BAD
    (tmp_path / "folder").mkdir()
    two = b'{"id":"a","model":"m","passed":true}\n{"id":"a","model":"n","passed":true}\n'
    for i, data in enumerate([*BAD.values(), two, b'{"id":"a","output":"x"}\n']):
        (tmp_path / f"{i}.jsonl").write_bytes(data)
    for path in sorted(tmp_path.iterdir()):
        code, out, err = run(capsys, f"a={path}@1")
        assert code == 2 and not out and err.startswith("strategy: "), path


def test_the_plans_it_cannot_rule_out_are_named(capsys):
    r = json.loads(run(capsys, "a=17/20@3", "b=19/20@9", "--by-hand", "60", "--json")[1])
    assert r["steady"] is False and r["could_also_be"] and r["best"] not in r["could_also_be"]


def test_when_it_says_no_other_plan_wins_none_does():
    """Exit 0 rests on this. A fresh review (2026-12-27) found winners between the ends of the ranges."""
    rng, sure = random.Random(5), 0
    for trial in range(400):
        o = [st.Option(n, k / 200, rng.uniform(.01, 1), *st.span(k, 200), 200)
             for n, k in zip("abc"[:2 + trial % 2], (rng.randint(80, 200) for _ in range(3)))]
        if not st.across(o, 1, 0, 1)[0]:
            sure, best = sure + 1, st._best(o, 1, 0, 1)
            for _ in range(200):  # look much harder than it did
                at = [x._replace(rate=rng.uniform(x.low, x.high)) for x in o]
                assert st._best(at, 1, 0, 1, rng.random() < .5) == best
    assert sure > 40


def test_what_a_file_leaves_out_or_repeats_is_said(capsys, tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text("".join(json.dumps(r) + "\n" for r in [
        {"id": "1", "passed": True}, {"id": "1", "passed": False}, {"id": "2", "passed": False}]))
    b.write_text("".join(json.dumps({"id": i, "passed": True}) + "\n" for i in "24"))
    out = run(capsys, f"a={a}@1", f"b={b}@5")[1]
    assert "a: 3 tries on 2 cases" in out and "a and b: 2 cases were run by only one of them" in out
    assert "a: spends $1.00 a job, finishes 33%" in out and "measured on 1 case. The lower figure" in out
    assert "too few to rely on" in out and "matched by their order" not in out
    a.write_text('{"passed": true}\n{"passed": false}\n')
    assert "a: the rows have no id" in run(capsys, f"a={a}@1")[1]


def test_when_it_is_not_settled_the_plan_that_risks_least_is_named_with_its_worst_case(capsys):
    assert cli.main(["strategy", "small=30/50@0.10", "large=44/50@0.80", "--by-hand", "2", "--json"]) == 1
    r = json.loads(capsys.readouterr().out)
    assert r["could_also_be"] and r["safest"] in {p["plan"] for p in r["plans"]} and r["safest_loses_at_most"] > 0
    cli.main(["strategy", "small=30/50@0.10", "large=44/50@0.80", "--by-hand", "2"])
    assert f"'{r['safest']}' risks the least" in capsys.readouterr().out
    cli.main(["strategy", "small=5/500@0.50", "large=490/500@0.80", "--by-hand", "50", "--json"])
    sure = json.loads(capsys.readouterr().out)   # settled: the best plan is the safe one, and nothing is lost
    assert not sure["could_also_be"] and sure["safest"] == sure["best"] and sure["safest_loses_at_most"] == 0


def test_no_plan_loses_less_than_the_one_named_where_it_is_not_the_best():
    a, b = st.parse("a=30/50@0.1"), st.parse("b=44/50@0.8")
    _, safest, most = st.across([a, b], 2.0, 0.0, 1.0)
    for pa in (a.low, a.rate, a.high):
        for pb in (b.low, b.rate, b.high):
            at = [a._replace(rate=pa), b._replace(rate=pb)]
            costs = {p["plan"]: st.total(p, 2.0, 0.0) for p in st.plans(at)}
            assert costs[safest] - min(costs.values()) <= most + 1e-9
