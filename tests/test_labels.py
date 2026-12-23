"""`check --labels`: the verdict split by labels another tool already gave the cases."""
import json
import random

import pytest

from margin_referee import cli, experiments, labels, openai_evals

N = 600


def ev(side, fails=()):
    return [{"span_id": f"{side}{i}", "root_span_id": f"{side}{i}", "origin": {"id": f"r{i}"},
             "input": i, "scores": {"s": 0 if i in fails else 1}} for i in range(N)]


KIND = {f"r{i}": "email" if i < 60 else "lookup" for i in range(N)}


def test_a_change_that_looks_close_overall_is_proven_worse_on_one_kind_of_request():
    lost = range(20)
    plain = experiments.compare(ev("b"), ev("c", lost), scorer="s")
    v = experiments.compare(ev("b"), ev("c", lost), scorer="s", labels=KIND)
    assert plain["decision"] == "not_enough_evidence" and not plain["segments"]
    assert v["decision"] == "do_not_ship" and v["quality"] == "worse_in_segment"
    assert [s["segment"] for s in v["segments"] if s["worse"]] == ["email"]
    assert v["split_route"]["ship_in"] == ["lookup"]
    assert v["labels"] == {"labelled": N, "unlabelled": 0, "labels_not_used": 0}


def test_a_label_file_may_cover_more_than_these_runs_and_says_what_it_used():
    v = experiments.compare(ev("b"), ev("c"), scorer="s",
                            labels={"r1": "a", "r2": "b", "elsewhere": "a"})
    assert v["labels"] == {"labelled": 2, "unlabelled": N - 2, "labels_not_used": 1}
    with pytest.raises(LookupError, match="none of the 1 labelled"):
        experiments.compare(ev("b"), ev("c"), scorer="s", labels={"typo": "a"})


def test_two_labels_for_one_case_are_refused_as_a_label_on_the_answer():
    with pytest.raises(ValueError, match="describes the question"):
        labels.read('{"case": "c", "label": "done"}\n{"case": "c", "label": "failed"}')
    assert labels.read('{"case": 7, "label": "x"}\n{"case": 7, "label": "x"}') == {"7": "x"}
    for bad in ('{"case": "c"}', "x", '{"case": "c", "label": " "}', ""):
        with pytest.raises(ValueError):
            labels.read(bad)


def test_the_cli_reads_the_file_and_refuses_one_that_matches_nothing(tmp_path, capsys):
    for n, rows in (("b", ev("b")), ("c", ev("c", range(20)))):
        (tmp_path / n).write_text(json.dumps(rows))
    f = tmp_path / "l.jsonl"
    f.write_text("".join(json.dumps({"case": c, "label": k}) + "\n" for c, k in KIND.items()))
    argv = ["check", str(tmp_path / "b"), str(tmp_path / "c"), "--scorer", "s", "--labels", str(f)]
    assert cli.main(argv) == 1
    assert "email" in json.loads(capsys.readouterr().out)["why"]
    f.write_text('{"case": "typo", "label": "x"}')
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 3 and "--labels: none of the 1" in capsys.readouterr().err


def test_the_suite_is_compared_with_real_traffic_and_the_mix_never_decides(tmp_path, capsys):
    for n, rows in (("b", ev("b")), ("c", ev("c", range(5)))):
        (tmp_path / n).write_text(json.dumps(rows))
    kind = {f"r{i}": "email" if i < 60 else "refund" if i < 63 else "lookup" for i in range(N)}
    (tmp_path / "l").write_text("".join(json.dumps({"case": c, "label": k}) + "\n"
                                        for c, k in kind.items()))
    (tmp_path / "t").write_text(json.dumps({"email": 600, "lookup": 300, "refund": 80,
                                            "complaint": 20}))
    argv = ["check", str(tmp_path / "b"), str(tmp_path / "c"), "--scorer", "s",
            "--labels", str(tmp_path / "l")]
    code = cli.main(argv)
    plain = json.loads(capsys.readouterr().out)
    assert cli.main([*argv, "--traffic", str(tmp_path / "t")]) == code
    out = capsys.readouterr()
    v = json.loads(out.out)
    assert v["decision"] == plain["decision"]
    mix = v["labels"]["traffic"]
    assert mix["barely_tested"] == ["refund"] and mix["labels"][0] == {
        "label": "email", "cases": 60, "suite_share": 0.1, "traffic_share": 0.6}
    assert {r["label"]: r["cases"] for r in mix["labels"]}["complaint"] == 0
    # 5 of 60 emails lost, and email is 600 of the 980 the suite covers at all
    assert v["weighted"]["candidate_pass_rate"] == pytest.approx(1 - 600 / 980 * 5 / 60, abs=1e-3)
    assert "refund is 8% of traffic and has 3 case(s)" in out.err
    assert "Weighted by the 98% of your traffic this suite tests" in out.err


def test_traffic_is_refused_without_labels_or_when_it_is_not_counts(tmp_path, capsys):
    (tmp_path / "b").write_text(json.dumps(ev("b")))
    (tmp_path / "t").write_text("{}")
    with pytest.raises(SystemExit) as exc:
        cli.main(["check", str(tmp_path / "b"), str(tmp_path / "b"), "--scorer", "s",
                  "--traffic", str(tmp_path / "t")])
    assert exc.value.code == 3 and "needs --labels" in capsys.readouterr().err
    for bad in ("{}", "[1]", '{"a": -1}', '{"a": "x"}', '{"a": 0}', '{"a": true}'):
        with pytest.raises(ValueError):
            labels.read_traffic(bad)


def test_other_pass_marks_are_reported_and_never_change_the_decision(tmp_path, capsys):
    def side(name, score):
        return [{**e, "scores": {"s": score}} for e in ev(name)]
    (tmp_path / "b").write_text(json.dumps(side("b", 0.95)))
    (tmp_path / "c").write_text(json.dumps(side("c", 0.8)))
    argv = ["check", str(tmp_path / "b"), str(tmp_path / "c"), "--scorer", "s"]
    assert cli.main([*argv, "--threshold", "0.7", "--also-at", "0.5,0.9"]) == 0
    v = json.loads(capsys.readouterr().out)
    assert [r["decision"] for r in v["pass_marks"]["at"]] == ["ship", "ship", "do_not_ship"]
    assert not v["pass_marks"]["agree"] and "got worse at 0.9" in v["why"]
    assert cli.main([*argv, "--threshold", "0.7", "--also-at", "0.6"]) == 0
    assert "the same answer at every pass mark" in json.loads(capsys.readouterr().out)["why"]
    for bad in ("x", "nan", "0.7"):
        with pytest.raises(SystemExit) as exc:
            cli.main([*argv, "--threshold", "0.7", "--also-at", bad])
        assert exc.value.code == 3


# what the reviewer broke (2026-12-23)
def with_segments(rows, segment):
    return [{**e, "metadata": {"segment": segment(i)}} for i, e in enumerate(rows)]


def test_labels_never_clear_a_segment_the_source_already_proves_worse():
    def refund(i):
        return "refund" if i < 20 else "other"
    b, c = with_segments(ev("b"), refund), with_segments(ev("c", range(8)), refund)
    plain = experiments.compare(b, c, scorer="s")
    assert plain["decision"] == "do_not_ship" and plain["quality"] == "worse_in_segment"
    for given in ({f"r{i}": "xy"[i % 2] for i in range(N)}, {"r100": "x"}):
        v = experiments.compare(b, c, scorer="s", labels=given)
        assert v["decision"] == "do_not_ship" and "refund" in v["why"]
        assert "refund" in [s["segment"] for s in v["segments"]]
    v = experiments.compare(b, c, scorer="s", critical=("refund",),
                            labels={f"r{i}": "xy"[i % 2] for i in range(N)})
    assert v["decision"] == "do_not_ship" and "0 case(s)" not in v["why"]


def test_no_labels_on_any_result_ever_make_the_answer_better():
    from margin_referee.labels import _WORST
    rng = random.Random(7)
    seen = set()
    for _ in range(150):
        lost = rng.sample(range(N), rng.choice([0, 1, 5, 12, 40]))
        cut = rng.choice([0, 15, 60, 300])
        def segment(i, cut=cut):
            return "" if not cut else "a" if i < cut else "b"
        b, c = with_segments(ev("b"), segment), with_segments(ev("c", set(lost)), segment)
        kw = dict(scorer="s", candidates=rng.choice([1, 3]),
                  critical=rng.choice([(), ("a",), ("L0",)]) if cut else ())
        given = {f"r{i}": f"L{rng.randrange(3)}" for i in range(N) if rng.random() < 0.9}
        without = experiments.compare(b, c, **{**kw, "critical": tuple(
            x for x in kw["critical"] if x != "L0")})
        v = experiments.compare(b, c, labels=given, **kw)
        assert _WORST.index(v["decision"]) <= _WORST.index(without["decision"]), (cut, len(lost))
        seen.add((without["decision"], v["decision"]))
    assert len(seen) >= 3, seen


def test_a_rate_is_never_called_your_real_mix_when_part_of_it_was_not_tested(tmp_path, capsys):
    for n, rows in (("b", ev("b")), ("c", ev("c", range(5)))):
        (tmp_path / n).write_text(json.dumps(rows))
    (tmp_path / "l").write_text("".join(json.dumps({"case": f"r{i}", "label": "look_up"}) + "\n"
                                        for i in range(N)))
    (tmp_path / "t").write_text('{"look_up": 100, "send_money": 900}')
    cli.main(["check", str(tmp_path / "b"), str(tmp_path / "c"), "--scorer", "s", "--labels",
              str(tmp_path / "l"), "--traffic", str(tmp_path / "t")])
    out = capsys.readouterr()
    v = json.loads(out.out)
    assert "Weighted by the 10% of your traffic this suite tests" in out.err
    assert "of the 10% of your traffic this suite tests" in v["why"]
    with pytest.raises(ValueError, match="too large"):
        labels.read_traffic('{"a": 1e308, "b": 1e308}')


def items(score, **extra):
    return [{"object": "eval.run.output_item", "run_id": "run", "status": "pass",
             "datasource_item": {"q": i}, "results": [{"name": "s", "score": score, **extra}]}
            for i in range(N)]


@pytest.mark.parametrize("said", [True, False])
def test_a_mark_that_was_never_applied_is_refused_not_reported_as_agreeing(tmp_path, capsys, said):
    (tmp_path / "b").write_text(json.dumps(items(0.95, passed=said)))
    (tmp_path / "c").write_text(json.dumps(items(0.61, passed=said)))
    argv = ["check", str(tmp_path / "b"), str(tmp_path / "c"), "--source", "openai-evals",
            "--scorer", "s", "--threshold", "0.5", "--also-at", "0.9"]
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 3 and "say pass or fail themselves" in capsys.readouterr().err


def test_a_measured_judge_does_not_wipe_the_words_about_the_pass_mark(tmp_path, capsys):
    (tmp_path / "b").write_text(json.dumps(items(0.95, type="score_model")))
    (tmp_path / "c").write_text(json.dumps(items(0.61, type="score_model")))
    assert openai_evals.graded_by(items(1, type="score_model"), "s") == "model_judge"
    assert cli.main(["check", str(tmp_path / "b"), str(tmp_path / "c"), "--source",
                     "openai-evals", "--scorer", "s", "--threshold", "0.5", "--also-at", "0.9",
                     "--judge-tpr", "0.95", "--judge-tnr", "0.95"]) == 0
    v = json.loads(capsys.readouterr().out)
    assert not v["pass_marks"]["agree"] and "got worse at 0.9" in v["why"]


def deepeval(fails=(), segment=None):
    return json.dumps({"testRunData": {"testCases": [
        {"name": f"t{i}", "input": f"q{i}", **({"metadata": {"segment": segment(i)}} if segment
                                               else {}),
         "metricsData": [{"name": "s", "success": i not in fails, "score": 1.0}]}
        for i in range(N)]}})


def test_flagged_runs_labels_and_a_measured_judge_together_never_ship_what_one_split_refuses(
        tmp_path, capsys):
    """DeepEval is graded by a model, so each split first reads "not trusted" and the measured
    numbers lift it afterwards. The split kept must be the one the flagged runs still hold back."""
    rng = random.Random(11)
    held = shipped = 0
    for n in range(25):
        lab = {f"q{i}": "L" if i < 20 else "M" for i in range(N)}
        bad = rng.sample(range(20), rng.choice([0, 2, 8]))
        lost = rng.sample(range(20, N), rng.choice([0, 1]))
        (tmp_path / "l").write_text("".join(json.dumps({"case": c, "label": k}) + "\n"
                                            for c, k in lab.items()))
        (tmp_path / "f").write_text("".join(json.dumps({"case": f"q{i}", "side": "candidate"})
                                            + "\n" for i in bad or [0]))
        code = {}
        for name, segment in (("own", lambda i: "AB"[i % 2]), ("none", None)):
            (tmp_path / "b").write_text(deepeval(segment=segment))
            (tmp_path / "c").write_text(deepeval(lost, segment))
            code[name] = cli.main(["check", str(tmp_path / "b"), str(tmp_path / "c"), "--source",
                                   "deepeval", "--labels", str(tmp_path / "l"), "--flagged",
                                   str(tmp_path / "f"), "--judge-tpr", "0.95", "--judge-tnr",
                                   "0.95"])
            capsys.readouterr()
        # segments the files carry can hold a change back, never clear what the labels refuse
        assert not (code["own"] == 0 and code["none"] != 0), (n, len(bad), lost)
        held, shipped = held + (code["none"] != 0), shipped + (code["own"] == 0)
    assert held and shipped, (held, shipped)


def test_a_second_scorer_that_ships_only_on_flagged_runs_holds_the_change_back(tmp_path, capsys):
    """Found by the reviewer: on a model-graded source the second scorer's verdict is held for the
    judge first, so what the flagged runs do to it was never compared."""
    # 20 cases fail s on both runs and pass s2 on both; their candidate runs are flagged. Counted
    # as failed they change nothing under s and are 20 new losses under s2
    rows = [{**r, "results": [{"name": "s", "score": 0.0 if i < 20 else 1.0, "type": "score_model"},
                              {"name": "s2", "score": 1.0, "type": "score_model"}]}
            for i, r in enumerate(items(1))]
    for n in "bc":
        (tmp_path / n).write_text(json.dumps(rows))
    (tmp_path / "f").write_text("".join(
        json.dumps({"case": json.dumps({"q": i}, sort_keys=True), "side": "candidate"}) + "\n"
        for i in range(20)))
    argv = ["check", str(tmp_path / "b"), str(tmp_path / "c"), "--source", "openai-evals",
            "--scorer", "s", "--second-scorer", "s2", "--judge-tpr", "0.95", "--judge-tnr", "0.95"]
    without = cli.main(argv)
    capsys.readouterr()
    code = cli.main([*argv, "--flagged", str(tmp_path / "f")])
    v = json.loads(capsys.readouterr().out)
    assert without == 0 and code == 2, (without, code, v["why"])
    assert not v["second_judge"]["same_decision"]
