"""A spreadsheet in ``check``: read as a person means it, or stopped with the option to add. Never a guess."""
from argparse import Namespace
import json

import pytest

from margin_referee import cli, sheet


def run(tmp_path, capsys, old, new=None, *more, name="s.csv"):
    a = tmp_path / f"old-{name}"
    a.write_text(old) if isinstance(old, str) else a.write_bytes(old)
    args = ["check", str(a)]
    if new is not None:
        b = tmp_path / f"new-{name}"
        b.write_text(new) if isinstance(new, str) else b.write_bytes(new)
        args.append(str(b))
    capsys.readouterr()
    code = 0
    try:
        code = cli.main([*args, *more])
    except SystemExit as exc:
        code = exc.code
    got = capsys.readouterr()
    return code, (json.loads(got.out) if got.out.strip().startswith("{") else {}), got.err + str(code)


def rows(head, cells):
    return head + "\n" + "\n".join(cells) + "\n"


def two(head, good, bad, sep=","):
    """100 cases, 95 good, and the same with 20 of the good ones gone bad."""
    old = rows(head, [f"c{i}{sep}q {i}{sep}{good if i >= 5 else bad}" for i in range(100)])
    return old, rows(head, [f"c{i}{sep}q {i}{sep}{good if i >= 25 else bad}" for i in range(100)])


@pytest.mark.parametrize("head, good, bad, more, sep", [
    ("id,question,passed", "yes", "no", [], ","), ("Nr;Frage;Ergebnis", "bestanden", "nicht bestanden", [], ";"),
    ("id,question,score", "0,9".replace(",", "."), "0.2", ["--threshold", "0.8"], ","),
    ("id;question;score", "0,9", "0,2", ["--threshold", "0.8"], ";"), ("id,question,stars", "5", "2", ["--threshold", "4"], ","),
    ("id,question,Client OK?", "Green", "Red", ["--pass-words", "green", "--fail-words", "Red"], ","),
    ("id,question,hallucinated", "no", "yes", ["--lower-is-better"], ","),
    ("id,question,error rate", "0.1", "0.7", ["--lower-is-better", "--threshold", "0.3"], ","),
])
def test_a_sheet_gets_the_verdict_a_person_would_expect(tmp_path, capsys, head, good, bad, more, sep):
    old, new = two(head, good, bad, sep)
    code, v, said = run(tmp_path, capsys, old, new, "--scorer", head.split(sep)[2], *more)
    assert (code, v["decision"], v["baseline_passed"], v["candidate_passed"], v["cases"]) == (1, "do_not_ship", 95, 75, 100), said


@pytest.mark.parametrize("head, good, bad, says", [
    ("id,question,hallucinated", "yes", "no", "--lower-is-better"), ("id,question,risk score", "1", "0", "--higher-is-better"),
    ("id,question,Bug found", "correct", "incorrect", "--lower-is-better"), ("id,question,stars", "5", "2", "Add --threshold N"),
    ("id,question,score", "0.9", "0.2", "Add --threshold N"), ("id,question,Client OK?", "Green", "Red", "--pass-words"),
    ("a,b,passed", "yes", "no", "--id-column"),
])
def test_what_is_not_plain_stops_and_names_the_option(tmp_path, capsys, head, good, bad, says):
    old, new = two(head, good, bad)
    code, v, said = run(tmp_path, capsys, old, new, "--scorer", head.split(",")[2])
    assert code == 3 or says in said
    assert says in said and not v


def test_one_sheet_with_a_column_for_each_version(tmp_path, capsys):
    sheet_ = rows("id,today,new model", [f"c{i},yes,{'yes' if i >= 20 else 'no'}" for i in range(100)])
    code, v, said = run(tmp_path, capsys, sheet_, None, "--scorer", "today", "--candidate-scorer", "new model", "--higher-is-better")
    assert (code, v["baseline_passed"], v["candidate_passed"]) == (1, 100, 80), said
    assert v["read_as"] == '"today" against "new model"'
    mixed = rows("id,correct,hallucinated", ["1,yes,no", "2,no,yes"])
    assert "may not measure the same thing" in run(tmp_path, capsys, mixed, None, "--scorer", "correct", "--candidate-scorer", "hallucinated")[2]


def test_pass_or_fail_is_not_compared_with_stars_and_a_workbook_is_named(tmp_path, capsys):
    old = rows("id,score", ["1,pass", "2,fail", "3,pass"])
    assert "above 1" in run(tmp_path, capsys, old, rows("id,score", ["1,5", "2,4", "3,2"]), "--scorer", "score", "--threshold", "4")[2]
    assert "Excel workbook" in run(tmp_path, capsys, b"PK\x03\x04", b"PK\x03\x04", "--scorer", "a")[2]
    assert 'has no column "nope". It has: id, score' in run(tmp_path, capsys, old, old + "4,pass\n", "--scorer", "nope")[2]


def test_a_part_score_in_json_is_said_to_count_as_a_fail(tmp_path, capsys):
    line = [json.dumps({"id": f"c{i}", "scores": {"s": 0.85}}) for i in range(30)]
    said = run(tmp_path, capsys, "\n".join(line), "\n".join(line) + "\n", "--scorer", "s", name="r.jsonl")[2]
    assert "60 scores lie between 0 and 1 and count as fails" in said and "--threshold" in said
    assert "count as fails" not in run(tmp_path, capsys, "\n".join(line), "\n".join(line) + "\n", "--scorer", "s", "--threshold", "0.8", name="r.jsonl")[2]


def test_titles_totals_repeats_of_the_names_and_old_encodings():
    text = "Eval, March\n\n,,\nid,question,passed\n1,\"a, b\",yes\nid,question,passed\n2,\"line\nbreak\",no\nTotal,,1/2\n"
    got, commas = sheet.rows_of(text)
    assert [r["id"] for r in got] == ["1", "2"] and not commas and got[1]["question"] == "line\nbreak"


@pytest.mark.parametrize("bad, says", [
    (b"", "no row"), (b"just words", "no row"), (b"id,passed\n1,\"yes\n2,no\n", "quote mark"), (b"id,passed\n", "no rows under"),
    (b"id,passed,passed\n1,yes,no\n", 'called "passed"'), (b"id,passed\n1,yes,oops,x\n2,no\n", "more cells"), (b"\x00\x01\x02,\x00\n\x00,\x01", "")])
def test_a_bad_sheet_is_a_sentence(tmp_path, capsys, bad, says):
    code, v, said = run(tmp_path, capsys, bad, bad, "--scorer", "passed")
    assert not v and says in said and "Traceback" not in said


def test_a_very_long_answer_is_no_trouble(tmp_path, capsys):
    long = "x" * 300_000
    old = rows("id,answer,passed", [f"{i},{long if i == 1 else 'a'},yes" for i in range(40)])
    assert run(tmp_path, capsys, old, old + "40,a,yes\n", "--scorer", "passed")[1]["cases"] == 40


@pytest.mark.parametrize("more", [["--lower-is-better"], ["--higher-is-better"], ["--pass-words", "a"], ["--id-column", "id"], ["--candidate-scorer", "s"]])
def test_an_option_only_a_sheet_reads_is_refused_elsewhere(tmp_path, capsys, more):
    """--lower-is-better on JSON lines was ignored, and "hallucinated" going from 30 to 270 of 300 held up."""
    line = lambda n: "\n".join(json.dumps({"id": f"c{i}", "scores": {"s": float(i < n)}}) for i in range(300))  # noqa: E731
    code, v, said = run(tmp_path, capsys, line(30), line(270), "--scorer", "s", *more, name="r.jsonl")
    assert not v and more[0] in said and "spreadsheet" in said


def test_a_mark_that_was_not_used_or_settles_nothing_is_said(tmp_path, capsys):
    old, new = two("id,question,passed", "yes", "no")
    _, v, said = run(tmp_path, capsys, old, new, "--scorer", "passed", "--threshold", "4")
    assert "--threshold was not used" in said and v["read_as"] == '"passed"'
    old, new = two("id,question,stars", "5", "2")
    _, v, said = run(tmp_path, capsys, old, new, "--scorer", "stars", "--threshold", "0.5")
    assert v and "at 0.5 every case on both sides passes, so this says nothing of changes above that mark" in said


def test_words_left_out_repeats_and_mixed_scales_are_said(tmp_path, capsys):
    old, new = two("id,question,Client OK?", "Green", "Red")
    assert "5 rows say Red, which is in neither" in run(tmp_path, capsys, old, new, "--scorer", "Client OK?", "--pass-words", "Green")[2]
    assert "cannot mean both" in run(tmp_path, capsys, old, new, "--scorer", "Client OK?", "--pass-words", "green", "--fail-words", "Green")[2]
    old, new = two("id,question,passed", "yes", "no")
    assert "1 rows repeat a case" in run(tmp_path, capsys, old + "c1,q 1,no\n", new, "--scorer", "passed")[2]
    mixed = rows("id,score", ["1,85%", "2,90", "3,10%"])
    assert "both percentages and plain numbers" in run(tmp_path, capsys, mixed, mixed + "4,5\n", "--scorer", "score", "--threshold", "80")[2]


def test_a_topic_column_is_told_and_a_critical_one_nobody_has_is_said(tmp_path, capsys):
    names = ["Returns", "Delivery"]
    old = rows("No.,Customer question,Topic,score", [f"{i},q {i},{names[i % 2]},pass" for i in range(100)])
    new = rows("No.,Customer question,Topic,score", [f"{i},q {i},{names[i % 2]},{'fail' if i % 2 == 0 and i < 50 else 'pass'}" for i in range(100)])
    _, v, said = run(tmp_path, capsys, old, new, "--scorer", "score")
    assert "By group: Returns 25 lost, 0 fixed of 50 (PROVEN WORSE); Delivery 0 lost, 0 fixed of 50" in said
    assert "carry no question" not in said   # "Customer question" is one
    said = run(tmp_path, capsys, old, new, "--scorer", "score", "--critical", "Topic")[2]
    assert "No case is in Topic, which --critical names" in said and "The groups here: Delivery, Returns" in said


def test_one_column_is_not_compared_with_itself(tmp_path, capsys):
    one = rows("id,passed", ["1,yes", "2,no"])
    _, v, said = run(tmp_path, capsys, one, None, "--scorer", "passed", "--candidate-scorer", "passed")
    assert not v and "nothing to compare" in said


def test_a_person_at_a_terminal_reads_the_answer_and_a_program_gets_the_json(tmp_path, capsys, monkeypatch):
    old, new = two("id,question,passed", "yes", "no")
    assert run(tmp_path, capsys, old, new, "--scorer", "passed")[1]["decision"] == "do_not_ship"
    monkeypatch.setattr("sys.stdout.isatty", lambda: True, raising=False)
    _, v, said = run(tmp_path, capsys, old, new, "--scorer", "passed")
    assert not v and "add --json" in said and "GOT WORSE" in said.upper()
    assert run(tmp_path, capsys, old, new, "--scorer", "passed", "--json")[1]["decision"] == "do_not_ship"


def test_a_topic_says_how_many_of_its_cases_had_no_answer(tmp_path, capsys):
    old = rows("id,topic,passed", [f"{i},{'AB'[i % 2]},yes" for i in range(100)])
    new = rows("id,topic,passed", [f"{i},{'AB'[i % 2]},{'n/a' if i % 2 and i < 60 else 'yes'}" for i in range(100)])
    said = run(tmp_path, capsys, old, new, "--scorer", "passed")[2]
    assert "B 0 lost, 0 fixed of 20 (30 more had no answer)" in said and "A 0 lost, 0 fixed of 50" in said


def test_a_group_that_blocks_is_shown_and_half_labelled_cases_are_said(tmp_path, capsys):
    """--critical was enforced on a file where only some cases had a group, and the screen said nothing of it."""
    def side(name, bad, rest=None):
        (tmp_path / name).write_text("".join(json.dumps(
            {"input": {"task": i}, "scores": {"ok": int(not (i % 5 == 0 and i < bad))},
             **({"metadata": {"segment": s}} if (s := "edited" if i % 5 == 0 else rest) else {})}) + "\n" for i in range(200)))
        return str(tmp_path / name)

    def said(*extra, rest=None):
        cli.main(["check", side("a.jsonl", 0, rest), side("b.jsonl", 100, rest), "--scorer", "ok", *extra])
        return capsys.readouterr().err
    assert '160 cases have no group, so no group was judged on its own. Give the rest one too, such as "other"' in said()
    out = said("--critical", "edited")
    assert "By group: edited 20 lost, 0 fixed of 40 (PROVEN WORSE)" in out and "160 cases have no group. Give" in out
    out = said(rest="other")
    assert "other 0 lost, 0 fixed of 160" in out and "no group" not in out


def test_a_case_that_starts_with_a_totals_word_is_kept():
    ids = lambda text: [r["id"] for r in sheet.rows_of(text)[0]]  # noqa: E731
    for name in ("sum-01", "sum_1", "mean 3", "total-refund", "sum of two numbers", "sum of numbers v1", "overall flow", "sum.1", "sum/1", "mean:x",
                 "total#1", "sum (case 1)", "average of averages"):
        for score in ("0", "1", "fail", "pass", "0.8", "Green", "4"):
            assert ids(f"id,passed\na,1\n{name},{score}\n") == ["a", name], (name, score)
    for name in ("sum", "mean", "Overall", "average"):   # a calculator's own test names, and a blank result
        for score in ("0", "1", "pass", "FALSE", ""):
            assert ids(f"id,passed\na,1\n{name},{score}\n") == ["a", name], (name, score)


def test_a_sheets_own_totals_are_left_out_and_said():
    for last in ("Total,41/50", "TOTAL:,41", "Average,0.82", "Sum,3", "Grand total:,3", "Overall score,82%", "Total passed: 41,", "Totals (n=50),41",
                 ",Total 41/50", "Average pass rate,0.9", "Total 41/50,", "Gesamt,41"):
        said = []
        got = sheet.rows_of(f"id,passed\na,1\nb,0\n{last}\n", "s.csv", said)[0]
        assert [r["id"] for r in got] == ["a", "b"], last
        assert len(said) == 1, last
    said = []
    assert len(sheet.rows_of("id,passed\na,1\nTotal,41/50\nAverage,82%\n", "s.csv", said)[0]) == 1 and said == ["Total", "Average"]


def test_the_same_footer_in_both_files_is_never_a_case_in_one(tmp_path, capsys):
    """A sheet's =SUM and =AVERAGE: where every case passed, "Average" is 1, which looks like a pass."""
    def go(lost, foot, name="id"):
        paths = []
        for n in (0, lost):
            p = tmp_path / f"{n}-{len(paths)}.csv"
            rows = [f"c{i},{int(i >= n)}" for i in range(300)]
            p.write_text("\n".join([f"{name},passed", *rows, *[f(300 - n) for f in foot]]))
            paths.append(str(p))
        code = cli.main(["check", *paths, "--scorer", "passed", "--short"])
        return code, capsys.readouterr()
    average, total = (lambda k: f"Average,{round(k / 300, 4) if k < 300 else 1}"), (lambda k: f"Total,{k}")
    for foot in ([average], [total, average], [total], [average, total]):
        for name in ("id", "question", "prompt"):
            assert [go(n, foot, name)[0] for n in (2, 0, 40)] == [0, 0, 1], (foot, name)
    assert "a total in the other file" in "".join(go(2, [average])[1])
    calculator = [lambda k: "sum,1", lambda k: f"mean,{int(k == 300)}"]   # its own test names, one of them lost
    assert "302 cases: 0 passed before" in go(0, calculator)[1].out
    assert "2 passed before and fail now" in (out := go(1, calculator)[1].out) or "2 of 302" in out   # c0 and "mean"


def test_a_line_without_the_id_or_question_every_case_has_is_a_footer():
    for head, case, foot in (("id,question,passed", "c{0},q{0},1", ",Average,1"), ("question,id,passed", "q{0},c{0},1", "Average,,1"),
                             ("id,question,passed", "c{0},q{0},1", "Total,,1"), ("id,question,passed", "c{0},q{0},1", "Overall,,pass")):
        rows = [head, *[case.format(i) for i in range(4)], foot]
        left = []
        assert len(sheet.rows_of("\n".join(rows), "s", left)[0]) == 4 and len(left) == 1, foot
    left = []   # a case called "mean" with its question, and one with an empty result
    text = "id,question,passed\na,q1,1\nmean,q2,1\nsum,q3,\n"
    assert len(sheet.rows_of(text, "s", left)[0]) == 3 and not left


def test_a_row_number_still_names_the_case_and_the_id_column_is_mentioned(tmp_path):
    p = tmp_path / "s.csv"
    p.write_text("row,id,passed\n1,b,1\n2,a,0\n")
    a = Namespace(id_column=None, higher_is_better=False, lower_is_better=False, pass_words="", fail_words="")
    said = []
    got, _ = sheet.side(str(p), "passed", a, None, said)
    assert [e["id"] for e in got] == ["1", "2"] and any("--id-column id" in x for x in said)
    p.write_text("test,id,passed\nx,b,1\ny,a,0\n")
    said = []
    assert [e["id"] for e in sheet.side(str(p), "passed", a, None, said)[0]] == ["x", "y"] and not said
