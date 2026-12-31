"""`fields`: two document readers against the right answers, value by value."""
import json
from decimal import Decimal

import pytest

from margin_referee import cli, fields


def folder(tmp_path, name, **docs):
    d = tmp_path / name
    d.mkdir()
    for doc, x in docs.items():
        (d / f"{doc}.json").write_text(json.dumps(x))
    return str(d)


def lines(tmp_path, name, *rows):
    p = tmp_path / name
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(p)


def run(capsys, *args):
    code = cli.main(["fields", *args, "--json"])
    return code, json.loads(capsys.readouterr().out or "null")


@pytest.mark.parametrize("want,got,mark", [
    (Decimal("41.50"), "41.5", "right"), ("1,200.00", 1200, "right"), ("Pine  Mill", " Pine Mill", "right"), (None, "", "right"), ([], None, "right"),
    (0, "0.00", "right"), (0, None, "missing"), (0, "", "missing"), (False, None, "missing"), ("007", 7, "wrong"), ("007", "7", "wrong"),
    ("12,34", 1234, "wrong"), (True, 1, "wrong"), (1, True, "wrong"), ("Pine Mill", "pine mill", "wrong"), ("2027-03-09", "2027-03-19", "wrong"),
    (None, 0, "made up"), (None, "none", "made up"), (-5, "-5.0", "right"), (5, -5, "wrong"), (Decimal("0.1"), Decimal("0.10000000000000001"), "wrong"),
    ("x", "   ", "missing")])
def test_marks(want, got, mark):
    assert fields.mark(want, got) == mark


def test_one_bill_broken_and_one_fixed_is_named_though_the_totals_match(tmp_path, capsys):
    t = folder(tmp_path, "t", a={"total": 10}, b={"total": 20})
    o, n = folder(tmp_path, "o", a={"total": 10}, b={"total": 2}), folder(tmp_path, "n", a={"total": 1}, b={"total": 20})
    code, r = run(capsys, t, o, n)
    assert [x["documents_right"] for x in r["readers"]] == [1, 1]
    assert r["change"]["lost"] == [{"document": "a", "field": "total", "should_be": 10, "is_now": 1, "mark": "wrong"}] and r["change"]["won"] == 1
    assert code == r["exit"] == 2 and r["change"]["silent_now"] == ["a"]      # two bills can't prove anything
    assert run(capsys, t, o, n, "--strict")[0] == 1


def many(n, wrong=()):
    return [{"id": f"d{i}", "fields": {"total": 0 if i in wrong else i + 1}} for i in range(n)]


def test_the_exit_code_is_the_verdict_of_check(tmp_path, capsys):
    t, same = lines(tmp_path, "t", *many(150)), lines(tmp_path, "o", *many(150))
    assert run(capsys, t, same, lines(tmp_path, "n", *many(150)))[0] == 0
    assert run(capsys, t, same, lines(tmp_path, "w", *many(150, range(40))))[0] == 1


def test_strict_is_quiet_when_nothing_was_lost(tmp_path, capsys):
    t, o, n = (lines(tmp_path, x, *many(150, w)) for x, w in (("t", ()), ("o", (3,)), ("n", (3,))))
    assert run(capsys, t, o, n, "--strict")[0] == 0


def test_a_flagged_mistake_is_not_a_silent_one(tmp_path, capsys):
    t = lines(tmp_path, "t", {"id": 1, "fields": {"a": 1}}, {"id": 2, "fields": {"a": 1}})
    r = run(capsys, t, lines(tmp_path, "o", {"id": 1, "fields": {"a": 9}, "flagged": True}, {"id": 2, "fields": {"a": 9}}))[1]["readers"][0]
    assert r["documents_wrong_and_nobody_warned"] == ["2"] and r["documents_wrong_and_flagged"] == 1


def test_a_document_nobody_read_is_never_a_pass(tmp_path, capsys):
    t, o = lines(tmp_path, "t", *many(151)), lines(tmp_path, "o", *many(151))
    code, r = run(capsys, t, o, lines(tmp_path, "n", *many(150)))
    assert code != 0 and r["readers"][1]["documents_not_read"] == ["d150"]
    assert run(capsys, t, lines(tmp_path, "n1", *many(150)))[0] == 2


def test_lists_are_compared_and_extras_are_counted_not_judged(tmp_path, capsys):
    t = folder(tmp_path, "t", a={"lines": [{"d": "flour", "n": 1}, {"d": "salt", "n": 2}]})
    r = run(capsys, t, folder(tmp_path, "o", a={"lines": [{"d": "flour", "n": 1}], "note": "x"}))[1]["readers"][0]
    assert r["values"] == {"right": 2, "wrong": 0, "missing": 2, "made up": 0} and r["values_not_in_the_truth"] == 1


@pytest.mark.parametrize("bad", ["not json\n", '{"fields": {}}\n', '{"id": "a", "fields": [1]}\n', '{"id": "a"}\n', "",
                                 '{"id": "a", "fields": {"x": 1}}\n{"id": "a", "fields": {"x": 1}}\n',
                                 '{"id": "zz", "fields": {"x": 1}}\n', '{"id": "a", "fields": {"x": 1}, "flagged": "no"}\n'])
def test_a_file_it_cannot_use_is_refused_and_named(tmp_path, capsys, bad):
    t = lines(tmp_path, "t", {"id": "a", "fields": {"x": 1}})
    (tmp_path / "bad").write_text(bad)
    assert cli.main(["fields", t, str(tmp_path / "bad")]) == 3
    assert capsys.readouterr().err.startswith("fields: ")


def test_a_missing_file_is_refused(tmp_path, capsys):
    assert cli.main(["fields", str(tmp_path / "nope"), str(tmp_path / "nope")]) == 3


def one(tmp_path, capsys, want, got, *flags):
    t, o = lines(tmp_path, "t", {"id": 1, "fields": want}), lines(tmp_path, "o", {"id": 1, "fields": got})
    return run(capsys, t, o, *flags)[1]["readers"][0]


@pytest.mark.parametrize("want,got,made_up", [
    ({"lines": [{"a": 1}]}, {"lines": [{"a": 1}, {"a": 999}]}, 1), ({"lines": []}, {"lines": [{"a": 9}]}, 1), ({"due": None}, {"due": {"day": 3}}, 1),
    ({"lines": [[1]]}, {"lines": [[1, 2]]}, 1), ({"lines": [{"a": 1}]}, {"lines": [{"a": 1}, {"a": None}]}, 0)])
def test_a_row_the_right_answer_does_not_have_is_made_up(tmp_path, capsys, want, got, made_up):
    r = one(tmp_path, capsys, want, got)
    assert r["values"]["made up"] == made_up and r["documents_right"] == (0 if made_up else 1)


def test_a_new_name_inside_a_row_that_is_there_is_counted_and_not_judged(tmp_path, capsys):
    r = one(tmp_path, capsys, {"lines": [{"a": 1}]}, {"lines": [{"a": 1, "unit": "kg"}]})
    assert r["documents_right"] == 1 and r["values_not_in_the_truth"] == 1


def test_an_object_where_a_value_belongs_is_wrong(tmp_path, capsys):
    assert one(tmp_path, capsys, {"total": 5}, {"total": {"amount": 5}})["values"]["wrong"] == 1


def test_invented_rows_make_a_reader_worse(tmp_path, capsys):
    good = [{"id": i, "fields": {"lines": [{"n": 1}], "total": 5}} for i in range(200)]
    bad = [{**d, "fields": {**d["fields"], "lines": [{"n": 1}, {"n": 999}]}} if d["id"] < 30 else d for d in good]
    t, o, n = lines(tmp_path, "t", *good), lines(tmp_path, "o", *good), lines(tmp_path, "n", *bad)
    code, r = run(capsys, t, o, n)
    assert code == 1 and len(r["change"]["lost"]) == 30 and r["change"]["lost"][0]["field"] == "lines[2].n"
    code, r = run(capsys, t, n, o)
    assert r["change"]["lost"] == [] and r["change"]["won"] == 30


def test_names_with_dots_and_brackets_are_never_mixed_up(tmp_path, capsys):
    r = one(tmp_path, capsys, {"a.b": 1, "a": {"b": 2}, "x[1]": 1, "x": [2]}, {"a.b": 9, "a": {"b": 2}, "x[1]": 7, "x": [2]})
    assert r["values"] == {"right": 2, "wrong": 2, "missing": 0, "made up": 0}


def test_what_is_not_read_in_a_folder_is_said(tmp_path, capsys):
    t = folder(tmp_path, "t", a={"x": 1})
    (tmp_path / "t" / "B.JSON").write_text('{"x": 1}')
    (tmp_path / "t" / "more").mkdir()
    (tmp_path / "t" / "c.jsonl").write_text("{}")
    code, r = run(capsys, t, folder(tmp_path, "o", a={"x": 1}))
    assert code == 2 and r["readers"][0]["documents_not_read"] == ["B"] and list(r["not_read_as_documents"].values()) == [["c.jsonl", "more/"]]


def test_two_long_numbers_do_not_look_alike(tmp_path, capsys):
    t, o, n = ("0.1234567890123456789012345", "0.1234567890123456789012345", "0.1234567890123456789012346")
    for name, x in (("t", t), ("o", o), ("n", n)):
        (tmp_path / name).write_text('{"id": 1, "fields": {"x": %s, "big": 1e999999}}\n' % x)
    lost = run(capsys, *(str(tmp_path / x) for x in "ton"))[1]["change"]["lost"]
    assert len(lost) == 1 and lost[0]["should_be"] != lost[0]["is_now"]


@pytest.mark.parametrize("line,why", [('{"id": 1, "fields": {"v": 1, "v": 2}}', "twice"), ('{"id": 1, "fields": {"v": NaN}}', "NaN")])
def test_json_that_says_two_things_or_nothing_is_refused(tmp_path, capsys, line, why):
    (tmp_path / "t").write_text(line)
    assert cli.main(["fields", str(tmp_path / "t"), str(tmp_path / "t")]) == 3 and why in capsys.readouterr().err


@pytest.mark.parametrize("want,got,mark", [("caf\u00e9", "cafe\u0301", "right"), ("$41.50", Decimal("41.5"), "wrong"), ("1.234,50", Decimal("1234.5"), "wrong"),
                                           ("1e3", 1000, "wrong")])
def test_marks_people_ask_about(want, got, mark):
    assert fields.mark(want, got) == mark
