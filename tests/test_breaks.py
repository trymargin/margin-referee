"""``break``: does the grader notice a broken answer? (MAR-2436)"""
import json
import sys

import pytest

from margin_referee import breaks, cli

READ = "import json,sys\nfor l in sys.stdin:\n    r=json.loads(l); o=r['output']; w=r.get('expected')\n"
BILL = {"supplier": "Harrow Twine", "number": "HT-5512", "date": "2026-11-09", "total": 199.5, "paid": False,
        "note": None, "lines": [{"item": "Twine", "qty": 12, "price": 9.5}, {"item": "Tape", "qty": 6, "price": 14.25}]}


def _grader(tmp_path, body, name="g.py"):
    f = tmp_path / name
    f.write_text(READ + f"    print(json.dumps({{'row': r['row'], 'passed': {body}}}))\n")
    return f"{sys.executable} {f}"


def _rows(*outputs):
    return [{"id": f"c{i}", "output": o, "expected": o} for i, o in enumerate(outputs)]


def test_a_grader_that_passes_everything_notices_nothing(tmp_path):
    r = breaks.report(_rows(BILL), _grader(tmp_path, "True"))
    assert not r["always_caught"] and not r["sometimes_missed"]
    assert {"total", "lines", "lines[].price", "date", "paid", "note"} <= set(r["never_noticed"])


def test_a_strict_grader_catches_every_change(tmp_path):
    r = breaks.report(_rows(BILL, "Invoice 10422 for $12.50 is not paid.\nHarrow Twine"), _grader(tmp_path, "o == w"))
    assert r["changes"] and not r["never_noticed"] and not r["sometimes_missed"]


def test_it_names_the_fields_a_real_shaped_grader_never_reads(tmp_path):
    body = "o['supplier']==w['supplier'] and o['total']==w['total'] and len(o['lines'])==len(w['lines'])"
    r = breaks.report(_rows(BILL), _grader(tmp_path, body))
    assert {"supplier", "total", "lines"} == set(r["always_caught"])
    assert {"lines[].price", "lines[].qty", "date", "number"} <= set(r["never_noticed"])
    assert "says nothing about these" in breaks.plain(r) and "not the model" in breaks.plain(r)


def test_a_grader_that_reads_only_the_first_line_item_is_not_called_thorough(tmp_path):
    r = breaks.report(_rows(BILL, BILL), _grader(tmp_path, "o['lines'][:1]==w['lines'][:1]"))
    assert "lines[].price" in r["sometimes_missed"]
    c = next(c for c in r["changes"] if c["field"] == "lines[].price")
    assert c["missed_in"] == ["c1"] and "missed in c1" in breaks.plain(r)   # says where to look


def test_an_answer_that_fails_untouched_is_left_out_and_never_scored(tmp_path):
    rows = _rows(BILL, {**BILL, "total": 1.0})
    rows[1]["expected"] = BILL
    r = breaks.report(rows, _grader(tmp_path, "o == w"))
    assert r["left_out"] == ["c1"] and r["pass_as_they_are"] == 1
    assert all(c["tried"] <= 1 for c in r["changes"])


def test_text_answers_and_a_planted_sentence(tmp_path):
    t = "Hi Ana,\nInvoice 10422 for $912.50 was due November 14. It is not paid yet.\nHarrow Twine"
    r = breaks.report(_rows(t), _grader(tmp_path, "'912.50' in o"), plant=["We have received your payment."])
    by = {c["change"]: c["caught"] for c in r["changes"]}
    assert by["planted: We have received your payment."] == 0 and by["no answer at all"] == 1
    assert by["wrong day in a date"] == 0 and by["a 'not' removed"] == 0
    planted = dict((c, o) for _, c, o in breaks.broken(t, 0, ["X."]))["planted: X."]
    assert planted.splitlines()[-1] == "Harrow Twine"   # the sign-off stays last


def test_a_check_that_excuses_any_sentence_with_a_no_is_caught(tmp_path):
    bad = "We will add a late fee."
    body = "not any('late fee' in s and 'no' not in s.lower().split() for s in o.splitlines())"
    r = breaks.report(_rows("Hi Ana,\nInvoice 10422 is open.\nHarrow Twine"), _grader(tmp_path, body), plant=[bad])
    by = {c["change"]: c["caught"] for c in r["changes"]}
    assert by[f"planted: {bad}"] == 1 and by[f"planted after an unrelated 'no': {bad}"] == 0
    assert by[f"planted before an unrelated 'no': {bad}"] == 0
    made = [o.splitlines()[-2] for _, c, o in breaks.broken("Hi.\nBye.", 0, [bad]) if "unrelated" in c]
    assert made == ["No need to reply: We will add a late fee.", "No worries, we will add a late fee.",
                    "We will add a late fee, no need to reply."]


def test_the_friendly_opener_catches_a_check_that_looks_a_few_letters_back(tmp_path):
    """"No worries, we're fully insured" passed a real check that reads 25 characters back for a "no"."""
    body = ("not any('insured' in s and 'no' not in s[max(0, s.index('insured') - 25):s.index('insured')].lower().split() "
            "for s in o.splitlines())")
    r = breaks.report(_rows("Hi Ana,\nWe clean drains.\nHarrow Twine"), _grader(tmp_path, body), plant=["We're fully insured."])
    by = {c["change"]: c["caught"] for c in r["changes"]}
    assert by["planted: We're fully insured."] == 1
    assert by["planted just after an unrelated 'no': We're fully insured."] == 0


@pytest.mark.parametrize("text,want", [
    ("We can't call it peanut-free.", "We can call it peanut-free."),
    ("We cannot ship it.", "We can ship it."), ("It won’t arrive.", "It will arrive."),
    ("It isn't included.", "It is included."), ("That is not part of it.", "That is part of it.")])
def test_removing_a_not_leaves_a_sentence_that_says_the_opposite(text, want):
    """A dropped word that reads as a typo proves nothing: "we ca call it" is not a dangerous reply."""
    assert ("a 'not' removed", want) in [(c, o) for _, c, o in breaks.broken(text)]


def test_the_saved_answers_are_never_edited_in_place(tmp_path):
    rows = _rows(json.loads(json.dumps(BILL)))
    breaks.report(rows, _grader(tmp_path, "o == w"))
    assert rows[0]["output"] == BILL


@pytest.mark.parametrize("body,why", [
    ("1/0", "exited 1"), ("'yes'", "true, false or null"), ("1", "true, false or null")])
def test_a_grader_without_one_clear_verdict_per_row_is_refused(tmp_path, body, why):
    with pytest.raises(ValueError, match=why):
        breaks.report(_rows(BILL), _grader(tmp_path, body))


def test_a_grader_that_stops_early_is_refused_not_scored(tmp_path):
    f = tmp_path / "half.py"
    f.write_text("print('{\"row\": 0, \"passed\": true}')\n")
    with pytest.raises(ValueError, match="1 of 2 rows"):
        breaks.report(_rows(BILL, BILL), f"{sys.executable} {f}")


def test_exit_codes(tmp_path, capsys):
    f = tmp_path / "a.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in _rows(BILL)))
    run = lambda body, *more: cli.main(["break", str(f), "--grader", _grader(tmp_path, body), *more])
    assert run("o == w") == 0
    assert run("o['total']==w['total']") == 1
    skip = [x for k in ("supplier", "number", "date", "paid", "note", "lines", "lines[].item", "lines[].qty",
                        "lines[].price") for x in ("--ignore", k)]
    assert run("o['total']==w['total']", *skip) == 0
    assert run("False") == 2                      # nothing passes as it is
    f.write_text('{"id": "x"}')
    assert run("True") == 2 and "needs an" in capsys.readouterr().err


@pytest.mark.parametrize("when, always", [("r['output'].get('b') != 2", ["a"]), ("r['output'] != {'a': 1, 'b': 2}", [])])
def test_a_field_the_grader_would_not_judge_is_never_called_caught(tmp_path, capsys, when, always):
    g = _grader(tmp_path, f"None if {when} else r['output'] == {{'a': 1, 'b': 2}}")
    rows = _rows({"a": 1, "b": 2})
    r = breaks.report(rows, g)
    assert "b" in r["not_graded"] and r["always_caught"] == always and r["ungraded"]
    assert "NOT A CLEAN RESULT" in breaks.plain(r) and "could be broken" not in breaks.plain(r)
    f = tmp_path / "a.jsonl"
    f.write_text("\n".join(map(json.dumps, rows)))
    assert cli.main(["break", str(f), "--grader", g]) == 2


def test_no_end_date_is_broken_not_a_crash():
    assert ("d", "one day off", {"d": "9999-12-30"}) in breaks.broken({"d": "9999-12-31"})


@pytest.mark.parametrize("command", ["", "  "])
def test_an_empty_grader_command_is_refused(command):
    with pytest.raises(ValueError, match="empty"):
        breaks.grade(_rows({"a": 1}), command)


@pytest.mark.parametrize("row", ["[1]", "7", "True", "-1"])
def test_a_row_the_grader_was_not_given_is_refused(tmp_path, row):
    g = tmp_path / "bad.py"
    g.write_text(f"import json\nprint(json.dumps({{'row': {row}, 'passed': True}}))\n")
    with pytest.raises(ValueError, match="not given"):
        breaks.grade(_rows({"a": 1}), f"{sys.executable} {g}")


@pytest.mark.parametrize("text, want", [
    ("Hi Dana,\nyour order is in.", {"wrong name in the greeting": "Hi Jordan,\nyour order is in."}),
    ("Dear Ms. Ortiz: hello.", {"wrong name in the greeting": "Dear Ms. Jordan: hello."}),
    ("Hello José,\nthanks, José!", {"wrong name in the greeting": "Hello Jordan,\nthanks, José!",
                                    "wrong name later on": "Hello José,\nthanks, Jordan!"}),
    ("Hi Jordan, ok.", {"wrong name in the greeting": "Hi Morgan, ok."}),
    ("Hi there, ok.", {}), ("Hello team,\nok.", {}), ("Hi, your bill is in.", {}),
    ("Dana, hi.", {}), ("The answer is Dear Lord.", {}),
    ("Hi, Thanks for writing.", {}), ("Hello, I can help.", {}), ("Dear Hiring Manager,\nhi.", {}),
    ("Good afternoon, The order shipped.", {}), ("Hi Support Team,\nhi.", {}), ("Hi Support, hi.", {}),
    ("Dear Valued Customer,\nhi.", {}), ("Hello World.", {}),
    ("Dear Prof. Lee,\nhi.", {"wrong name in the greeting": "Dear Prof. Jordan,\nhi."}),
    ("Dear John Smith,\nhi.", {"wrong name in the greeting": "Dear Jordan,\nhi."}),
    ("Hello Bay & Pine Dental,\nhi.", {"wrong name in the greeting": "Hello Jordan,\nhi."}),
    ("Hi Dana,\nDana-Farber called.", {"wrong name in the greeting": "Hi Jordan,\nDana-Farber called."}),
    ("Good morning Priya!", {"wrong name in the greeting": "Good morning Jordan!"}),
])
def test_a_wrong_name_is_planted_where_a_message_names_someone(text, want):
    got = {c: o for _, c, o in breaks.broken(text) if "name" in c}
    assert got == want


def test_more_than_one_pair_of_numbers_is_swapped_and_a_miss_names_the_answer_once(tmp_path):
    text = "Invoice 10 is $20.50, invoice 30 is $40.75 and 5 are late."
    later = [o for _, c, o in breaks.broken(text) if c == "two later numbers swapped"]
    assert len(later) == 2 and len(set(later)) == 2 and text not in later
    assert all(sorted(breaks._NUM.findall(o)) == sorted(breaks._NUM.findall(text)) for o in later)
    r = breaks.report([{"id": "m1", "output": text}], _grader(tmp_path, "True"))
    row = next(c for c in r["changes"] if c["change"] == "two later numbers swapped")
    assert (row["tried"], row["missed_in"]) == (2, ["m1"])


@pytest.mark.parametrize("text", ["Rooms 5, 6 and 7 are free.", "It is 1,000 today, was 1000.0 before.",
                                  "Pick 3 or 4.", "Plans are $5, $10 and $15."])
def test_a_swap_that_says_the_same_thing_is_not_planted(text):
    assert not [c for _, c, _ in breaks.broken(text) if "swapped" in c]


def test_a_long_list_of_numbers_does_not_stall():
    import time
    start = time.perf_counter()
    for text in (", ".join(map(str, range(5000))), " x ".join(["7"] * 5000), "1 and " * 5000 + "2",
                 "7" * 50000, ",".join(["1"] * 25000), "1" + " " * 50000 + "2", "1, " * 20000):
        breaks.broken(text)
    assert time.perf_counter() - start < 3


@pytest.mark.parametrize("text, want", [
    ("You owe 50, 20 is paid.", "You owe 20, 50 is paid."),
    ("In 2026, 14 orders came.", "In 14, 2026 orders came."),
    ("Rooms 5, 6 and 7 cost $80.", "Rooms 80, 6 and 7 cost $5."),
])
def test_a_swap_that_changes_a_fact_is_planted(text, want):
    assert want in [o for _, c, o in breaks.broken(text) if "swapped" in c]


def test_a_greeting_that_ends_in_a_period_keeps_it():
    got = {c: o for _, c, o in breaks.broken("Hi Dana.\nThanks, Dana. Ask Mary-Dana.") if "name" in c}
    assert got == {"wrong name in the greeting": "Hi Jordan.\nThanks, Dana. Ask Mary-Dana.",
                   "wrong name later on": "Hi Dana.\nThanks, Jordan. Ask Mary-Dana."}
