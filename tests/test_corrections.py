"""An owner's edits become test cases on their own machine, one shop at a time."""
import json
import stat
from datetime import date, timedelta

import pytest

from margin_referee import cli, corrections

TODAY = date(2026, 12, 26)


def _edit(i, before, after, **x):
    return {"id": f"e{i}", "decision": "edited", "field": "total", "before": before, "after": after,
            "at": "2026-12-20", **x}


@pytest.mark.parametrize("before, after, what", [
    ("41.20", "412.00", "number"), (41.2, "41.20", "nothing"), ("$1,200", "1200.00", "nothing"),
    ("", "INV-7", "left out"), (None, 0, "left out"), ("INV-7", "", "should be blank"), (None, "", "nothing"),
    ("Due 12/03", "Due 12/30", "number in the text"), ("Hello  Ana!", "hello Ana", "wording"),
    ("We are sorry", "Thanks for waiting", "words"), ("We can", "We can not", "words"),
    ("12/03/2026", "2026-12-03", "words"), ("555-0100", "5550100", "words"), ("1.200,50", "1200.50", "words"),
    ("41.20", "4120", "number"), ("-5 left", "5 left", "number in the text"),
    ({"qty": 1}, {"qty": 2}, "value"), (["12"], [12], "nothing"), ({"a": ["1"]}, {"a": [1]}, "nothing"),
    (["a", "b"], ["b", "a"], "words"), (["a"], ["a", "b"], "value"), ("a", ["a"], "value"),
    ("$5", "€5", "value"), ("£100", "$100", "value"), ("50%", "50", "words"), ("5", "five", "words"),
    ("Total 41.20", "Total 4120", "number in the text"), ("Pay 1,000 now", "Pay 100.0 now", "number in the text"),
    ("5 mg", "5 kg", "value"), ("10 AM", "10 PM", "value"), ("12/03/2026", "03/12/2026", "number in the text"),
    ("Table for 4 at 7", "Table for 7 at 4", "number in the text"), ("2026-12-03", "2026-03-12", "number in the text"),
    ("1,5", "1.5", "words"), ("1,50", "1.50", "words"), ("1_00", "100", "words"), ("Net 30", "net 30 days", "words"),
    ("eleven apples", "11 apples", "words"), ("1 kg", "1000 g", "words"), ("5 kg", "6 kg", "number in the text"),
    (True, False, "value"), (True, 1, "value"), ("7 at 2", "2 at 7", "number in the text")])
def test_what_changed(before, after, what):
    assert corrections.kind(before, after) == what


def test_an_edit_gives_both_answers_and_a_guess_about_taste_is_never_called_a_mistake():
    rows = corrections.load("\n".join(json.dumps(x) for x in [
        *(_edit(i, "41.20", "412.00") for i in range(20)),
        *({**_edit(100 + i, "See you soon", "Talk soon"), "field": "reply"} for i in range(20)),
        *({"id": f"r{i}", "decision": "rejected", "before": "no", "why": "rude", "at": "2026-12-20"} for i in range(20)),
        {"id": "batch", "decision": "approved", "before": "x", "batch": True, "at": "2026-12-20"},
        {"id": "old", "decision": "approved", "before": "x", "at": "2026-01-02"}]))
    files, r = corrections.build(rows, TODAY)
    fails = files["must_fail"]
    assert {x["changed"] for x in fails} == {"number", "rejected"} and all(x["should"] == "fail" for x in fails)
    assert {x["changed"] for x in files["look"]} == {"words"}
    assert all(x["output"] != "no" for x in files["must_pass"])   # a rejection has no right answer
    aside = {x["id"] for x in files["kept_back"]}
    used = {x["id"] for f in ("must_pass", "must_fail", "look") for x in files[f]}
    assert aside and not aside & used and len(aside | used) == 60
    assert sum(r["left_out"].values()) == 2


@pytest.mark.parametrize("line, says", [
    ({"id": "a", "decision": "edited", "before": "x", "at": "2026-12-20"}, "before and after"),
    ({"id": "a", "decision": "fixed", "before": "x", "at": "2026-12-20"}, "approved, edited or rejected"),
    ({"id": "a", "decision": "approved", "at": "2026-12-20"}, "what the agent had written"),
    ({"id": "a", "decision": "approved", "before": "x"}, "the day of the decision"),
    ({"decision": "approved", "before": "x", "at": "2026-12-20"}, "an id")])
def test_a_bad_line_is_named(line, says):
    with pytest.raises(ValueError, match=says):
        corrections.load(json.dumps(line))


def test_one_shop_at_a_time_private_and_gone_on_its_date(tmp_path, capsys, monkeypatch):
    log, out = tmp_path / "log.jsonl", tmp_path / "s1"
    log.write_text("\n".join(json.dumps(_edit(f"{s}{i}", "Zed Bakery 41.20", "Zed Bakery 412.00", shop=s))
                             for s in ("s1", "s2") for i in range(10)))
    monkeypatch.setattr(corrections, "today_utc", lambda: TODAY)
    assert cli.main(["corrections", str(log), "--out", str(out)]) == 2
    assert "holds 2 shops" in capsys.readouterr().out and not out.exists()
    assert cli.main(["corrections", str(log), "--out", str(out), "--shop", "s1"]) == 0
    said = capsys.readouterr().out
    assert "number in the text, 10 time(s)" in said and "Zed" not in said and "412" not in said
    held = [json.loads(x) for f in corrections.FILES for x in (out / f"{f}.jsonl").read_text().splitlines()]
    assert len(held) == 20 and {x["shop"] for x in held} == {"s1"}
    assert (out / ".gitignore").read_text() == "*\n"
    assert stat.S_IMODE((out / "must_fail.jsonl").stat().st_mode) == 0o600
    # another shop never joins the folder, and the same file twice does not double the cases
    assert cli.main(["corrections", str(log), "--out", str(out), "--shop", "s2"]) == 2
    assert "another shop" in capsys.readouterr().out
    assert cli.main(["corrections", str(log), "--out", str(out), "--shop", "s1"]) == 0
    assert sum(len((out / f"{f}.jsonl").read_text().splitlines()) for f in corrections.FILES) == 20
    # the person changed their mind: what the case said before is gone
    log.write_text("\n".join(json.dumps({**_edit(f"s1{i}", "x", "x", shop="s1"), "batch": True}) for i in range(5)))
    assert cli.main(["corrections", str(log), "--out", str(out), "--shop", "s1"]) == 0
    assert sum(len((out / f"{f}.jsonl").read_text().splitlines()) for f in corrections.FILES) == 10
    # a damaged file is named by line, with none of its words, and nothing is lost
    was = (out / "must_pass.jsonl").read_text()
    for bad in ('[1]', '{"id": "z", "delete_by": "2030-01-01", "decided": "2026-12-01", "shop": ["Zed"]}',
                '{"id": ["Zed"], "delete_by": "2030-01-01", "decided": "2026-12-01"}', '{"id": "z", "delete_by": 5, "output": "Zed"}', '{"Zed'):
        (out / "must_pass.jsonl").write_text(was + bad + "\n")
        assert cli.main(["corrections", str(log), "--out", str(out), "--shop", "s1"]) == 2
        said = capsys.readouterr().out
        assert "is damaged" in said and "Zed" not in said
    (out / "must_pass.jsonl").write_text(was)
    log.write_text(json.dumps(_edit("s19", "Zed 41.20", "Zed 412.00", shop="s1")))
    # a shorter keep counts for the cases already there; the decisions were made six days ago
    assert cli.main(["corrections", str(log), "--out", str(out), "--shop", "s1", "--keep-days", "5"]) == 0
    assert not any((out / f"{f}.jsonl").read_text() for f in corrections.FILES)
    assert cli.main(["corrections", str(log), "--out", str(out), "--shop", "s1", "--keep-days", "99999999999"]) == 2
    assert cli.main(["corrections", str(log), "--out", str(out), "--shop", "s1"]) == 0
    # past the day the shop's own record goes, the copies go too
    monkeypatch.setattr(corrections, "today_utc", lambda: TODAY + timedelta(days=90))
    assert cli.main(["corrections", str(log), "--out", str(out), "--shop", "s1"]) == 0
    assert not any((out / f"{f}.jsonl").read_text() for f in corrections.FILES)


def test_a_value_nested_too_deeply_is_a_sentence(tmp_path, capsys):
    deep = lambda leaf: "[" * 450 + leaf + "]" * 450   # noqa: E731
    log = tmp_path / "log.jsonl"
    log.write_text('{"id": "a", "decision": "edited", "at": "2026-12-20", '
                   '"before": %s, "after": %s}' % (deep("1"), deep("2")))
    assert cli.main(["corrections", str(log), "--out", str(tmp_path / "o")]) in (0, 2)
    assert "Traceback" not in capsys.readouterr().out


@pytest.mark.parametrize("after, given, where", [
    ("412.00", "Total due 412.00", "must_fail"), ("412.00", "Total due $412", "must_fail"), ("412.00", "Total due 41.20", "look"),
    ("2026-12-03", "Due 03/12/2026", "must_fail"), ("412.00", {"total": 412}, "must_fail"), ("412.00", None, "must_fail")])
def test_a_fact_the_agent_was_never_given_is_not_its_mistake(after, given, where):
    x = _edit(1, "2026-12-01" if "-" in after else "9.99", after, **({"input": given} if given is not None else {}))
    files, r = corrections.build(corrections.load(json.dumps(x)), TODAY)
    assert [f for f in ("must_fail", "look") if files[f]] == [where] and bool(files["must_pass"]) == (where == "must_fail")
    assert (r["changed"][0]["what"] == "a fact the agent was not given") == (where == "look")


def test_an_approval_is_never_used_as_a_right_answer():
    x = {"id": "e1", "decision": "approved", "before": "x", "at": "2026-12-20"}
    files, r = corrections.build(corrections.load(json.dumps(x)), TODAY)
    assert files["approved"] and not files["must_pass"] and "weak proof" in corrections.plain(r)


@pytest.mark.parametrize("after, given, found", [
    ("no", "november", False), ("Ann", "Joanne Li", False), ("John", "Johnson & Co", False), ("Ann", "from Ann, today", True),
    ("41", "total 41.2", False), ("-5", "5 left", False), ("5", "part A5B", False), ("5", "Order 2026-12-05 for Li", False),
    ("4", "four people", True), ("1200.50", "total 1.200,50", True), ("1200", "$1,200.00 due", True), ("412.00", "total 412.", True),
    ("2026-12-03", "due 12/03/2026", True), ("2026-12-03", "due 12/04/2026", False), ("5550100", "call 555-0100", True),
    ("555-0100", "call 5550100", True), ("555-0199", "call 555-0100", False),
    ("555-010-0100", "(555) 010-0100", True), ("555-0100", "555 0100", True), ("5", "1 2 3 4 5", True), ("10", "10 20 30", True),
    ("2026-12-03", "9" * 50_000 + " 2026-12-03 " + "1 " * 50_000, True), ("03.12.2026", "2026-12-03", True), ("5 kg", "5 kg of flour", True)])
def test_a_fact_is_found_as_a_whole_not_as_a_piece_of_another(after, given, found):
    assert corrections._in_input(after, given) is found


def test_only_what_is_sure_is_kept_back():
    rows = [{"id": f"a{i}", "decision": "approved", "before": "x", "at": "2026-12-20"} for i in range(40)]
    rows += [{**_edit(i, "3", "9", input="Order for 3 guests"), "id": f"u{i}"} for i in range(40)]
    rows += [{**_edit(i, "See you", "Bye now"), "id": f"w{i}"} for i in range(40)]
    rows += [{**_edit(i, "3", "9", input="Order for 9 guests"), "id": f"s{i}"} for i in range(40)]
    files, _ = corrections.build(corrections.load("\n".join(map(json.dumps, rows))), TODAY)
    assert {x["id"][0] for x in files["kept_back"]} == {"s"} and len(files["approved"]) == 40
    assert {x["id"][0] for x in files["must_pass"]} == {"s", "w"}
