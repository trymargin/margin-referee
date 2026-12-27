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
    ("12/03/2026", "2026-12-03", "number in the text"), ("555-0100", "5550100", "number in the text"), ("1.200,50", "1200.50", "number in the text"),
    ("41.20", "4120", "number"), ("-5 left", "5 left", "number in the text"),
    ({"qty": 1}, {"qty": 2}, "value"), (["12"], [12], "nothing"), ({"a": ["1"]}, {"a": [1]}, "nothing"),
    (["a", "b"], ["b", "a"], "words"), (["a"], ["a", "b"], "value"), ("a", ["a"], "value"),
    ("$5", "€5", "value"), ("£100", "$100", "value"), ("50%", "50", "words"), ("5", "five", "number in the text"),
    ("Total 41.20", "Total 4120", "number in the text"), ("Pay 1,000 now", "Pay 100.0 now", "number in the text"),
    ("5 mg", "5 kg", "unit in the text"), ("10 AM", "10 PM", "unit in the text"), ("12/03/2026", "03/12/2026", "number in the text"),
    ("Table for 4 at 7", "Table for 7 at 4", "number in the text"), ("2026-12-03", "2026-03-12", "date"),
    ("1,5", "1.5", "number in the text"), ("1,50", "1.50", "number in the text"), ("1_00", "100", "number in the text"), ("Net 30", "net 30 days", "words"),
    ("eleven apples", "11 apples", "number in the text"), ("1 kg", "1000 g", "number in the text"), ("5 kg", "6 kg", "number in the text"),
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
    was = (out / "held.jsonl").read_text()
    fine = {"id": "z", "shop": "s1", "decision": "approved", "before": "Zed", "at": "2026-12-01", "until": "2030-01-01"}
    for bad in ("[1]", json.dumps({**fine, "shop": ["Zed"]}), json.dumps({**fine, "id": ["Zed"]}), json.dumps({**fine, "until": 5}),
                json.dumps({**fine, "decision": "edited"}), '{"Zed'):
        (out / "held.jsonl").write_text(was + bad + "\n")
        assert cli.main(["corrections", str(log), "--out", str(out), "--shop", "s1"]) == 2
        said = capsys.readouterr().out
        assert "is damaged" in said and "Zed" not in said
    (out / "held.jsonl").write_text(was)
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


@pytest.mark.parametrize("want, before, after", [
    # one thing written two ways is never a sure mistake (3 wrong labels in 78 unseen decisions, 2026-12-27)
    ("look", "2026-12-05", "Dec 5, 2026"), ("look", "5 grudnia 2026", "2026-12-05"),
    ("look", "9 Dec 2026, 2:00 pm", "2026-12-09 14:00"), ("look", "2:00 pm", "14:00"),
    ("look", "3:30", "15:30"), ("look", "12 boxes", "12 box"), ("look", "30 min", "30 minutes"),
    ("look", "Entrega a las 3 de la tarde.", "Entrega a las 15:00."), ("look", "1/4 of it", "25% of it"),
    ("look", "doce cajas", "12 cajas"), ("look", "$3.5k", "$3,500"), ("look", "312.555.0199", "(312) 555-0199"),
    ("look", "09:30:00", "09:30"), ("look", "12/05/2026", "05/12/2026"),
    # a changed fact in another format looks the same to code, so it is for a reader too: never dropped
    ("look", "3:30 pm", "15:00"), ("look", "2026-12-05", "Dec 6, 2026"),
    ("look", "Invoice 7 of 2026 is due", "Invoice of 2026 is due"),
    # the same words and format, another number: not sure either (third unseen set)
    ("look", "15 Jan 2026", "15 Jan 26"), ("look", "1. Call\n4. Book", "1. Call\n3. Book"), ("look", "$87.50 a visit", "$78.50 a visit"),
    # a field that is only a number or an ISO date is sure
    ("look", "2026-02-31", "2026-02-30"), ("sure", "$87.50", "$78.50"), ("sure", "41.20", "412.00"), ("sure", "", "INV-7"),
    ("look", "10 AM", "10 PM"), ("look", "2:00 pm", "3:00 pm"),
    ("look", "Dec 5, 2026", "Dec 5, 2027"), ("look", "2 hours", "2 days"),
    ("sure", "2026-12-05", "2026-12-15"), ("look", "8.25%", "8.52%"),
    ("look", "Call at 2:00 pm, bring 5", "Call at 2:00 pm, bring 6"),
])
def test_the_same_thing_written_another_way_is_not_a_mistake(want, before, after):
    assert (corrections.kind(before, after) in corrections._LOOK) == (want == "look")


def test_a_decision_made_twice_counts_once_from_the_agent_to_the_person():
    row = {"id": "b1/total", "shop": "s1", "field": "total", "input": "Total 412.00"}
    first = {**row, "decision": "edited", "before": "41.20", "after": "421.00", "at": "2026-12-20"}
    for last in ({"decision": "edited", "before": "421.00", "after": "412.00"}, ):
        files, r = corrections.build([{**row, **last, "at": date(2026, 12, 21)},
                                      {**first, "at": date(2026, 12, 20)}], TODAY)
        cases = [c for f in files.values() for c in f]
        assert {(c["should"], c["output"]) for c in cases} == {("fail", "41.20"), ("pass", "412.00")}
        assert r["left_out"] == {"decided again later": 1}
    # approved after their own edit: the edit stands, and is not a bare approval
    files, _ = corrections.build([{**row, **first, "after": "412.00", "at": date(2026, 12, 20)},
                                  {**row, "decision": "approved", "before": "412.00", "at": date(2026, 12, 21)}], TODAY)
    assert not files["approved"] and sum(map(len, files.values())) == 2


def test_records_of_another_shop_are_counted_not_passed_over(tmp_path, capsys):
    f = tmp_path / "d.jsonl"
    day = date.today().isoformat()
    f.write_text("".join(json.dumps({"id": f"x{i}", "shop": s, "decision": "edited", "before": 1, "after": 2, "at": day})
                         + "\n" for i, s in enumerate(["s1", "s2", "s2"])))
    assert cli.main(["corrections", str(f), "--shop", "s1", "--out", str(tmp_path / "o"), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["left_out"] == {"for another shop": 2}


def test_a_space_beside_a_date_is_not_another_date():
    assert corrections.kind("2026-12-05", "2026-12-05 ") == "wording"


def _run(tmp_path, *rows):
    f = tmp_path / "d.jsonl"
    f.write_text("".join(json.dumps({"id": "a", "shop": "s1", "field": "total", **r}) + "\n" for r in rows))
    assert cli.main(["corrections", str(f), "--shop", "s1", "--out", str(tmp_path / "o")]) == 0
    got = [(n, json.loads(line)) for n in corrections.FILES for line in (tmp_path / "o" / f"{n}.jsonl").read_text().splitlines()]
    return {(r["should"], r["output"]) for _, r in got}, [r for _, r in got]


def _ago(n):
    return (corrections.today_utc() - timedelta(days=n)).isoformat()


def test_an_item_changed_again_in_a_later_run_still_blames_the_agents_own_words(tmp_path):
    one = {"decision": "edited", "before": "41.20", "after": "421.00", "at": _ago(9)}
    two = {"decision": "edited", "before": "421.00", "after": "412.00", "at": _ago(2)}
    want = {("fail", "41.20"), ("pass", "412.00")}
    assert _run(tmp_path, one)[0] == {("fail", "41.20"), ("pass", "421.00")}
    assert _run(tmp_path, two)[0] == want
    assert _run(tmp_path, two)[0] == want          # the second half read again
    seen, rows = _run(tmp_path, one, two)          # and the whole month read again
    assert seen == want and {r["decided"] for r in rows} == {_ago(9)}   # deleted 90 days after the FIRST decision


def test_what_the_person_wrote_and_then_threw_out_is_not_the_agents_mistake(tmp_path):
    one = {"decision": "edited", "before": "41.20", "after": "421.00", "at": _ago(9)}
    no = {"decision": "rejected", "before": "421.00", "why": "ask me", "at": _ago(2)}
    assert _run(tmp_path, one, no)[0] == {("fail", "41.20")}


def test_a_change_to_sort_carries_both_sides_and_can_be_changed_again(tmp_path):
    one = {"decision": "edited", "before": "Due at 7 PM", "after": "Due at 6 PM", "at": _ago(9)}
    two = {"decision": "edited", "before": "Due at 6 PM", "after": "Due at 5 PM", "at": _ago(2)}
    _run(tmp_path, one)
    look = [r for r in _run(tmp_path, two)[1] if r["should"] == "fail"]
    assert [(r["output"], r["corrected_to"]) for r in look] == [("Due at 7 PM", "Due at 5 PM")]


def _left(capsys, tmp_path, *rows):
    capsys.readouterr()
    f = tmp_path / "d.jsonl"
    f.write_text("".join(json.dumps({"id": "a", "shop": "s1", **r}) + "\n" for r in rows))
    cli.main(["corrections", str(f), "--shop", "s1", "--out", str(tmp_path / "o"), "--json"])
    return json.loads(capsys.readouterr().out)["left_out"]


def test_an_old_log_read_again_never_takes_back_a_later_decision_and_is_counted(tmp_path, capsys):
    one = {"decision": "edited", "before": "41.20", "after": "421.00", "at": _ago(9)}
    two = {"decision": "edited", "before": "421.00", "after": "412.00", "at": _ago(2)}
    want = {("fail", "41.20"), ("pass", "412.00")}
    assert _run(tmp_path, one)[0] and _left(capsys, tmp_path, two) == {"decided again later": 1}
    assert _left(capsys, tmp_path, one) == {"decided again later": 1}
    assert _run(tmp_path, one)[0] == want and _run(tmp_path, two)[0] == want and _run(tmp_path, one)[0] == want


@pytest.mark.parametrize("first, second, want", [
    ({"decision": "edited", "before": "41.20", "after": "421.00"}, {"decision": "rejected", "before": "421.00"}, {("fail", "41.20")}),
    ({"decision": "edited", "before": "41.20", "after": "412.00"}, {"decision": "approved", "before": "412.00"},
     {("fail", "41.20"), ("pass", "412.00")}),
    ({"decision": "approved", "before": "41.20"}, {"decision": "edited", "before": "41.20", "after": "412.00"},
     {("fail", "41.20"), ("pass", "412.00")}),
    ({"decision": "rejected", "before": "Hi"}, {"decision": "approved", "before": "Hello"}, {("pass", "Hello")}),
    # only the spacing changed the first time: the agent's text is still known the second time
    ({"decision": "edited", "before": "Hello  Ana", "after": "hello Ana"},
     {"decision": "edited", "before": "hello Ana", "after": "Hi Ana 7"}, {("fail", "Hello  Ana"), ("pass", "Hi Ana 7")}),
])
def test_two_runs_end_the_same_as_one_and_the_old_half_changes_nothing(first, second, want, tmp_path, capsys):
    first, second = {**first, "at": _ago(9)}, {**second, "at": _ago(2)}
    both = tmp_path / "both"
    both.mkdir()
    assert _run(both, first, second)[0] == want
    _run(tmp_path, first)
    assert _left(capsys, tmp_path, second) == {"decided again later": 1}
    for again in ((second,), (first,), (first, second), (first,)):
        assert _run(tmp_path, *again)[0] == want, again


def test_a_folder_of_an_older_version_is_refused_and_left_alone(tmp_path):
    (tmp_path / "o").mkdir()
    (tmp_path / "o" / "must_pass.jsonl").write_text("{}\n")
    f = tmp_path / "d.jsonl"
    f.write_text(json.dumps({"id": "a", "decision": "approved", "before": "x", "at": _ago(1)}))
    assert cli.main(["corrections", str(f), "--out", str(tmp_path / "o")]) == 2
    assert (tmp_path / "o" / "must_pass.jsonl").read_text() == "{}\n"


def test_a_log_read_in_pieces_twice_or_out_of_order_ends_as_one_read_whole(tmp_path):
    """Random histories of one item, some decisions on one day. 398 of 6,000 ended differently when cases, not decisions, were kept."""
    import random
    values = ["41.20", "412.00", "Due 7 PM", "Due 19:00", "due  7 pm", "", "2026-12-05", ["a"], 3]

    def read(out, rows):
        rows = corrections.load("\n".join(map(json.dumps, rows)), "s1")
        held, _ = corrections.remember(rows, str(out), TODAY)
        corrections.write(corrections.build(held, TODAY)[0], held, str(out), TODAY)

    def cases(out):
        return [sorted((out / f"{f}.jsonl").read_text().splitlines()) for f in corrections.FILES]
    for seed in range(300):
        rnd = random.Random(seed)
        now, day, rows = rnd.choice(values), 40, []
        for _ in range(rnd.randint(1, 4)):
            r = {"id": "a", "shop": "s1", "before": now, "at": (TODAY - timedelta(days=day)).isoformat(),
                 "decision": rnd.choice(["edited", "edited", "edited", "approved", "rejected"])}
            if r["decision"] == "edited":
                now = r["after"] = rnd.choice(values)
            elif r["decision"] == "rejected":
                now = rnd.choice(values)
            rows.append(r)
            day -= rnd.randint(0, 5)
        whole, parts, i = tmp_path / f"w{seed}", tmp_path / f"p{seed}", 0
        read(whole, rows)
        while i < len(rows):
            n = rnd.randint(1, len(rows) - i)
            read(parts, rows[i:i + n])
            i += n
            j = rnd.randint(0, i - 1)
            read(parts, rows[j:rnd.randint(j + 1, i)])
        assert cases(whole) == cases(parts), rows


def test_a_record_read_again_without_its_input_keeps_it(tmp_path):
    r = {"decision": "edited", "before": "41.20", "after": "999.00", "at": _ago(2)}
    _run(tmp_path, {**r, "input": "Total 41.20"})
    assert [x.get("not_in_input") for x in _run(tmp_path, r)[1]] == [True]


def test_a_run_that_breaks_half_way_leaves_nothing_behind_and_the_next_one_mends_it(tmp_path, monkeypatch):
    r = {"decision": "edited", "before": "41.20", "after": "412.00", "at": _ago(2)}
    real, calls = corrections.os.replace, []

    def breaks(a, b):
        calls.append(b)
        if len(calls) == 3:
            raise OSError("disk full")
        real(a, b)
    monkeypatch.setattr(corrections.os, "replace", breaks)
    f = tmp_path / "d.jsonl"
    f.write_text(json.dumps({"id": "a", "shop": "s1", **r}))
    assert cli.main(["corrections", str(f), "--out", str(tmp_path / "o")]) == 2
    assert not list((tmp_path / "o").glob("*.tmp"))
    monkeypatch.setattr(corrections.os, "replace", real)
    assert _run(tmp_path, r)[0] == {("fail", "41.20"), ("pass", "412.00")}
