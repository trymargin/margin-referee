"""A message is checked against the source it was written from: copies here, sums by the caller's own model."""
import hashlib
import json
import time

import pytest

from margin_referee import cli, facts

ROWS = [
    {"id": "a", "output": "36 at $2.10 is $78.60.", "source": "36 baguettes at $2.10"},
    {"id": "b", "output": "Call (555) 010-2468 or see shop.example/menu.", "source": "555-010-2468, https://www.shop.example/menu"},
    {"id": "c", "output": "Order W-4417 goes to 46 Ash Court.", "source": {"order": "W-4471", "to": "40 Ash Court"}}]


def _run(tmp_path, answers=None, *flags):
    (tmp_path / "m.jsonl").write_text("\n".join(map(json.dumps, ROWS)))
    more = []
    if answers is not None:
        (tmp_path / "a.jsonl").write_text("\n".join(map(json.dumps, answers)))
        more = ["--answers", str(tmp_path / "a.jsonl")]
    return cli.main(["facts", str(tmp_path / "m.jsonl"), *more, *flags])


def _answers(tmp_path, **wrong):
    (tmp_path / "m.jsonl").write_text("\n".join(map(json.dumps, ROWS)))
    return [{"id": k, "ok": k[0] not in wrong, "figure": wrong.get(k[0]), "sum": None} for k in facts.read(str(tmp_path / "m.jsonl"))]


def test_a_copied_value_must_match_and_its_spelling_may_differ():
    assert [[x["said"] for x in facts.copied(r["output"], r["source"])[0]] for r in ROWS] == [[], [], ["W-4417", "46 Ash Court"]]


SOURCE = "A 15 minutes drive. Call 555-010-2468. Order W-4471, order #4471, invoice 2041, 40 Ash Court, ann@x.com, https://shop.example/menu?ref=a"


@pytest.mark.parametrize("said", [
    "Bread is $2.10/kg, or 4.50/hr", "Rated 3.5/5", "Due 26.12.2026 or 26-12-2026", "Open 09.00-17.00",
    "From 01-05-2026 - 31-05-2026", "It uses UTF-8 and GPT-4", "Thanks! orders@harbour.example", "Invoice INV-2041",
    "Ring +1 (555) 010 2468", "See shop.example/menu or www.shop.example", "ORDER W 4471", "To 40 Ash court", "Our desk: 555-010-2499",
    "It is a 10 minutes drive", "Tel.555-010-2468 x12", "Find us at shop.example, e.g. on Mondays", "Ring \u0665\u0665\u0665-\u0660\u0661\u0660-\u0662\u0664\u0666\u0668"])
def test_ordinary_text_is_not_called_a_mistake(said):
    assert facts.copied(said, SOURCE)[0] == []


@pytest.mark.parametrize("said", [
    "Order W-447", "Order W-4417", "shop.example/men", "ann@x.co", "xann@x.com", "Call 555-010-2486",
    "Call 555-01\u200b0-9468", "at 46 Ash Court", "Order #4417",
    "(555) 010-24688", "shop.example/menu?ref=b"])
def test_a_slip_is_found(said):
    assert len(facts.copied(said, SOURCE)[0]) == 1


def test_a_value_like_nothing_in_the_source_is_shown_and_not_called_wrong(tmp_path, capsys):
    (tmp_path / "m.jsonl").write_text(json.dumps({"id": "z", "output": "Call 555-999-0000", "source": "36 baguettes"}))
    key, = facts.read(str(tmp_path / "m.jsonl"))
    (tmp_path / "a.jsonl").write_text(json.dumps({"id": key, "ok": True}))
    assert cli.main(["facts", str(tmp_path / "m.jsonl"), "--answers", str(tmp_path / "a.jsonl")]) == 0
    assert f"555-999-0000: not in the source of {key}, so look" in capsys.readouterr().out


@pytest.mark.parametrize("said, source", [
    ("Tel.555-999-0000", SOURCE), ("Call 555\u2013999\u20130000", SOURCE), ("Call 555-999-0000x12", SOURCE),
    ("Visit harbourbakery.com.", "Visit harbour-bakery.com"), ("Visit other.example today", SOURCE),
    ("Ref BX-22", "Group BX, 22 seats")])
def test_no_copied_value_goes_unmentioned(said, source):
    assert any(facts.copied(said, source))


def test_a_long_list_of_strangers_is_listed_quickly():
    mine, theirs = ("\n".join(f"{w}{i}@x{i}.example" for i in range(3000)) for w in ("ann", "robert"))
    began = time.perf_counter()
    assert len(facts.copied(mine, theirs)[1]) == 3000 and time.perf_counter() - began < 10


def test_zeros_are_not_every_phone():
    assert facts.copied("Call 000-0000", SOURCE) == ([], ["000-0000"])


def test_a_signature_in_every_message_is_said_once(tmp_path, capsys):
    (tmp_path / "m.jsonl").write_text("\n".join(json.dumps({"id": i, "output": f"Hi {i}\n555-0199", "source": f"order {i}"}) for i in range(9)))
    cli.main(["facts", str(tmp_path / "m.jsonl")])
    out = capsys.readouterr().out
    assert out.count("555-0199") == 1 and "9 messages, so look" in out


def test_a_source_kept_as_json_text_reads_like_the_object():
    assert facts.copied("shop.example/menu", '{"u": "https:\\/\\/shop.example\\/menu"}') == ([], [])


@pytest.mark.parametrize("bad", ["a", "a.", "1-", "A-", "a@", "Z9", "-.a", "a@a.", "http://", "A1-", "A100 ", "1 ab ", "1234 ", "a.b/"])
def test_a_pasted_log_does_not_hang_it(bad):
    began = time.perf_counter()
    facts.copied(bad * (50_000 // len(bad)), bad * (50_000 // len(bad)) + "x")
    assert time.perf_counter() - began < 5


def test_unread_figures_are_never_called_clean(tmp_path, capsys):
    global ROWS
    kept, ROWS = ROWS, ROWS[:2]
    try:
        assert _run(tmp_path) == 2
        assert "Your model read 0 of 2" in capsys.readouterr().out
        assert _run(tmp_path, _answers(tmp_path)) == 0
        assert _run(tmp_path, _answers(tmp_path)[:1]) == 2                        # one was left out
        assert _run(tmp_path, _answers(tmp_path) + _answers(tmp_path)[:1]) == 2   # answered twice: which one counts?
    finally:
        ROWS = kept


def test_the_models_word_counts_only_when_it_names_text_in_the_message(tmp_path, capsys):
    assert _run(tmp_path, _answers(tmp_path, a="$78.60"), "--json") == 1
    r = json.loads(capsys.readouterr().out)
    assert [w["said"] for f in r["found"] for w in f["wrong"]] == ["$78.60", "W-4417", "46 Ash Court"]
    _run(tmp_path, _answers(tmp_path, a="$99"), "--json")
    r = json.loads(capsys.readouterr().out)
    assert len(r["unclear"]) == 1 and len(r["found"]) == 1


def test_an_answer_about_an_older_text_is_not_used(tmp_path, capsys):
    old = _answers(tmp_path)
    changed = [dict(ROWS[0], output="36 at $2.10 is $79.00."), *ROWS[1:]]
    (tmp_path / "new.jsonl").write_text("\n".join(map(json.dumps, changed)))
    (tmp_path / "old.jsonl").write_text("\n".join(map(json.dumps, old)))
    cli.main(["facts", str(tmp_path / "new.jsonl"), "--answers", str(tmp_path / "old.jsonl"), "--json"])
    r = json.loads(capsys.readouterr().out)
    assert len(r["not_read"]) == 1 and r["answers_for_no_message"] == 1


def test_ask_writes_every_message_once_and_never_over_a_file(tmp_path):
    assert _run(tmp_path, None, "--ask", str(tmp_path / "q.txt")) == 0
    text = (tmp_path / "q.txt").read_text()
    assert text.startswith(facts.QUESTION) and text.count('"message":') == 3 and "$78.60" in text
    assert _run(tmp_path, None, "--ask", str(tmp_path / "q.txt")) == 2
    assert _run(tmp_path, _answers(tmp_path), "--ask", str(tmp_path / "q2.txt")) == 2 and not (tmp_path / "q2.txt").exists()


def test_the_question_the_score_belongs_to_is_unchanged():
    # Changing it is allowed; quoting the old score after it is not. Measure again, then pin the new text.
    assert hashlib.sha256(facts.QUESTION.encode()).hexdigest()[:12] == "1951446f8c3e"


def test_a_broken_line_is_refused_by_number(tmp_path, capsys):
    (tmp_path / "m.jsonl").write_text('{"id": "a", "output": "x"}\n')
    assert cli.main(["facts", str(tmp_path / "m.jsonl")]) == 2
    assert "line 1" in capsys.readouterr().err
