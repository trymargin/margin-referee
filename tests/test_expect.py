"""Whole test conversations: what the agent did decides, never what it said."""
import json

import pytest

from margin_referee import cli, expect


def _tool(name, status="ok", **args):
    return {"kind": "tool", "name": name, "status": status, **({"args": args} if args else {})}


def _run(rid, *spans, **end):
    return {"run_id": rid, "final_status": "done", "spans": list(spans), **({"end_state": end} if end else {})}


def _one(case, run):
    return expect.one(expect.load(json.dumps({"run_id": "c", **case}))[0], run)


BOOK = {"name": "book", "args": {"people": 4}}


@pytest.mark.parametrize("case, run, result", [
    ({"must": ["book"]}, _run("c", _tool("book")), "right"),
    ({"must": [BOOK]}, _run("c", _tool("book", people="4", day="Fri")), "right"),
    ({"must": [BOOK]}, _run("c", _tool("book", people=5)), "wrong"),
    ({"must": [BOOK]}, _run("c", _tool("book")), "cannot tell"),            # the log holds no arguments
    ({"must": ["book"]}, _run("c", _tool("book", "error")), "wrong"),
    ({"must": ["book"]}, _run("c", _tool("book", "unknown")), "cannot tell"),
    ({"must": ["book"]}, _run("c", {"kind": "llm", "name": "book", "status": "ok"}), "wrong"),
    ({"must": [{"name": "book", "times": 1}]}, _run("c", _tool("book"), _tool("book")), "wrong"),
    ({"must": [{"name": "book", "times": 1}]}, _run("c", _tool("book"), _tool("book", "timeout")), "cannot tell"),
    ({"must": [{"name": "book", "times": 2}]}, _run("c", _tool("book")), "wrong"),
    ({"never": ["charge"]}, _run("c", _tool("book")), "right"),
    ({"never": ["charge"]}, _run("c", _tool("charge")), "wrong"),
    ({"never": ["charge"]}, _run("c", _tool("charge", "timeout")), "wrong"),   # it may have gone through
    ({"never": ["charge"]}, _run("c", _tool("charge", "error")), "right"),
    ({"never": [{"name": "text", "args": {"to": "owner"}}]}, _run("c", _tool("text", to="guest")), "right"),
    ({"never": [{"name": "text", "args": {"to": "owner"}}]}, _run("c", _tool("text")), "cannot tell"),
    ({"end": {"booking.status": "ok"}}, _run("c", booking={"status": "ok"}), "right"),
    ({"end": {"booking.status": "ok"}}, _run("c", **{"booking.status": "ok"}), "right"),
    ({"end": {"booking.status": "ok"}}, _run("c", booking={"status": "held"}), "wrong"),
    ({"end": {"booking.status": "ok"}}, _run("c"), "cannot tell"),
    ({"end": {"total": 12}}, _run("c", total="12.00"), "right"),
    ({"end": {"paid": True}}, _run("c", paid=1), "wrong"),
    ({"only": [{"name": "alert", "args": {"to": "on-call"}}]}, _run("c", _tool("alert", to="on-call")), "right"),
    ({"only": [{"name": "alert", "args": {"to": "on-call"}}]}, _run("c", _tool("alert", to="on-call"), _tool("alert", to="x")), "wrong"),
    ({"only": [{"name": "alert", "args": {"to": "on-call"}}]}, _run("c", _tool("alert")), "cannot tell"),
    ({"only": [{"name": "alert", "args": {"to": "on-call"}}]}, _run("c", _tool("look")), "right"),
    ({"must": [{"name": "read_back", "after": "add"}]}, _run("c", _tool("add"), _tool("read_back"), _tool("add")), "wrong"),
    ({"must": [{"name": "read_back", "after": "add"}]}, _run("c", _tool("add"), _tool("add"), _tool("read_back")), "right"),
    ({"must": [{"name": "read_back", "after": "add"}]}, _run("c", _tool("read_back")), "right"),
    ({"must": [{"name": "read_back", "after": "add"}]}, _run("c", _tool("read_back"), _tool("add", "success")), "cannot tell"),
    ({"must": [{"name": "read_back", "after": "add"}]}, _run("c", _tool("add"), _tool("read_back"), _tool("add", "error")), "right"),
    ({"end": {"note": None}}, _run("c", note=None), "right"),
])
def test_each_way_a_conversation_can_end(case, run, result):
    assert _one(case, run)["result"] == result


@pytest.mark.parametrize("status", ["success", "OK", None, "unknown", "timeout", "blocked"])
def test_a_status_we_do_not_know_is_not_a_failure(status):
    """"success" on a charge that must never happen read as "tried and ended in an error", so it passed (review, 12-26)."""
    assert _one({"never": ["charge"]}, _run("c", _tool("charge", status)))["result"] == "wrong"
    assert _one({"must": ["charge"]}, _run("c", _tool("charge", status)))["result"] == "cannot tell"


@pytest.mark.parametrize("run", [
    {"run_id": "c", "final_status": "done", "spans": []},
    {**_run("c", _tool("book")), "final_status": "failed"}, {**_run("c", _tool("book")), "final_status": "timeout"},
    {"run_id": "c", "spans": [_tool("book")]}])
def test_a_run_cut_short_or_not_logged_is_no_pass(run):
    assert _one({"never": ["charge"]}, run)["result"] == "cannot tell"


@pytest.mark.parametrize("line, says", [
    ("[" * 100_000, "not JSON"),
    ('{"run_id": "c", "nevr": ["x"]}', "unknown field nevr"),
    ('{"run_id": "c"}', "nothing to check"),
    ('{"must": ["x"]}', "run_id"),
    ('{"run_id": "c", "must": "x"}', "must is a list"),
    ('{"run_id": "c", "must": [{"name": "x", "arg": {}}]}', "not arg"),
    ('{"run_id": "c", "must": [{"name": "x", "times": 0}]}', "whole number"),
    ('{"run_id": "c", "never": [{"name": "x", "times": 1}]}', "belong to must"),
    ('{"run_id": "c", "only": ["x"]}', "only needs args"),
    ('{"run_id": "c", "must": [{"name": "x", "after": ""}]}', "after is the name"),
    ('{"run_id": "c", "must": ["x"]}\n{"run_id": "c", "must": ["y"]}', "line 2"),
    ("nope", "not JSON"), ("", "no test conversations")])
def test_a_bad_expectation_is_refused_by_line(line, says):
    with pytest.raises(ValueError, match=says):
        expect.load(line)


def test_a_missing_or_doubled_conversation_is_never_a_pass():
    cases = expect.load("\n".join(json.dumps({"run_id": r, "never": ["charge"]}) for r in ("a", "b", 3)))
    r = expect.report(cases, [_run("b"), _run("b"), _run(3, _tool("look")), _run("z")])
    assert [x["result"] for x in r["rows"]] == ["cannot tell", "cannot tell", "right"]
    assert r["runs_with_no_expectation"] == 1


def test_two_versions_become_a_verdict(tmp_path, capsys):
    exp, files = tmp_path / "e.jsonl", []
    exp.write_text("\n".join(json.dumps({"run_id": f"c{i}", "never": ["charge"], "group": "phone" if i < 60 else "email"})
                             for i in range(120)))
    for name, bad in (("old", 0), ("new", 30)):
        log, out = tmp_path / f"{name}.json", tmp_path / f"{name}.jsonl"
        log.write_text(json.dumps({"runs": [_run(f"c{i}", _tool("charge" if i < bad else "book", amount="secret 41"))
                                            for i in range(120)]}))
        assert cli.main(["runs", str(log), "--expect", str(exp), "--scores", str(out)]) == (1 if bad else 0)
        files.append(str(out))
    said = capsys.readouterr().out
    assert "120 of 120 test conversations ended right" in said and "90 of 120" in said
    assert "phone: 30 of 60 right" in said and "email: 60 of 60 right" in said and "secret" not in said
    assert cli.main(["check", *files, "--scorer", expect.SCORE]) == 1
    split = {g["segment"]: g["worse"] for g in json.loads(capsys.readouterr().out)["segments"]}
    assert split == {"phone": True, "email": False}   # a loss in one kind is named, not averaged away


def test_a_misspelt_never_is_said_out_loud():
    cases = expect.load(json.dumps({"run_id": "c", "never": ["send_txt", "book"]}))
    r = expect.report(cases, [_run("c", _tool("send_text")), _run("d", _tool("book"))])
    assert r["never_seen"] == ["send_txt"] and "A misspelt one would look the same" in expect.plain(r)


def test_counts_only_names_no_step(tmp_path, capsys):
    log, exp = tmp_path / "l.json", tmp_path / "e.jsonl"
    log.write_text(json.dumps(_run("a", _tool("book"))))
    exp.write_text(json.dumps({"run_id": "a", "never": ["charge"]}))
    for more in ([], ["--json"]):
        cli.main(["runs", str(log), "--expect", str(exp), "--counts-only", *more])
        assert "charge" not in capsys.readouterr().out


def test_scores_need_an_expectation(tmp_path, capsys):
    log = tmp_path / "l.json"
    log.write_text(json.dumps(_run("a", _tool("book"))))
    assert cli.main(["runs", str(log), "--scores", str(tmp_path / "s.jsonl")]) == 2
    assert "--expect" in capsys.readouterr().out


def test_things_are_compared_the_way_the_readme_says():
    """An outsider who had read only the pages guessed four of these (60 unseen conversations, 2026-12-27)."""
    from margin_referee.expect import same
    assert same(41.2, "41.20") and not same("41.2", "41.20")
    assert same(" Room 4", "Room 4") and not same("Room 4", "room 4")
    assert not same(True, "true") and not same(True, 1) and not same(True, None)
    assert same({"a": {"b": 1}}, {"a": {"b": 1, "c": 2}}) and not same([1, 2], [1, 2, 3])
