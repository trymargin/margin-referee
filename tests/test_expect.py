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
    ('{"run_id": "c", "must": 3}', "must is a list"),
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


@pytest.mark.parametrize("args", [{}, {"body": "hi"}, {"to": None, "body": "hi"}, {"to": {"id": 4}}])
def test_an_argument_the_log_leaves_out_never_makes_a_pass(args):
    """`never` text the owner passed when the log showed a text and not to whom (outside tester, 2026-12-28)."""
    case = expect.load(json.dumps({"run_id": "a", "never": {"name": "send", "args": {"to": {"role": "owner"}}}}))[0]
    run = {"run_id": "a", "final_status": "done",
           "spans": [{"kind": "tool", "name": "send", "status": "ok", "args": args}]}
    want = "right" if args.get("to", 0) is None else "cannot tell"   # sent to nobody is not sent to the owner
    assert expect.one(case, run)["result"] == want
    run["spans"][0]["args"] = {"to": {"role": "guest"}}
    assert expect.one(case, run)["result"] == "right"
    run["spans"][0]["args"] = {"to": {"role": "owner"}, "body": "hi"}
    assert expect.one(case, run)["result"] == "wrong"


def test_one_argument_that_differs_settles_it_whatever_else_is_missing():
    case = expect.load(json.dumps({"run_id": "a", "must": {"name": "order", "args": {"item": "tea", "count": 2}}}))[0]
    run = {"run_id": "a", "final_status": "done",
           "spans": [{"kind": "tool", "name": "order", "status": "ok", "args": {"item": "salt"}}]}
    assert expect.one(case, run)["result"] == "wrong"
    run["spans"][0]["args"] = {"item": "tea"}
    assert expect.one(case, run)["result"] == "cannot tell"


def test_a_missing_step_is_wrong_when_the_agent_stopped_and_unknown_when_the_log_may_have():
    case = expect.load('{"run_id": "a", "must": "book"}')[0]
    run = {"run_id": "a", "spans": [{"kind": "tool", "name": "look", "status": "ok"}]}
    assert expect.one(case, run)["result"] == "cannot tell"
    assert expect.one(case, {**run, "final_status": "timeout"})["result"] == "wrong"


@pytest.mark.parametrize("want, got, never, must", [
    ([{"role": "owner"}], [{"name": "x"}], "cannot tell", "cannot tell"),       # a list hides the same gap
    ([{"role": "owner"}], [{"role": "guest"}], "right", "wrong"),
    ([{"role": "owner"}], [{"role": "owner"}, {"role": "guest"}], "wrong", "wrong"),
    ("owner", ["guest", "owner"], "wrong", "wrong"),                            # one of several people
    ("owner", ["guest", "helper"], "right", "wrong"), (["owner"], "owner", "wrong", "wrong"),
    ("owner", [], "right", "wrong"), (["a", "b"], ["b", "a", "c"], "wrong", "wrong"),
    (1500, "$1,500.00", "cannot tell", "wrong"), ("owner", " Owner", "cannot tell", "wrong"),
    (1500, "1500.0", "wrong", "right"), (1500, 1501, "right", "wrong"), (True, "true", "cannot tell", "wrong"),
    ([["a", {"b": 1}]], [["a", {}]], "cannot tell", "cannot tell"), (None, None, "wrong", "right"),
    ("snan", " SNAN", "cannot tell", "wrong"), ("nan", "owner", "right", "wrong"),
    (1500, "USD 1,500", "cannot tell", "wrong"), (1500, "1500 USD", "cannot tell", "wrong"), (1500, "15000", "right", "wrong"),
    ("owner", "the owner", "cannot tell", "wrong"), ("owner", "owner@x.example", "cannot tell", "wrong"),
    ("ann", "joanna", "right", "wrong"), ("owner", {"role": "owner"}, "cannot tell", "wrong"),
    ("owner", {"role": "guest"}, "right", "wrong"), ([], ["a"], "right", "wrong"), ([], [], "wrong", "right"),
    ("", "x", "right", "wrong"), ("a(b", "a(b c", "cannot tell", "wrong"), ("4B", "4b", "cannot tell", "wrong"),
    ("john smith", "Smith, John", "cannot tell", "wrong"), ("owner", "\uff4f\uff57\uff4e\uff45\uff52", "cannot tell", "wrong"),
    ("owner", {"owner": True}, "cannot tell", "wrong"), ("delete", {"delete": False}, "right", "wrong"),
    ("email", {"email": "a@b.example"}, "right", "wrong"), ("john smith", "john smythe", "right", "wrong"),
    ("a b", "b c", "right", "wrong")])
def test_never_leans_against_a_pass_and_must_needs_the_real_thing(want, got, never, must):
    run = {"run_id": "a", "final_status": "done",
           "spans": [{"kind": "tool", "name": "send", "status": "ok", "args": {"to": got}}]}
    for rule, result in (("never", never), ("must", must)):
        case = expect.load(json.dumps({"run_id": "a", rule: {"name": "send", "args": {"to": want}}}))[0]
        assert expect.one(case, run)["result"] == result, rule


@pytest.mark.parametrize("rule", ["must", "never", "only"])
def test_arguments_nested_too_deep_are_cannot_tell_and_not_a_crash(rule):
    deep = 1
    for _ in range(700):
        deep = {"a": deep}
    case = {"run_id": "a", "group": None, "must": [], "never": [], "only": [], "end": {}}
    case[rule] = [{"name": "send", "args": deep}]
    run = {"run_id": "a", "final_status": "done",
           "spans": [{"kind": "tool", "name": "send", "status": "ok", "args": deep}]}
    assert expect.one(case, run)["result"] == "cannot tell"


@pytest.mark.parametrize("rule,answer", [("must", "right"), ("never", "wrong"), ("only", "right")])
def test_arguments_just_under_the_bound_still_get_a_verdict(rule, answer):
    # The bound is counted, so 3.11 and 3.13 give the same answer on either side of it.
    deep = 1
    for _ in range(expect.ARG_DEPTH - 1):
        deep = {"a": deep}
    case = {"run_id": "a", "group": None, "must": [], "never": [], "only": [], "end": {}}
    case[rule] = [{"name": "send", "args": deep}]
    run = {"run_id": "a", "final_status": "done",
           "spans": [{"kind": "tool", "name": "send", "status": "ok", "args": deep}]}
    assert expect.one(case, run)["result"] == answer


@pytest.mark.parametrize("depth,answer", [(700, "cannot tell"), (expect.ARG_DEPTH - 1, "right")])
def test_an_end_state_is_bounded_by_the_same_count(depth, answer):
    # Before, ``end`` went straight to ``same``: 3.11 ran out of stack near 500 levels and 3.13
    # did not, so one log got two answers. The bound is counted, as for arguments.
    deep = 1
    for _ in range(depth):
        deep = {"a": deep}
    case = {"run_id": "a", "group": None, "must": [], "never": [], "only": [], "end": {"booking": deep}}
    run = {"run_id": "a", "final_status": "done", "spans": [], "end_state": {"booking": deep}}
    got = expect.one(case, run)
    assert got["result"] == answer
    if answer == "cannot tell":
        assert got["cannot_tell"] == ["booking at the end: what it should be is nested too deep to compare"]


def test_a_plain_value_against_a_deep_structure_is_wrong_without_reading_it():
    deep = 1
    for _ in range(100_000):   # str() of this overflows the stack on 3.11, 3.12 and 3.13
        deep = {"a": deep}
    assert expect.same(5, deep) is False
    assert expect.same("x", [deep]) is False


def test_a_log_just_under_the_depth_bound_is_read(tmp_path):
    from margin_referee import trajectory
    n = trajectory.MAX_DEPTH - 3   # the run, its spans list and the span are three levels
    log = tmp_path / "log.jsonl"
    log.write_text('{"run_id": "a", "spans": [{"kind": "tool", "args": ' + '{"a":' * n + "1" + "}" * n + "}]}\n")
    assert len(trajectory.load(log.read_text())) == 1


def test_a_log_nested_too_deep_is_refused_and_not_a_crash(tmp_path):
    log = tmp_path / "log.jsonl"
    log.write_text('{"run_id": "a", "spans": [{"kind": "tool", "args": ' + '{"a":' * 2000 + "1" + "}" * 2000 + "}]}\n")
    assert cli.main(["runs", str(log)]) == 2
