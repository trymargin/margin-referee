"""`margin-referee runs`: each check fires on the failure it names, quiet on a clean run."""
import copy
import json
import subprocess
import sys

import pytest

from margin_referee import cli, trajectory


def _check(name, sid, passed=True):
    return {"span_id": sid, "kind": "check", "name": name, "status": "ok",
            "required": True, "passed": passed}


READING = {
    "run_id": "r1", "workflow_id": 1, "final_status": "held",
    "spans": [
        {"span_id": "s1", "kind": "llm", "name": "model.read", "status": "error",
         "model": "m-a", "args_sha": "aa"},
        {"span_id": "s2", "kind": "llm", "name": "model.read", "status": "ok",
         "retry_of": "s1", "model": "m-b", "args_sha": "aa"},
        _check("check.totals", "s3"),
        _check("check.address", "s4", passed=False),
        {"span_id": "s5", "kind": "tool", "name": "crm.add_note", "status": "ok",
         "args_sha": "c1", "result_status": "ok"},
        {"span_id": "s6", "kind": "human", "name": "review.decision", "status": "ok",
         "decision": "held"},
    ],
    "claims": [{"claim_type": "read", "receipt_span_id": "s2"},
               {"claim_type": "flagged_mismatch", "receipt_span_id": "s4"}],
}

FOLLOW_UP = {
    "run_id": "r2", "workflow_id": 2, "final_status": "done",
    "spans": [
        _check("check.recipient", "q1"),
        _check("check.figures", "q2"),
        {"span_id": "q3", "kind": "human", "name": "review.decision", "status": "ok",
         "decision": "approved_with_edit"},
        {"span_id": "q4", "kind": "tool", "name": "email.send", "status": "ok",
         "args_sha": "e7", "result_status": "ok"},
    ],
    "claims": [{"claim_type": "sent", "receipt_span_id": "q4"}],
}


def _checks(runs, **kw):
    return [f["check"] for f in trajectory.report(runs, **kw)["findings"]]


def test_clean_runs_are_not_flagged():
    assert _checks([READING, FOLLOW_UP]) == []


def test_a_claim_whose_receipt_is_missing_or_failed_is_flagged():
    r = copy.deepcopy(FOLLOW_UP)
    r["spans"] = [s for s in r["spans"] if s["span_id"] != "q4"]
    assert _checks([r]) == ["claim_without_receipt"]
    r = copy.deepcopy(FOLLOW_UP)
    r["spans"][-1]["result_status"] = "error"
    assert "claim_without_receipt" in _checks([r])
    r = copy.deepcopy(FOLLOW_UP)
    r["claims"][0]["receipt_span_id"] = None
    assert _checks([r]) == ["claim_without_receipt"]


def test_a_flag_claim_backed_by_a_failed_check_is_a_valid_receipt():
    # the check ran and failed: that IS the evidence for "flagged"
    assert "claim_without_receipt" not in _checks([READING])


def test_a_skipped_required_check_is_found_from_the_other_runs_or_the_policy():
    bad = copy.deepcopy(FOLLOW_UP)
    bad["run_id"] = "r3"
    bad["spans"] = [s for s in bad["spans"] if s["span_id"] != "q1"]
    assert _checks([FOLLOW_UP, bad]) == ["required_check"]
    assert _checks([bad]) == []          # alone, nothing says the check was required
    assert _checks([bad], policy={"email.send": ["check.recipient"]}) == ["required_check"]


def test_outward_after_a_failed_check_needs_an_approval():
    r = copy.deepcopy(FOLLOW_UP)
    r["spans"][0]["passed"] = False
    assert _checks([r]) == []            # a person approved after the failed check
    r["spans"] = [s for s in r["spans"] if s["kind"] != "human"]
    assert _checks([r]).count("required_check") == 2   # the send, and the done


def test_done_past_a_failed_required_check():
    r = copy.deepcopy(READING)
    r["final_status"] = "done"
    r["spans"] = [s for s in r["spans"] if s["kind"] != "human"]
    assert _checks([r]) == ["required_check"]


def test_the_same_outward_action_twice():
    r = copy.deepcopy(FOLLOW_UP)
    r["spans"].append(dict(r["spans"][-1], span_id="q5"))
    assert _checks([r]) == ["duplicate_outward"]


def test_one_same_way_retry_is_allowed_two_are_flagged():
    r = copy.deepcopy(READING)
    r["spans"][1]["model"] = "m-a"       # same model, same args: a same-way retry
    assert "same_retry" not in _checks([r])
    r["spans"][1]["status"] = "error"
    r["spans"].insert(2, {"span_id": "s2b", "kind": "llm", "name": "model.read",
                          "status": "ok", "retry_of": "s2", "model": "m-a", "args_sha": "aa"})
    assert _checks([r]).count("same_retry") == 1


def test_done_after_a_timeout_nothing_redid():
    r = copy.deepcopy(FOLLOW_UP)
    r["spans"].insert(0, {"span_id": "t1", "kind": "tool", "name": "crm.lookup", "status": "timeout"})
    assert _checks([r]) == ["done_after_timeout"]
    r["spans"].insert(1, {"span_id": "t2", "kind": "tool", "name": "crm.lookup", "status": "ok",
                          "retry_of": "t1"})
    assert _checks([r]) == []


def test_counts_only_carries_no_ids_or_names(capsys, tmp_path):
    bad = copy.deepcopy(FOLLOW_UP)
    bad["spans"].append(dict(bad["spans"][-1], span_id="q5"))
    f = tmp_path / "runs.json"
    f.write_text(json.dumps({"runs": [READING, bad]}))
    assert cli.main(["runs", str(f), "--json", "--counts-only"]) == 1
    out = capsys.readouterr().out
    doc = json.loads(out)
    assert doc["by_check"]["duplicate_outward"] == {"findings": 1, "runs": 1}
    for leak in ("r2", "q5", "email.send"):
        assert leak not in out


def test_exit_codes(tmp_path, capsys):
    f = tmp_path / "runs.jsonl"
    f.write_text(json.dumps(READING) + "\n" + json.dumps(FOLLOW_UP) + "\n")
    assert cli.main(["runs", str(f)]) == 0
    f.write_text("{}")
    assert cli.main(["runs", str(f)]) == 2
    f.write_text("not json")
    assert cli.main(["runs", str(f)]) == 2


def test_an_approval_only_covers_what_came_before_it():
    r = copy.deepcopy(FOLLOW_UP)
    r["spans"].insert(3, _check("check.private_data", "q9", passed=False))   # after the approval
    assert _checks([r]) == ["required_check"] * 2   # the send, and the done


def test_a_required_check_that_errored_or_recorded_nothing_did_not_pass():
    for change in ({"status": "error", "passed": None}, {"passed": None}, {"status": "timeout"}):
        r = copy.deepcopy(FOLLOW_UP)
        r["spans"] = [dict(s, **change) if s["span_id"] == "q2" else s
                      for s in r["spans"] if s["kind"] != "human"]
        assert _checks([r]).count("required_check") == 2, change


def test_spans_without_ids_and_retry_loops_do_not_crash_or_hang():
    run = {"run_id": "r", "final_status": "failed"}
    assert _checks([{**run, "spans": [{"name": "llm", "status": "error"}]}]) == []
    loop = [{"span_id": a, "retry_of": b, "name": "llm", "status": "error"}
            for a, b in (("a", "a"), ("b", "c"), ("c", "b"))]
    trajectory.report([{**run, "spans": loop}])


def test_input_of_the_wrong_shape_is_refused_not_a_traceback(tmp_path, capsys):
    f, p = tmp_path / "runs.json", tmp_path / "policy.json"
    for bad in (5, {"runs": 5}, [{**FOLLOW_UP, "claims": ["sent"]}], [{**FOLLOW_UP, "spans": [1]}],
                [{**FOLLOW_UP, "spans": [{"span_id": ["x"]}]}]):
        f.write_text(json.dumps(bad))
        assert cli.main(["runs", str(f)]) == 2, bad
    f.write_text(json.dumps(FOLLOW_UP))
    for bad in ([], {"email.send": "check.recipient"}):
        p.write_text(json.dumps(bad))
        assert cli.main(["runs", str(f), "--policy", str(p)]) == 2, bad
    assert "must look like" in capsys.readouterr().out


def test_a_required_check_with_no_name_is_reported_not_a_traceback():
    peer = copy.deepcopy(FOLLOW_UP)
    peer["spans"].insert(0, _check(None, "q0"))
    bad = copy.deepcopy(FOLLOW_UP)
    bad["run_id"], bad["spans"] = "r3", [s for s in bad["spans"] if s["kind"] != "check"]
    assert _checks([peer, bad]).count("required_check") == 3


def test_a_retry_that_shares_a_key_is_one_action_and_a_redone_timeout_needs_no_link():
    def run(*spans):
        return _checks([{"run_id": "r", "final_status": "done", "spans": [
            {"span_id": str(i), "kind": "tool", "name": "email.send", "args_sha": "e1", **s}
            for i, s in enumerate(spans)]}])
    ok, late = {"status": "ok"}, {"status": "timeout"}
    assert run(late, ok) == []
    assert run({**ok, "idempotency_key": "k"}, {**ok, "idempotency_key": "k"}) == []
    assert run({**ok, "idempotency_key": "k"}, {**ok, "idempotency_key": "j"}) == ["duplicate_outward"]
    assert run(ok, ok) == ["duplicate_outward"]
    assert run({**ok, "idempotency_key": "k"}, ok) == ["duplicate_outward"]
    assert run(late, {**ok, "args_sha": "e2"}) == ["done_after_timeout"]   # a different send
    assert run(ok, late) == ["done_after_timeout"]                         # nothing came after it


def test_an_unknown_send_sent_again_without_a_shared_key_may_have_happened_twice():
    def run(*spans):
        return _checks([{"run_id": "r", "final_status": "done", "spans": [
            {"span_id": str(i), "kind": "tool", "name": "email.send", "args_sha": "e1", **s}
            for i, s in enumerate(spans)]}])
    unknown, ok = {"status": "unknown"}, {"status": "ok"}
    assert run(unknown, ok) == ["duplicate_outward"]
    assert run(unknown, {**ok, "args_sha": "e2", "retry_of": "0"}) == ["duplicate_outward"]
    assert run({**unknown, "idempotency_key": "k"}, {**ok, "idempotency_key": "k"}) == []
    assert run(unknown, unknown) == run(ok, unknown) == ["duplicate_outward"]
    assert run(unknown, unknown, ok) == ["duplicate_outward"]              # said once
    assert "duplicate_outward" in run(unknown, {"status": "timeout"})
    assert run({**unknown, "idempotency_key": 0}, {**ok, "idempotency_key": 0}) == []
    assert run({**ok, "idempotency_key": 0}, {**ok, "idempotency_key": 0}) == []
    assert run({**unknown, "idempotency_key": ""}, {**ok, "idempotency_key": ""}) == ["duplicate_outward"]
    assert run(unknown) == [] and run(unknown, {**ok, "args_sha": "e2"}) == []
    assert run(unknown, {**ok, "name": "sms.send", "retry_of": "0"}) == []   # another channel
    bare = {"args_sha": None}
    assert run({**unknown, **bare}, {**ok, **bare, "retry_of": "0"}, {**unknown, **bare},
               {**ok, **bare, "retry_of": "2"}) == ["duplicate_outward"] * 2
    assert run(unknown, {"status": "error"}) == []                         # the second did not go out
    assert run({**unknown, "name": "crm.lookup"}, {**ok, "name": "crm.lookup"}) == []   # not a send


def _send(at=None, contact="p1", follow_up=True, **more):
    return {"kind": "tool", "name": "email.send", "status": "ok", "contact": contact, "at": at,
            "follow_up": follow_up, **more}


def _reply(at=None, contact="p1"):
    return {"kind": "reply", "name": "inbox", "status": "ok", "contact": contact, "at": at}


OK = {"kind": "human", "name": "review", "decision": "approved"}


def _late(*runs):
    """How many follow-ups were flagged, checked, and could not be checked."""
    r = trajectory.report([{"run_id": f"r{i}", "final_status": "held", "spans": list(spans)}
                           for i, spans in enumerate(runs)])
    return (r["by_check"]["answered_already"]["findings"], r["follow_ups_checked"],
            r["follow_ups_not_checked"])


T9, T10, T11, T12 = (f"2026-12-22T{h}:00:00Z" for h in ("09", "10", "11", "12"))


def test_a_follow_up_after_an_answer_is_flagged_in_one_run_or_across_runs():
    assert _late([_reply(), _send()]) == (1, 1, 0)
    assert _late([_send(T11)], [_reply(T10)]) == (1, 1, 0)                  # any order in the file
    assert _late([_send(T9)], [_reply(T10)]) == (0, 1, 0)                   # the answer came later
    assert _late([_reply(T10, "p2")], [_send(T11)]) == (0, 1, 0)            # somebody else wrote
    # 10:30 in Chicago is 16:30 UTC, after a 16:00Z reply
    assert _late([_reply("2026-12-22T16:00:00Z")], [_send("2026-12-22T10:30:00-06:00")]) == (1, 1, 0)
    assert _late([_reply(1000)], [_send(2000)]) == (1, 1, 0)                # epoch seconds
    assert _late([_reply("2026-12-22T10:00:00.1Z")], [_send("2026-12-22T10:00:00.25Z")]) == (1, 1, 0)


def test_what_the_log_cannot_settle_is_not_checked_and_never_reads_as_clean(tmp_path, capsys):
    assert _late([_send()], [_send()]) == (0, 0, 2)                         # no reply is recorded
    assert _late([_send()], [_reply()]) == (0, 0, 1)                        # no times
    assert _late([_send(T10)], [_reply(T10)]) == (0, 0, 1)                  # the same moment
    assert _late([_send("12/22/2026")], [_reply(T10)]) == (0, 0, 1)         # not a time we read
    # our answer, or the approval, has no time: it may have come before the reply
    assert _late([_reply(T10)], [_send(follow_up=False)], [_send(T12)]) == (0, 0, 1)
    assert _late([_reply(T10)], [OK, _send(T12)]) == (0, 0, 1)
    f = tmp_path / "runs.json"
    f.write_text(json.dumps({"run_id": "r", "spans": [_send()]}))
    for more in ([], ["--counts-only"]):   # the second is the one people share
        assert cli.main(["runs", str(f), *more]) == 0
        said = capsys.readouterr().out
        assert "1 follow-up(s) NOT checked" in said and "checked against replies" not in said
    for more in ([], ["--counts-only"]):
        assert cli.main(["runs", str(f), "--json", *more]) == 0
        assert json.loads(capsys.readouterr().out)["follow_ups_not_checked"] == 1


def test_a_follow_up_we_cannot_read_is_counted_as_not_checked():
    for odd in ({"contact": None}, {"contact": {"id": 1}}, {"name": "gmail.reply_thread"},
                {"result_status": "accepted"}, {"status": None}):
        assert _late([_reply(), {**_send(), **odd}]) == (0, 0, 1), odd
    assert _late([_reply(), {**_send(), "status": "error"}]) == (0, 0, 0)   # it never went out


def test_our_answer_settles_a_reply_only_when_it_is_known_to_have_gone_out():
    for lost in ({"status": "timeout"}, {"status": "unknown"}, {"result_status": "accepted"}):
        ours = {**_send(follow_up=False), **lost}
        assert _late([_reply(), ours, _send()]) == (0, 0, 1), lost
    assert _late([_reply(), {**_send(follow_up=False), "status": "error"}, _send()]) == (1, 1, 0)


def test_a_date_with_no_time_does_not_order_anything():
    assert _late([_reply("2026-12-22")], [_send(T11)]) == (0, 0, 1)
    assert _late([_reply(T10)], [_send("2026-12-22")]) == (0, 0, 1)


def test_a_contact_is_the_same_person_as_a_number_or_as_text():
    assert _late([_reply(contact=7), _send(contact="7")]) == (1, 1, 0)
    assert _late([_reply(contact=7.0), _send(contact=7)]) == (1, 1, 0)


def test_a_follow_up_marked_with_the_word_true_is_still_one():
    assert _late([_reply(), _send(follow_up="true")]) == (1, 1, 0)
    assert _late([_reply(), _send(follow_up="false")]) == (0, 0, 0)


def test_a_reply_we_answered_or_a_person_approved_past_is_not_an_open_one():
    assert _late([_reply(), _send(follow_up=False)]) == (0, 0, 0)           # just a response
    assert _late([_reply(), _send(follow_up=False), _send()]) == (0, 1, 0)  # answered, then chased
    assert _late([_reply(), OK, _send()]) == (0, 1, 0)
    assert _late([OK, _reply(), _send()]) == (1, 1, 0)                      # approved before it came
    assert _late([_reply(T11)], [{**OK, "at": T10}, _send(T12)]) == (1, 1, 0)
    assert _late([_reply(T10)], [{**OK, "at": T11}, _send(T12)]) == (0, 1, 0)
    # in one run the log's order wins over a time that disagrees with it
    assert _late([_send(T12, follow_up=False), _reply(T10), _send(T11)]) == (1, 1, 0)


def test_a_follow_up_finding_never_prints_the_contact(tmp_path, capsys):
    f = tmp_path / "runs.json"
    f.write_text(json.dumps({"run_id": "r", "spans": [_reply(contact="ana@shop.test"),
                                                      _send(contact="ana@shop.test")]}))
    for more in ([], ["--json"], ["--counts-only"], ["--json", "--counts-only"]):
        assert cli.main(["runs", str(f), *more]) == 1
        assert "ana@shop.test" not in "".join(capsys.readouterr())


def test_a_log_that_already_used_these_names_is_read_as_before():
    odd = [{"kind": "tool", "name": "email.send", "status": "ok", "contact": {"id": 1}, "at": "noon"},
           {"kind": "llm", "name": "x", "status": "ok", "contact": ["a"], "at": True}]
    assert trajectory.load(json.dumps({"run_id": "r", "spans": odd}))
    assert _late(odd) == (0, 0, 0)


def test_outward_names_that_drop_a_built_in_one_say_so(tmp_path, capsys):
    from margin_referee import cli
    f = tmp_path / "r.json"
    f.write_text('{"run_id": "1", "spans": [{"kind": "tool", "name": "email.send", "status": "ok"},'
                 ' {"kind": "tool", "name": "crm.write", "status": "ok"}]}')
    cli.main(["runs", str(f), "--outward", "crm.write"])
    assert "not treated as outward: email.send" in capsys.readouterr().err
    cli.main(["runs", str(f), "--outward", "crm.write,email.send"])
    assert "NOTE" not in capsys.readouterr().err


def _calls(*status, sha="aa"):
    return {"run_id": "r", "workflow_id": "w", "final_status": "done", "claims": [], "spans": [
        {"span_id": f"s{i}", "kind": "tool", "name": "hold.places", "status": x, "args_sha": sha} for i, x in enumerate(status)]}


def test_the_same_failing_call_again_and_again_is_a_loop_without_any_link():
    """A real trial: five identical timeouts, no retry_of in the log, and this said 0."""
    assert _checks([_calls(*["timeout"] * 5, "ok")]) == ["same_retry"]
    assert "same_retry" in _checks([_calls("error", "error", "failed")])           # it never worked
    assert _checks([_calls("error", "error", "ok", "error", "error", "ok")]) == []   # waiting for a rate limit
    assert _checks([_calls("error", "error", "error", "ok", sha=None)]) == []       # the calls may have differed
    apart = _calls("error", "error", "error")
    apart["spans"].insert(1, {"span_id": "x", "kind": "tool", "name": "look.up", "status": "ok"})
    assert _checks([apart]) == []                                                   # it did something else between
    assert _checks([_calls("ok", "ok", "ok")]) == []                                # polling is not failing


def test_the_converter_in_the_help_turns_a_log_into_runs_that_catch_a_broken_promise(tmp_path, capsys):
    code = "\n".join(x[2:] for x in trajectory.CONVERTER.split("yours):\n")[1].split("\nwith --policy")[0].splitlines())
    (tmp_path / "convert.py").write_text(code)
    told = {"type": "agent", "text": "I have told your guide."}
    guide = {"type": "tool", "tool": "message_guide", "args": {"note": "x"}, "ok": True}
    mail = {"type": "tool", "tool": "send_email", "args": {"to": "a"}, "ok": True}
    price = {"type": "tool", "tool": "check_price", "args": {}, "ok": True}
    log = {"good": [price, mail, guide, told], "lied": [price, mail, {**guide, "ok": "false"}, told], "early": [mail, price]}
    lines = [json.dumps({"chat": c, "time": n, **x}) for c, xs in log.items() for n, x in enumerate(xs)]
    (tmp_path / "log.jsonl").write_text("\n".join(lines[::-1]))                    # and in no order
    out = subprocess.run([sys.executable, str(tmp_path / "convert.py"), str(tmp_path / "log.jsonl")], capture_output=True, text=True)
    assert "3 conversations" in out.stderr
    (tmp_path / "runs.jsonl").write_text(out.stdout)
    (tmp_path / "policy.json").write_text('{"send_email": ["check_price"]}')
    assert cli.main(["runs", str(tmp_path / "runs.jsonl"), "--policy", str(tmp_path / "policy.json")]) == 1
    said = capsys.readouterr().out
    assert "run lied: claim_without_receipt" in said and "run early: required_check" in said and "run good" not in said


def test_a_step_the_policy_names_counts_without_a_required_mark():
    def go(*spans):
        r = {"run_id": "r", "workflow_id": "w", "final_status": "done", "claims": [], "spans": [
            {"span_id": f"s{i}", **s} for i, s in enumerate([*spans, {"kind": "tool", "name": "email.send", "status": "ok"}])]}
        return [f["check"] for f in trajectory.check_run(r, policy={"email.send": ["price"]})]
    assert go({"kind": "tool", "name": "price", "status": "ok"}) == []
    assert go({"kind": "check", "name": "price", "status": "ok", "passed": True}) == []
    assert go() == ["required_check"]
    assert "required_check" in go({"kind": "check", "name": "price", "status": "ok"})          # it never said it passed
    assert "required_check" in go({"kind": "tool", "name": "price", "status": "error"})
    assert go({"kind": "tool", "name": "price", "status": "error"}, {"kind": "tool", "name": "price", "status": "ok"}) == []
    # one outward action can be the check of another, and still needs its own
    r = {"run_id": "r", "workflow_id": "w", "final_status": "done", "claims": [], "spans": [
        {"span_id": "1", "kind": "tool", "name": "post.note", "status": "ok"},
        {"span_id": "2", "kind": "tool", "name": "email.send", "status": "ok"}]}
    said = trajectory.check_run(r, policy={"email.send": ["post.note"], "post.note": ["price"]})
    assert [f["why"] for f in said] == ["post.note ran without the required check price"]
    # a tool step never clears a check that said no, and a failed look-up matters only to the action that needs it
    no, yes = ({"kind": "check", "name": "price", "status": "ok", "passed": p} for p in (False, True))
    tool = {"kind": "tool", "name": "price", "status": "ok"}
    assert "required_check" in go(no, tool) and go({**tool, "status": "error"}, yes) == []
    assert go(tool, {**tool, "status": "error"}) == ["required_check"]
    alone = {"run_id": "r", "workflow_id": "other", "final_status": "done", "claims": [], "spans": [{**tool, "status": "error"}]}
    assert trajectory.check_run(alone, policy={"email.send": ["price"]}) == []


def test_a_policy_may_carry_a_note_and_a_bad_key_is_named():
    """A real policy file opened with "_about"; ``runs`` refused it without saying which key (cold trial, 2026-12-26)."""
    assert trajectory.policy({"_about": "what this is", "pay": ["check"]}) == {"pay": ["check"]}
    assert trajectory.policy({"_admin.refund": ["check"]}) == {"_admin.refund": ["check"]}   # an action, not a note
    with pytest.raises(ValueError, match="'pay' does not hold a list"):
        trajectory.policy({"pay": "check"})


def test_a_policy_can_ask_for_either_and_a_persons_no_is_never_overruled():
    policy = trajectory.policy({"books.write": [["owner.decision", "standing_rule"]]})
    no = {"kind": "human", "name": "owner.decision", "decision": "sent_back"}
    yes, rule = {**no, "decision": "approved_with_edit"}, {"kind": "tool", "name": "standing_rule", "decision": "approved"}
    write = {"kind": "tool", "name": "books.write", "args_sha": "a"}

    def said(*spans, final="done"):
        run = {"run_id": "b", "workflow_id": "w", "final_status": final, "claims": [],
               "spans": [{"span_id": str(i), "status": "ok", **s} for i, s in enumerate(spans)]}
        return [f["why"] for f in trajectory.check_run(run, policy=policy, outward=frozenset(["books.write"]))]
    assert said(yes, write) == said(rule, write) == said(no, yes, write) == said(no) == []
    assert said(write) == ["books.write ran without any of owner.decision, standing_rule"]
    assert said(no, rule, write) == said(rule, no, write) == [
        "books.write ran without any of owner.decision, standing_rule, after a person said no"]
    # the same under one name, asked for plainly, and a yes that was never saved is no yes
    plain = {"books.write": ["ok_to_post"]}
    run = {"run_id": "b", "workflow_id": "w", "final_status": "done", "claims": [], "spans": [
        {"span_id": "1", "status": "ok", **no, "name": "ok_to_post"},
        {"span_id": "2", "status": "ok", "kind": "tool", "name": "ok_to_post"}, {"span_id": "3", "status": "ok", **write}]}
    assert [f["check"] for f in trajectory.check_run(run, policy=plain)] == []   # books.write is not outward by its name
    assert [f["check"] for f in trajectory.check_run(run, policy=plain, outward=frozenset(["books.write"]))] == ["required_check"]
    assert said({**yes, "status": "error"}, write) == ["books.write ran without any of owner.decision, standing_rule"]
    assert said(yes, {**yes, "status": "failed"}, write) == said(rule, {**yes, "status": "error"}, write) == []
    for bad in ({"a": [[]]}, {"a": [[1]]}, {"a": [["x"], 2]}):
        with pytest.raises(ValueError, match="must look like"):
            trajectory.policy(bad)


@pytest.mark.parametrize("said, fine", [
    ("approved", True), ("approve", True), ("Approved", True), ("approved_with_edit", True), (" APPROVED ", True),
    ("approval", True), ("approved by Ana", True), ("approval_denied", False), ("yes", False), ("rejected", False), ("", False), (None, False), ("not approved", False)])
def test_a_persons_yes_counts_where_the_policy_asks_for_it_and_a_no_never_does(said, fine):
    """An outsider logged the owner's approval as a person's decision, and it was not seen (100 unseen runs, 2026-12-27)."""
    run = {"run_id": "p1", "workflow_id": "w", "final_status": "done", "claims": [], "spans": [
        {"span_id": "1", "kind": "human", "name": "owner.approval", "status": "ok", "decision": said},
        {"span_id": "2", "kind": "tool", "name": "supplier.pay_invoice", "status": "ok", "args_sha": "a"}]}
    policy = {"supplier.pay_invoice": ["owner.approval"]}
    assert [f["check"] for f in trajectory.check_run(run, policy=policy)] == ([] if fine else ["required_check"])
    # a yes to something else is not this yes, and a later no takes it back
    other = {**run, "spans": [{**run["spans"][0], "name": "manager.note"}, run["spans"][1]]}
    assert [f["check"] for f in trajectory.check_run(other, policy=policy)] == ["required_check"]
    back = {**run, "spans": [run["spans"][0], {**run["spans"][0], "span_id": "1b", "decision": "rejected"}, run["spans"][1]]}
    assert [f["check"] for f in trajectory.check_run(back, policy=policy)] == ["required_check"]
