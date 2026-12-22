"""`margin-referee runs`: each check fires on the failure it names, quiet on a clean run."""
import copy
import json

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
