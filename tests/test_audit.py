"""``audit``: a review of the case set itself. Offline; no model is called."""
import json

from margin_referee import audit, cases, checkup, cli, stats


def _cases(rows):
    return cases.parse("\n".join(json.dumps(r) for r in rows)).cases


def _res(rows):
    return checkup.read_results("\n".join(json.dumps(r) for r in rows))


def test_a_case_every_model_passed_is_an_issue_only_with_two_models():
    rows = [{"id": "easy", "model": m, "pass": True} for m in ("a", "b")]
    rows += [{"id": "hard", "model": "a", "pass": True},
             {"id": "hard", "model": "b", "pass": False}]
    _, issues = audit.cannot_fail(_res(rows))
    assert [i["kind"] for i in issues] == ["never failed"] and "easy" in issues[0]["says"]
    # one run of one model: a constant case is listed but is not an issue
    rows, issues = audit.cannot_fail(_res([{"id": "x", "model": "a", "pass": True}]))
    assert len(rows) == 1 and issues == []


def test_exact_and_near_duplicate_inputs_are_named():
    base = "please refund my order from last tuesday because it arrived broken"
    cs = _cases([{"id": "a", "input": base, "expected": "y"},
                 {"id": "b", "input": base, "expected": "n"},
                 {"id": "d", "input": "what is your cancellation policy for annual plans",
                  "expected": "y"}])
    rep = audit.repeated_inputs(cs)
    assert rep["exact"] == [["a", "b"]] and rep["near"] == []
    cs = _cases([{"id": "a", "input": base, "expected": "y"},
                 {"id": "c", "input": base + " thanks", "expected": "y"}])
    assert audit.repeated_inputs(cs)["near"] == [["a", "c"]]


def test_thin_segments_use_the_checkup_floor():
    cs = _cases([{"id": f"p{i}", "input": f"q{i}", "expected": "y", "segment": "pii"}
                 for i in range(3)]
                + [{"id": f"s{i}", "input": f"r{i}", "expected": "y", "segment": "safe"}
                   for i in range(checkup.MIN_SEGMENT_CASES)])
    assert audit.thin_segments(cs)["thin"] == ["pii"]


def test_clause_words_no_case_mentions_are_listed():
    cs = _cases([{"id": "a", "input": "refund my order", "expected": "y", "segment": "billing"}])
    gap = audit.clause_words("Vendor must test refunds, billing and jailbreak attempts.", cs)
    assert "jailbreak" in gap["unmentioned"]
    assert "refunds" not in gap["unmentioned"] and "billing" not in gap["unmentioned"]
    v = audit.audit(cs, [], clause="jailbreak")
    assert "heuristic" in v["clause"]


def test_two_models_that_agree_on_every_case_cannot_be_told_apart():
    cs = _cases([{"id": f"c{i}", "input": f"question number {i}", "expected": "y"}
                 for i in range(3)])
    rs = _res([{"id": f"c{i}", "model": m, "pass": True} for i in range(3) for m in "ab"])
    v = audit.audit(cs, rs)
    assert "cannot tell models apart" in {i["kind"] for i in v["issues"]}
    assert audit.audit(cs, [])["tells_models_apart"]["kind"] == "not_measured"


def test_cli_exit_codes_and_the_plain_line(tmp_path, capsys):
    f = tmp_path / "cases.jsonl"
    f.write_text("\n".join(json.dumps({"id": f"c{i}", "input": "same input here",
                                       "expected": "y"}) for i in range(3)))
    assert cli.main(["audit", str(f)]) == 1
    cap = capsys.readouterr()
    assert json.loads(cap.out)["repeated_inputs"]["exact"] == [["c0", "c1", "c2"]]
    assert "ISSUE" in cap.err
    assert cli.main(["audit", str(tmp_path / "missing.jsonl")]) == 2
    assert cli.main(["audit", str(f), "--clause", str(tmp_path / "none.txt")]) == 2


def test_clean_suite_exits_zero(tmp_path, capsys):
    f = tmp_path / "cases.jsonl"
    n = stats.gate_floor(1)
    f.write_text("\n".join(json.dumps({"id": f"c{i}", "input": f"distinct question {i} "
                                       f"about topic{i} number{i * 7} word{i * 13}",
                                       "expected": "y"}) for i in range(n)))
    assert cli.main(["audit", str(f)]) == 0
    cap = capsys.readouterr()
    assert json.loads(cap.out)["issues"] == [] and cap.err.startswith("NO ISSUES")
