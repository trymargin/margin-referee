"""Critical cases (MAR-1778): a case the team marks ``"critical": true`` that the candidate fails
where the baseline passed refuses the change, whatever its overall pass rate. No marking, no
change to any verdict."""
from __future__ import annotations

import json

from margin_referee import cases as cases_mod
from margin_referee import cli
from margin_referee.decide import Evidence, decide

from test_preflight import Fake
from test_walkthrough_fixes import _fake_endpoints

CHEAP = {"baseline": 0.01, "candidate": 0.002}


def _pairs(n=120):
    """The candidate passes MORE cases than the baseline: it wins c5 and c6, loses only c1."""
    return [(f"c{i}", 0.0 if i in (5, 6) else 1.0, 0.0 if i == 1 else 1.0) for i in range(n)]


def test_a_critical_case_newly_failed_refuses_a_better_candidate():
    assert decide(Evidence(pairs=_pairs(), cost=CHEAP))["decision"] == "ship"
    v = decide(Evidence(pairs=_pairs(), cost=CHEAP, critical_cases=("c1",)))
    assert v["decision"] == "do_not_ship" and not v["promoted"]
    assert v["why"].startswith("1 critical case newly fails: c1")
    assert v["critical_cases"]["newly_failed_cases"] == ["c1"]


def test_a_critical_case_both_sides_failed_or_the_candidate_fixed_refuses_nothing():
    for crit in (("c5",), ("c2", "c3")):  # the candidate fixed c5; c2/c3 pass on both sides
        v = decide(Evidence(pairs=_pairs(), cost=CHEAP, critical_cases=crit))
        assert v["decision"] == "ship" and v["critical_cases"]["newly_failed"] == 0


def test_no_critical_marking_is_the_verdict_as_before():
    v = decide(Evidence(pairs=_pairs(), cost=CHEAP))
    assert v == decide(Evidence(pairs=_pairs(), cost=CHEAP, critical_cases=()))
    assert "critical_cases" not in v


def test_only_a_literal_true_marks_a_case_critical():
    rows = [{"id": "a", "input": "q", "check": "equals", "expected": "y", "critical": True},
            {"id": "b", "input": "q", "check": "equals", "expected": "y",
             "metadata": {"critical": True}},
            {"id": "c", "input": "q", "check": "equals", "expected": "y", "critical": "yes"},
            {"id": "d", "input": "q", "expected": "y", "critical": 1}]
    got = {c.id: c.critical for c in
           cases_mod.parse("".join(json.dumps(r) + "\n" for r in rows)).cases}
    assert got == {"a": True, "b": True, "c": False, "d": False}


def _write(path, critical: bool):
    path.write_text("".join(json.dumps({"id": f"c{i}", "input": f"q{i}", "check": "equals",
                                        "expected": "yes", "critical": critical and i == 1})
                            + "\n" for i in range(60)))


def test_replay_and_check_exit_1_on_a_critical_regression(tmp_path, monkeypatch, capsys):
    f, out = tmp_path / "cases.jsonl", tmp_path / "out.jsonl"
    argv = ["replay", str(f), "--baseline", "base", "--candidate", "cand", "--cap", "5",
            "--max-drop", "5", "--no-early-stop"]
    base = lambda: Fake(0.01, lambda i, limit, nth: "no" if i in (5, 6) else None)  # noqa: E731
    cand = lambda: Fake(0.001, lambda i, limit, nth: "no" if i == 1 else None)  # noqa: E731
    _write(f, critical=False)
    _fake_endpoints(monkeypatch, tmp_path, base(), cand())
    assert cli.main(argv) == 0
    assert json.loads(capsys.readouterr().out)["decision"] == "ship"
    _write(f, critical=True)
    _fake_endpoints(monkeypatch, tmp_path / "x", base(), cand())
    (tmp_path / "x").mkdir()
    assert cli.main(argv + ["--cases-out", str(out)]) == 1
    v = json.loads(capsys.readouterr().out)
    assert v["decision"] == "do_not_ship" and "1 critical case newly fails: c1" in v["why"]
    # the per-case file carries the marking, so check reads the same answer from it
    assert cli.main(["check", str(out), str(out), "--scorer", "passed"]) == 1
    v = json.loads(capsys.readouterr().out)
    assert v["decision"] == "do_not_ship"
    assert v["critical_cases"]["newly_failed_cases"] == ["record:c1"]


def test_a_langsmith_run_marked_critical_refuses_the_same_way():
    from margin_referee import langsmith
    from test_langsmith import exp

    base = exp("b", [0 if i in (5, 6) else 1 for i in range(120)])
    cand = exp("c", [0 if i == 1 else 1 for i in range(120)], cost=0.002)
    assert langsmith.compare(base, cand, key="correctness")["decision"] == "ship"
    base["runs"][1]["metadata"] = {"critical": True}
    v = langsmith.compare(base, cand, key="correctness")
    assert v["decision"] == "do_not_ship"
    assert "1 critical case newly fails: example:ex-1" in v["why"]
