"""Fixes from the 2026-11-29 cold-customer walkthrough: one number for cases needed, one verdict
vocabulary, per-case results a customer can feed to ``noise`` and ``check``, and a case format
example that parses."""
from __future__ import annotations

import json
import pathlib
import re
from types import SimpleNamespace

from margin_referee import cases as cases_mod
from margin_referee import cli, endpoints, replay, stats

from test_preflight import Fake

EXAMPLE = pathlib.Path(__file__).resolve().parent.parent / "examples" / "cases.example.jsonl"


def _write_cases(path, n):
    path.write_text("".join(json.dumps({"id": f"c{i}", "input": f"q{i}", "check": "equals",
                                        "expected": "yes", "segment": "a" if i % 2 else "b"})
                            + "\n" for i in range(n)))


def _fake_endpoints(monkeypatch, tmp_path, base, cand):
    monkeypatch.setattr(replay, "LEDGER", tmp_path / "ledger.json")
    monkeypatch.setattr(cli, "_endpoint", lambda raw, model: SimpleNamespace(label=model))
    monkeypatch.setattr(endpoints, "chat_for",
                        lambda ep: base if ep.label == "base" else cand)
    monkeypatch.setattr(endpoints, "describe", lambda ep: ep.label)
    monkeypatch.setattr(endpoints, "credit_left", lambda *a: None)


def test_fit_and_replay_state_the_same_number_of_cases_needed(tmp_path, monkeypatch, capsys):
    f = tmp_path / "cases.jsonl"
    _write_cases(f, 60)
    assert cli.main(["fit", str(f)]) == 2
    fit_out = capsys.readouterr()
    size = next(x for x in json.loads(fit_out.out)["lines"] if x["line"] == "size against the bar")
    needed = size["cases_needed"]
    assert needed == stats.smallest_suite(stats.DEFAULT_BASELINE_RATE) == 111
    base, cand = Fake(0.01), Fake(0.001)
    _fake_endpoints(monkeypatch, tmp_path, base, cand)
    code = cli.main(["replay", str(f), "--baseline", "base", "--candidate", "cand", "--cap", "1"])
    err = capsys.readouterr().err
    assert code == 3 and base.calls == cand.calls == 0
    # the replay refuses on the floor, and quotes fit's number: 60 + Add 51 = 111
    assert f"about {needed - 60} more" in err and "Add at least 40 more" in err
    assert f"{needed} at a 90% pass rate" in err
    assert f"the gate needs {stats.gate_floor(1)}" in err
    # the plain fit headline is on stderr, the way the verdict commands have one
    assert "block" in fit_out.err and f"{needed}" in fit_out.err


def test_the_two_numbers_agree_at_every_baseline_rate_and_candidate_count():
    for k in (1, 2, 3):
        for rate in (0.8, 0.9, 0.95, 1.0):
            need, why = stats.needed_words(1, k, rate)
            assert need == stats.smallest_suite(round(rate, 4), candidates=k)
            assert f"the gate needs {stats.gate_floor(k)}" in why and f"{need} at a" in why
            msg = cases_mod.size_refusal(10, stats.gate_floor(k), None, k) \
                if rate == stats.DEFAULT_BASELINE_RATE else ""
            if msg:
                assert f"about {need - 10} more" in msg


def test_a_cases_out_file_feeds_noise_and_check_as_it_is(tmp_path, monkeypatch, capsys):
    f, out = tmp_path / "cases.jsonl", tmp_path / "runs.jsonl"
    _write_cases(f, 12)
    base = Fake(0.01)
    cand = Fake(0.001, lambda i, limit, nth: "no" if i == 3 else None)
    _fake_endpoints(monkeypatch, tmp_path, base, cand)
    code = cli.main(["replay", str(f), "--baseline", "base", "--candidate", "cand", "--cap", "1",
                     "--anyway", "--repeats", "2", "--no-early-stop", "--cases-out", str(out)])
    capsys.readouterr()
    assert code == 2  # twelve cases: too close to call
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(rows) == 12 * 2 * 2  # case x side x run
    row = next(r for r in rows if r["id"] == "c3" and r["side"] == "candidate" and r["run"] == 2)
    assert (row["passed"], row["model"], row["segment"], row["cost"]) == (False, "cand", "a", 0.001)
    assert {r["segment"] for r in rows} == {"a", "b"}
    # noise: the baseline's two runs, no runner written
    assert cli.main(["noise", str(out), "--json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["comparisons"] == 1 and [r["scored"] for r in rep["runs"]] == [12, 12]
    assert cli.main(["noise", str(out), "--side", "candidate", "--json"]) == 0
    assert [r["pass_rate"] for r in json.loads(capsys.readouterr().out)["runs"]] == [
        round(11 / 12, 4)] * 2
    # check: the same file for both sides, each reading its own rows
    assert cli.main(["check", str(out), str(out), "--scorer", "passed"]) == 2
    v = json.loads(capsys.readouterr().out)
    assert (v["lost"], v["won"]) == (1, 0) and v["decision"] == "not_enough_evidence"
    assert v["cost"] != "unknown"
    # fit --results reads it too
    assert cli.main(["fit", str(f), "--results", str(out)]) in (0, 2)
    assert json.loads(capsys.readouterr().out)["models"] == ["base", "cand"]


def test_the_case_format_example_parses_and_fit_runs_on_it(capsys):
    parsed = cases_mod.parse(EXAMPLE.read_text())
    assert parsed.ungraded == []
    assert sorted(c.check for c in parsed.cases) == sorted(cases_mod.CHECKS)
    assert cli.main(["fit", str(EXAMPLE)]) == 2  # twelve cases: too few, and it says so
    out = capsys.readouterr()
    assert json.loads(out.out)["graded"] == 12


def test_the_readme_documents_every_check_and_uses_the_site_words():
    text = (EXAMPLE.parent.parent / "README.md").read_text()
    section = text[text.index("## Case file format"):text.index("## Testing a tool change")]
    for check in cases_mod.CHECKS:
        assert f"`{check}`" in section
    assert "--cases-out" in text
    assert not re.search(r"exit codes? .*\bpromote\b", text, re.I)


def test_the_human_strings_use_the_site_words():
    doc = cli.__doc__
    assert "0 holds up" in doc and "0 promote" not in doc
    assert cli._fit_plain({"lead": "nothing blocks a verdict at this size", "blockers": 0,
                           "lines": [], "graded": 120}).startswith("nothing blocks")
