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
    monkeypatch.setattr(cli, "_endpoint", lambda raw, model, *_: SimpleNamespace(label=model))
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


def _replay(f, out, *more):
    return cli.main(["replay", str(f), "--baseline", "base", "--candidate", "cand", "--cap", "1",
                     "--anyway", "--repeats", "2", "--no-early-stop", "--cases-out", str(out), *more])


def test_a_cases_out_file_keeps_what_the_old_model_said(tmp_path, monkeypatch, capsys):
    """The January 14 page tells people to save the old model's answers with this file."""
    f, before, after = tmp_path / "cases.jsonl", tmp_path / "before.jsonl", tmp_path / "after.jsonl"
    _write_cases(f, 12)
    _fake_endpoints(monkeypatch, tmp_path, Fake(0.01), Fake(
        0.001, lambda i, limit, nth: f"no, try {nth}" if i == 3 else None))
    assert _replay(f, before) == 2
    rows = [json.loads(x) for x in before.read_text().splitlines()]
    assert all(isinstance(r["answer"], str) and r["answer"] for r in rows)
    said = [r["answer"] for r in rows if r["id"] == "c3" and r["side"] == "candidate"]
    assert len(said) == len(set(said)) == 2 and all(x.startswith("no, try") for x in said)
    # later: the old model's saved side against another candidate's new run
    _fake_endpoints(monkeypatch, tmp_path, Fake(0.01), Fake(
        0.001, lambda i, limit, nth: "no" if i in (1, 2) else None))
    assert _replay(f, after) == 2
    capsys.readouterr()
    assert cli.main(["check", str(before), str(after), "--scorer", "passed"]) == 2
    assert json.loads(capsys.readouterr().out)["lost"] == 2


def test_an_old_answer_is_kept_when_the_new_model_gave_none(tmp_path, monkeypatch, capsys):
    f, out = tmp_path / "cases.jsonl", tmp_path / "before.jsonl"
    _write_cases(f, 12)

    def fails(i, limit, nth):
        if i == 5:
            raise RuntimeError("503")
    _fake_endpoints(monkeypatch, tmp_path, Fake(0.01), Fake(0.001, fails))
    _replay(f, out)
    capsys.readouterr()
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    kept = [r for r in rows if r["id"] == "c5" and r["side"] == "baseline"]
    assert len(kept) == 2 and all(r["answer"] and r["passed"] is True for r in kept)
    assert [r["error"] for r in rows if r["id"] == "c5" and r["side"] == "candidate"]
    cli.main(["check", str(out), str(out), "--scorer", "passed"])
    v = json.loads(capsys.readouterr().out)
    assert (v["cases"], v["lost"], v["won"]) == (11, 0, 0)
    # a later candidate that answers is compared with the kept grade: all twelve cases
    after = tmp_path / "after.jsonl"
    _fake_endpoints(monkeypatch, tmp_path, Fake(0.01), Fake(0.001))
    _replay(f, after)
    capsys.readouterr()
    cli.main(["check", str(out), str(after), "--scorer", "passed"])
    assert json.loads(capsys.readouterr().out)["cases"] == 12


def _tried(old, new, repeats=2):
    """One case; ``old`` and ``new`` list what each call does: an answer, or None for a timeout."""
    from margin_referee import replay
    from margin_referee.cases import Case

    def side(script):
        left = list(script)

        def chat(*_a, **_k):
            text = left.pop(0) if left else None
            if text is None:
                raise TimeoutError("503")
            return type("R", (), dict(text=text, finish_reason="stop", cost_usd=0.001,
                                      tool_calls=None))()
        return chat
    case = Case(id="c0", messages=[{"role": "user", "content": "q"}], check="contains", value="yes")
    answers = {}
    res = replay.run([case], side(old), side(new), cap_usd=1, repeats=repeats, answers=answers)
    assert not res.pairs
    rows = replay.case_rows(res, [case], "old", "new", answers)
    return {s: [(r["passed"], r.get("answer"), bool(r.get("error"))) for r in rows if r["side"] == s]
            for s in ("baseline", "candidate")}


def test_a_grade_is_kept_only_from_a_side_that_finished_every_run():
    whole, gone = [(True, "yes", False)] * 2, [(None, None, True)]
    # the old model finished, the new one never answered: its grade is kept for the next candidate
    assert _tried(["yes", "yes"], []) == {"baseline": whole, "candidate": gone}
    # both down, the new one after one good run: one pass of two is not a pass
    assert _tried([], ["yes"]) == {"baseline": gone, "candidate": [(None, "yes", True)]}
    # the second try failed: what the first one kept stays
    assert _tried(["yes", "yes", None], [])["baseline"] == whole
    # the old model failed first, then finished on the second try
    assert _tried([None, "yes", "yes"], []) == {"baseline": whole, "candidate": gone}
    # each finished, on different tries: never a pair, and the old model's grade is the one kept
    for old, new in (["yes", "yes", None], [None, "yes", "yes"]), ([None, "yes", "yes"], ["yes"] * 2):
        got = _tried(old, new)
        assert got["baseline"] == whole and not any(p for p, _, _ in got["candidate"])


def test_check_agrees_with_the_replay_that_wrote_the_file_on_tool_calls():
    """A tool call with no text is an answer. Under ``output`` check read it as an empty reply."""
    from margin_referee import experiments, replay
    from margin_referee.cases import Case

    class R:
        finish_reason, cost_usd = "stop", 0.001

        def __init__(self, text):
            self.text = text
            self.tool_calls = [{"function": {"name": "search", "arguments": "{}"}}]
    cs = [Case(id=f"c{i}", messages=[{"role": "user", "content": str(i)}], check="tool-call",
               value="search") for i in range(120)]
    answers = {}
    res = replay.run(cs, lambda *a, **k: R("Looking it up."), lambda *a, **k: R(""), cap_usd=9,
                     answers=answers)
    rows = replay.case_rows(res, cs, "old", "new", answers)
    assert replay.verdict(res)["decision"].startswith("ship")
    v = experiments.compare(replay.side_events(rows, "baseline"),
                            replay.side_events(rows, "candidate"), scorer="passed")
    assert v["decision"].startswith("ship"), v
    assert {r["answer"] for r in rows if r["side"] == "candidate"} == {""}


def test_a_bad_output_path_is_refused_before_any_spend(tmp_path, monkeypatch, capsys):
    f = tmp_path / "cases.jsonl"
    _write_cases(f, 12)

    def never(*_a, **_k):
        raise AssertionError("a model was called")
    _fake_endpoints(monkeypatch, tmp_path, never, never)
    for path in (tmp_path / "gone" / "x.jsonl", tmp_path):
        assert _replay(f, path) == 3
        assert "nothing was run" in capsys.readouterr().err
    _fake_endpoints(monkeypatch, tmp_path, Fake(0.01), Fake(0.001))
    assert _replay(f, "/dev/null") == 2                 # a device is a fine place to write
    _fake_endpoints(monkeypatch, tmp_path, never, never)
    assert _replay(f, tmp_path / "ok.jsonl", "--receipt", str(tmp_path / "gone" / "r.json")) == 3


def test_a_file_that_cannot_be_saved_never_costs_the_verdict(tmp_path, monkeypatch, capsys):
    f = tmp_path / "cases.jsonl"
    _write_cases(f, 12)
    _fake_endpoints(monkeypatch, tmp_path, Fake(0.01), Fake(0.001))
    real = cli.pathlib.Path.write_text

    def full(self, *a, **k):
        if self.name in ("b.jsonl", "r.json"):
            raise OSError(28, "No space left on device")
        return real(self, *a, **k)
    monkeypatch.setattr(cli.pathlib.Path, "write_text", full)
    assert _replay(f, tmp_path / "b.jsonl", "--receipt", str(tmp_path / "r.json")) == 2
    out = capsys.readouterr()
    assert json.loads(out.out)["decision"] == "not_enough_evidence"
    assert out.err.count("The verdict stands") == 2 and "wrote" not in out.err


def test_the_case_format_example_parses_and_fit_runs_on_it(capsys):
    parsed = cases_mod.parse(EXAMPLE.read_text())
    assert parsed.ungraded == []
    assert sorted(c.check for c in parsed.cases) == sorted(cases_mod.CHECKS)
    assert cli.main(["fit", str(EXAMPLE)]) == 2  # thirteen cases: too few, and it says so
    out = capsys.readouterr()
    assert json.loads(out.out)["graded"] == 13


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
                           "lines": [], "graded": 120, "ready": True}).startswith("nothing blocks")


def test_the_page_starts_with_sections_that_exist():
    """Two newcomers in a day had to search the headings of a 1,900-line page (2026-12-27)."""
    page = (pathlib.Path(__file__).parents[1] / "README.md").read_text()
    table = page.split("| Your question | Section |", 1)[1].split("\n\n", 1)[0]
    named = [row.rsplit("|", 2)[1].strip() for row in table.splitlines()[2:]]
    heads = [line.lstrip("#").strip() for line in page.splitlines() if line.startswith("##")]
    assert len(named) == 11
    assert [n for n in named if not any(h.startswith(n) for h in heads)] == []
