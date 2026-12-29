"""`check` says which failing cases look like calls that never answered (2026-12-29: we published 47)."""
import json

import pytest

from margin_referee import cli, experiments, said

OK = {"output": "2026-01-02", "scores": {"ok": 1}, "metrics": {"completion_tokens": 8}}


def rows(n, bad=0, **broken):
    return [{"id": f"c{i}", **(broken if i < bad else OK)} for i in range(n)]


GONE = {"scores": {"ok": 0}, "output": None, "error": "timeout"}


@pytest.mark.parametrize("broken, why", [
    ({"scores": {"ok": 0}, "output": "", "metrics": {"completion_tokens": 0}}, "no tokens came back"),
    ({"scores": {"ok": 0}, "output": "Error: 429 Too Many Requests",
      "metrics": {"completion_tokens": 0}}, "no tokens came back"),
    ({"scores": {"ok": 0}, "output": "429 Too Many Requests",
      "metrics": {"completion_tokens": 0}}, "no tokens came back"),
    ({"scores": {"ok": 0}, "output": None, "error": "429 rate limited"}, "the row records an error"),
    ({"scores": {"ok": 0}}, "no answer was saved"),
])
def test_failed_calls_are_said_before_the_answer_and_the_answer_stays(tmp_path, capsys, broken, why):
    for name, side in (("a", rows(320)), ("b", rows(320, 47, **broken))):
        (tmp_path / f"{name}.jsonl").write_text("\n".join(map(json.dumps, side)))
    code = cli.main(["check", str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl"),
                     "--scorer", "ok", "--json"])
    out = capsys.readouterr()
    v = json.loads(out.out)
    assert code == 1 and v["decision"] == "do_not_ship"
    assert v["failed_calls"]["candidate"]["cases"] == 47
    assert v["failed_calls"]["candidate"]["why"] == [why]
    said_first, answer = out.err.split("GOT WORSE")
    assert "Check first: 47 of the 47 cases the candidate failed look like a call" in said_first
    assert "holds up" not in said_first and "a real reason not to use it" in said_first


@pytest.mark.parametrize("row", [
    {"output": "2026-02-01", "metrics": {"completion_tokens": 8}},          # a wrong answer
    {"output": "wrong", "metrics": {"completion_tokens": 0}},               # wrong, from a cache
    {"output": "404", "metrics": {"completion_tokens": 0}},                 # an answer that is a number
    {"output": "500 widgets", "metrics": {"completion_tokens": 0}},
    {"output": "", "metrics": {"completion_tokens": 900}},                  # thought, said nothing
    {"output": "wrong answer", "error": "grader: rubric parse failed"},     # the grader's error
    {"output": "wrong", "error": "None"},
    {"response": {"date": "x"}},                                            # an answer under another key
    {"tool_calls": [{"name": "lookup"}]},
    {"output": "I can't help with that."},
    {"output": "Error handling means catching exceptions.", "metrics": {"completion_tokens": 0}},
    {"output": "Timeout is 30s", "metrics": {"completion_tokens": 0}},
    {"content": "a wrong answer kept elsewhere"},
])
def test_a_real_failure_is_never_called_a_failed_call(row):
    v = experiments.compare(rows(120), rows(120, 9, scores={"ok": 0}, **row), scorer="ok")
    assert "failed_calls" not in v


def test_nothing_is_said_of_a_passing_row_or_a_run_that_saves_no_answers():
    v = experiments.compare(rows(120), rows(120, 9, **{**OK, "error": "retried once"}), scorer="ok")
    assert "failed_calls" not in v
    bare = [{"id": f"c{i}", "scores": {"ok": int(i > 5)}} for i in range(120)]
    assert "failed_calls" not in experiments.compare(bare, bare, scorer="ok")


def test_one_real_wrong_answer_among_the_repeats_keeps_the_case_a_failure():
    mixed = [*rows(120, 1, **GONE), {"id": "c0", "output": "wrong", "scores": {"ok": 0}}]
    assert "failed_calls" not in experiments.compare(rows(120), mixed, scorer="ok")


def test_flags_still_work_and_the_old_side_is_named_too():
    v = experiments.compare(rows(120, 1, **GONE), rows(120, 3, **GONE), scorer="ok",
                            flagged=[("c2", "candidate")])
    assert {s: f["cases"] for s, f in v["failed_calls"].items()} == {"baseline": 1, "candidate": 3}
    line = said.failed_line(v)
    assert "1 of the 1 cases the baseline failed looks like" in line and "run it again" in line
