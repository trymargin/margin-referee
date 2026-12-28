"""What a stranger meets who runs the command from our mail, then tries the next step (a cold trial, 2026-12-28)."""
import json
import pathlib

import pytest

from margin_referee import cli, retiring


def test_every_place_is_listed_and_the_reader_is_told_nothing_was_sent(tmp_path):
    for i in range(9):
        (tmp_path / f"f{i}.py").write_text('M = "gemini-2.5-flash"\n')
    page = {"read": "2026-12-28", "within_days": 90, "models": [{
        "model": "gemini-2.5-flash", "status": "rerouted", "date": "2026-12-01", "days": None, "past": None, "why": None,
        "replacement": ["gemini-3.5-flash-lite"], "is_default": False, "only_in_tests": False, "only_in_examples": False,
        "where": [{"file": f"f{i}.py", "line": 1, "test": False, "example": False, "default": False} for i in range(9)]}],
        "hosted": {}, "lists": [], "unread": 0, "skipped": {}, "files": 9, "cloud": {}}
    said = retiring.folder_plain(page)
    assert all(f"f{i}.py:1" in said for i in range(9)) and " more" not in said.splitlines()[1]
    assert "your results may already have changed" in said and "Nothing about your project was sent" in said
    assert "about 100 or more" in said and "margin-referee fit" in said   # the floor, before anyone writes 40 cases


@pytest.mark.parametrize("model, address", [
    ("google/gemini-3.5-flash-lite", "https://generativelanguage.googleapis.com/v1beta/openai"),
    ("openai/gpt-6-luna", "https://api.openai.com/v1"), ("anthropic/claude-haiku-5-5", None)])
def test_without_an_openrouter_key_it_says_how_to_use_the_key_you_have(monkeypatch, model, address):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(SystemExit) as stop:
        cli._endpoint(None, model)
    said = str(stop.value)
    assert "OPENROUTER_API_KEY" in said and "--candidate-endpoint" in said
    if address is None:
        assert "openai_compatible" not in said
        return
    example = json.loads(said[said.index("{"):said.rindex("}") + 1])
    assert example["base_url"] == address and example["model"] == model.split("/")[1]
    with pytest.raises(cli.endpoints.EndpointError, match="your own rate"):   # copied as it stands, it does not run as free
        cli._endpoint(json.dumps(example), model)


def test_a_rejected_case_file_names_the_fields_it_saw_and_no_value(tmp_path, capsys):
    f = tmp_path / "c.jsonl"
    f.write_text('{"input": "secret words", "expected_category": "billing"}\n' * 3)
    assert cli.main(["fit", str(f)]) == 2
    said = capsys.readouterr()
    assert "Its fields are input, expected_category." in said.err
    assert "secret words" not in said.err + said.out and "billing" not in said.err + said.out


@pytest.mark.parametrize("text", [
    '{"What is the refund for order 88123 placed by jane@x.example?": "30 days", "sk-live-abcdefgh": "x"}',
    '{"Customer jane@x.example asks": "a", "jane": "b"}\n' * 3 + '{"other": 1}',
    '[{"jane": 1}, {"omar": 1}, {"ines": 1}]', '{"jane": 1}\n{"jane": 2}\n', "[1, 2, 3]", "not json", ""])
def test_a_name_that_may_be_a_customers_data_is_never_printed(tmp_path, capsys, text):
    f = tmp_path / "c.json"
    f.write_text(text)
    cli.main(["fit", str(f)])
    said = capsys.readouterr()
    assert "Its fields are" not in said.err
    for word in ("jane", "omar", "sk-live", "88123"):
        assert word not in said.err + said.out


def test_the_package_page_says_who_made_it():
    page = (pathlib.Path(__file__).parents[1] / "pyproject.toml").read_text()
    assert "authors = " in page and "https://github.com/trymargin/margin-referee" in page


def test_the_bare_command_says_where_to_begin_and_every_line_is_a_real_command(capsys):
    from margin_referee import cli, start
    assert cli.main([]) == 2
    err = capsys.readouterr().err
    named = [x.split("margin-referee ")[1].split()[0] for x in err.splitlines()
             if x.startswith("  ")]
    assert named == ["start", "retiring", "check", "fit"]
    assert max(map(len, err.splitlines())) <= 80
    for cmd in named:
        with pytest.raises(SystemExit) as e:
            cli.main([cmd, "--help"])
        assert e.value.code == 0 and f"usage: margin-referee {cmd}" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    out = capsys.readouterr().out
    assert start.BEGIN in out and "ontology-sql" in out and "{start,suggest" not in out


def test_the_cases_with_no_answer_are_named(tmp_path, capsys):
    from margin_referee import cli
    old = [{"id": f"c{i}", "scores": {"s": 1}} for i in range(130)]
    for name, rows in (("a", old), ("b", old[:105])):
        (tmp_path / name).write_text("\n".join(json.dumps(r) for r in rows))
    assert cli.main(["check", str(tmp_path / "a"), str(tmp_path / "b"), "--scorer", "s"]) == 2
    line = next(x for x in capsys.readouterr().err.splitlines() if x.startswith("  no answer: "))
    assert "id:c105" in line and line.endswith(", and 5 more")


def test_start_points_at_the_shutdown_check_whatever_else_it_found(tmp_path, capsys):
    from margin_referee import cli
    (tmp_path / "app.py").write_text('M = "gpt-4.1-mini"\nT = "claude-agent-sdk-v4-turns"\nC = "claude-opus-4-5"\n')
    assert cli.main(["start", str(tmp_path)]) == 0
    said = capsys.readouterr().err
    assert "retiring --in .`" in said.split("\n2. ")[0] and "gpt-4.1-mini (1 file)" in said
    assert "claude-opus-4-5 (1 file)" in said and "agent-sdk" not in said
    (tmp_path / "cases.jsonl").write_text("\n".join(json.dumps(
        {"id": str(i), "input": f"q{i}", "check": "contains", "expected": "a"}) for i in range(120)))
    assert cli.main(["start", str(tmp_path)]) == 0
    said = capsys.readouterr().err
    assert "fit " in said and said.count("retiring --in .`") == 1
    (tmp_path / "app.py").write_text("x = 1\n")
    assert cli.main(["start", str(tmp_path)]) == 0
    assert "retiring" not in capsys.readouterr().err


def test_a_long_case_name_is_cut_in_the_text_and_whole_in_the_json(tmp_path, capsys):
    rows = [{"input": f"{i} " + "x" * 400, "scores": {"s": 1}} for i in range(120)]
    for name, got in (("a", rows), ("b", rows[:119])):
        (tmp_path / name).write_text("\n".join(json.dumps(r) for r in got))
    assert cli.main(["check", str(tmp_path / "a"), str(tmp_path / "b"), "--scorer", "s"]) == 2
    out = capsys.readouterr()
    assert len(next(x for x in out.err.splitlines() if x.startswith("  no answer: "))) < 100
    assert "x" * 400 in json.loads(out.out)["changed_cases"]["no_answer"][0]


def test_start_reads_a_dated_name_as_google_cloud_writes_it(tmp_path, capsys):
    (tmp_path / "app.py").write_text('M = "claude-sonnet-4-5@20250929"\n')
    assert cli.main(["start", str(tmp_path)]) == 0
    assert "claude-sonnet-4-5@20250929 (1 file)" in capsys.readouterr().err


def _held_back(args, capsys, monkeypatch):
    """What a person sees, after checking the program's side: same exit, whole report, --json too."""
    piped = cli.main(args)
    out = capsys.readouterr()
    report = json.loads(out.out)
    with monkeypatch.context() as m:
        m.setattr("sys.stdout.isatty", lambda: True)
        assert cli.main(args) == piped
        seen = capsys.readouterr()
        cli.main([*args, "--json"])
        assert json.loads(capsys.readouterr().out) == report
    assert not seen.out and "add --json" in seen.err and out.err.strip().splitlines()[-1] in seen.err
    return report, seen.err


def test_a_person_gets_the_plain_answer_with_nothing_essential_held_back(tmp_path, capsys, monkeypatch):
    from margin_referee import retiring, start
    f, clause = tmp_path / "cases.jsonl", tmp_path / "clause.txt"
    f.write_text("\n".join(json.dumps({"id": i, "input": "q", "check": "contains", "expected": "x"}) for i in "ab"))
    clause.write_text("Test for bias and privacy before release.")
    _held_back(["start", str(tmp_path)], capsys, monkeypatch)
    report, seen = _held_back(["fit", str(f), "--clause", str(clause)], capsys, monkeypatch)
    for x in report["lines"]:
        assert x["line"] in seen and (x["kind"] == "not_measured" or x["says"] in seen)
    report, seen = _held_back(["audit", str(f)], capsys, monkeypatch)
    assert report["issues"] and all(x["says"] in seen for x in report["issues"])
    for name, bad in (("old", 3), ("new", 9)):
        (tmp_path / name).write_text("\n".join(json.dumps(
            {"id": f"c{i}", "scores": {"s": int(i >= bad)}}) for i in range(150 if name == "old" else 140)))
    report, seen = _held_back(["judge", str(tmp_path / "old"), str(tmp_path / "new"), "--scorer", "s"],
                              capsys, monkeypatch)
    assert "the new one fails: 6: id:c3" in seen and "from one of them: 10: id:c140" in seen
    # more than the report lists: 45 one way, 12 the other
    for name, got in (("old", lambda i: i >= 12), ("new", lambda i: i < 105)):
        (tmp_path / name).write_text("\n".join(json.dumps(
            {"id": f"c{i:03}", "scores": {"s": int(got(i))}}) for i in range(150)))
    report, seen = _held_back(["judge", str(tmp_path / "old"), str(tmp_path / "new"), "--scorer", "s"],
                              capsys, monkeypatch)
    assert report["disagreed"] == 57 and len(report["new_fails_old_passed"]) == 10
    assert "the new one fails: 45: id:c105" in seen and "and 35 more" in seen
    assert "the new one passes: 12: id:c000" in seen and "and 2 more" in seen
    monkeypatch.setattr(start, "catalogue", lambda: [])
    monkeypatch.setattr(start, "suggest", lambda *a, **k: {
        "model": "m/now", "ends": None, "usd_per_mtok": 3.5, "cases_needed": 100, "basis": "made up",
        "try": [{"model": "m/next", "usd_per_mtok": 0.2}]})
    monkeypatch.setattr(retiring, "check", lambda names: {"models": [
        {"status": "current", "date": None, "replacement": []}]})
    report, seen = _held_back(["suggest", "m/now"], capsys, monkeypatch)
    assert "m/next ($0.2), against $3.5 per million tokens now" in seen


def test_a_short_list_never_reads_as_the_whole_one(tmp_path, capsys, monkeypatch):
    (tmp_path / "app.py").write_text("\n".join(f'M{i} = "gpt-5.{i}"' for i in range(6)))
    _, seen = _held_back(["start", str(tmp_path)], capsys, monkeypatch)
    assert "The models this code names most often are " in seen and "This code names" not in seen
    f, r = tmp_path / "cases.jsonl", tmp_path / "runs.jsonl"
    f.write_text("\n".join(json.dumps(
        {"id": f"k{i}", "input": f"q{i}", "check": "contains", "expected": "x"}) for i in range(9)))
    r.write_text("\n".join(json.dumps({"id": i, "passed": True, "model": "m"}) for i in ("k0", "extra")))
    _, seen = _held_back(["fit", str(f), "--results", str(r)], capsys, monkeypatch)
    assert "missing, the first 5: k1, k2, k3, k4, k5\n" in seen
    assert "in the results, not in the cases, the first 1: extra" in seen
