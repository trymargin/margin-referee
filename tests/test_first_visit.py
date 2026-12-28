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
