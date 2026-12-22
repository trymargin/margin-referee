"""A file that is not there judged nothing: a plain sentence, and never exit 1 (got worse, to CI)."""
import pytest

from margin_referee import cli

ROUTE = ["--baseline", "openai/a", "--candidate", "openai/b", "--cap", "1"]


@pytest.mark.parametrize("argv, code", [
    (["replay", "gone.jsonl", *ROUTE], 3), (["check", "gone.json", "gone.json", "--scorer", "x"], 3),
    (["judge", "gone.json", "gone.json", "--scorer", "x"], 2), (["noise", "gone.jsonl"], 2),
    (["trend", "gone.jsonl"], 2), (["fit", "gone.jsonl"], 2), (["audit", "gone.jsonl"], 2),
    (["runs", "gone.json"], 2), (["break", "gone.jsonl", "--grader", "x"], 2),
    (["verify", "gone.json"], 2), (["leak", "gone.diff", "--cases", "gone.jsonl"], 2),
])
def test_a_missing_file_is_named_and_never_reads_as_got_worse(argv, code, tmp_path, monkeypatch,
                                                              capsys):
    monkeypatch.chdir(tmp_path)
    try:
        got = cli.main(argv)
    except SystemExit as exc:
        got = exc.code
        if isinstance(got, str):   # printed by the interpreter, which then exits 1
            raise AssertionError(f"{argv[0]} would exit 1: {got}")
    assert got == code
    said = "".join(capsys.readouterr())
    assert "gone.json" in said or "gone.diff" in said


def test_a_folder_or_a_binary_file_is_refused_the_same_way(tmp_path, capsys):
    (tmp_path / "b.jsonl").write_bytes(b"\xff\xfe\x00\x81")
    assert cli.main(["replay", str(tmp_path), *ROUTE]) == 3
    assert cli.main(["replay", str(tmp_path / "b.jsonl"), *ROUTE]) == 3
    assert "Traceback" not in capsys.readouterr().err


def test_a_command_that_was_given_too_little_does_not_exit_1(tmp_path):
    f = tmp_path / "a.json"
    f.write_text("[]")
    with pytest.raises(SystemExit) as e:   # two files and no --scorer
        cli.main(["judge", str(f), str(f)])
    assert e.value.code == 2
