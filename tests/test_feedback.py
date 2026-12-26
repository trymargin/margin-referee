"""``feedback``: one line in the caller's own repository, and nothing leaves it."""
import json
import socket

import pytest

from margin_referee import cli, feedback


@pytest.fixture(autouse=True)
def here(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def no(*a, **k):
        raise AssertionError("feedback opened a connection")
    monkeypatch.setattr(socket.socket, "connect", no)
    monkeypatch.setattr(socket, "getaddrinfo", no)
    return tmp_path


def test_a_note_is_kept_with_what_is_needed_to_act_on_it(here, capsys):
    assert cli.main(["feedback", "check read 120 rows as one", "--kind", "wrong", "--about", "check"]) == 0
    assert "Nothing was sent" in capsys.readouterr().out
    row = json.loads((here / "MARGIN_FEEDBACK.jsonl").read_text())
    assert (row["said"], row["kind"], row["about"]) == ("check read 120 rows as one", "wrong", "check")
    assert row["date"] and row["version"]


def test_what_keeps_happening_comes_first_and_a_broken_line_is_counted(here, capsys):
    for about in ("job", "check", "check"):
        feedback.add("slow on 300 cases", "slow", about)
    with feedback.FILE.open("a") as f:
        f.write('{"half": \n{"said": "x", "kind": "made-up"}\n')
    assert cli.main(["feedback", "--list"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("check: slow, 2 times\njob: slow, 1 time\n")
    assert "3 notes" in out and "2 lines could not be read" in out


def test_an_empty_or_an_endless_note_is_refused_and_writes_nothing(here, capsys):
    for said in ([], ["  "], ["x" * 2001]):
        assert cli.main(["feedback", *said]) == 2
    assert not feedback.FILE.exists() and capsys.readouterr().out == ""


def test_listing_nothing_is_not_an_error(capsys):
    assert cli.main(["feedback", "--list", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"notes": [], "unreadable_lines": 0}
