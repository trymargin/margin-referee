"""`changes`: the list an agent reads before it takes a new version."""
import json
import re

import pytest

from margin_referee import __version__, changes, cli

ROWS = json.loads(changes.LIST.read_text(encoding="utf-8"))


def test_the_version_in_hand_is_the_newest_row_and_every_row_is_whole():
    """A release that forgets its row fails here."""
    assert ROWS[0]["version"] == __version__
    order = [changes.number(r["version"]) for r in ROWS]
    assert order == sorted(set(order), reverse=True)
    for r in ROWS:
        assert set(r) == {"version", "date", "adds", "changes", "old_verdict_can_change", "why",
                          "breaks"} or (not r["old_verdict_can_change"] and "why" not in r), r
        assert re.fullmatch(r"20\d\d-\d\d-\d\d", r["date"]) and r["changes"].strip()
        assert not r["old_verdict_can_change"] or r["why"].strip(), r["version"]
        assert "MAR-" not in json.dumps(r) and "\u2014" not in json.dumps(r, ensure_ascii=False)


def test_it_lists_only_what_is_newer_and_says_when_to_compare(capsys):
    code = cli.main(["changes", "--since", "0.1.23", "--json"])
    r = json.loads(capsys.readouterr().out)
    assert code == 1 and r["can_change_an_old_verdict"] and not r["older_changes_not_listed"]
    assert all(changes.number(v["version"]) > (0, 1, 23) for v in r["versions"])
    assert cli.main(["changes", "--since", "0.1.23"]) == 1
    text = capsys.readouterr().out
    assert "CAN CHANGE AN OLD VERDICT" in text and "run your own checks on both versions" in text


def test_nothing_newer_is_exit_0_and_an_older_pin_is_told_the_list_is_short(capsys):
    assert cli.main(["changes", "--since", __version__]) == 0
    assert "Nothing is newer" in capsys.readouterr().out
    cli.main(["changes", "--since", "0.1.9"])
    assert "are not in this list" in capsys.readouterr().out


@pytest.mark.parametrize("bad", ["latest", "", "9.9.9", "0.1.x"])
def test_a_version_it_cannot_place_is_exit_2_with_a_sentence(bad, capsys):
    assert cli.main(["changes", "--since", bad]) == 2
    said = capsys.readouterr()
    assert not said.out and said.err.startswith("changes: ")


@pytest.mark.parametrize("broken", ["[]", "{}", "[1]", '[{"version": "9.0.0"}]', "no"])
def test_a_broken_list_is_exit_2_never_1(broken, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(changes, "LIST", tmp_path / "changes.json")
    changes.LIST.write_text(broken)
    assert cli.main(["changes", "--since", "0.1.23"]) == 2 and not capsys.readouterr().out
