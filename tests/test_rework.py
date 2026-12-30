"""`rework`: what merged changes cost and what happened to each. Every log and repo is made up."""
import datetime
import json
import os
import socket
import subprocess
import urllib.request

import pytest

from margin_referee import cli, rework, start

T0, DAY = 1_780_000_000, 86400
SECRET = "sk-never-print-this"
PRICES = {"as_of": "2026-01-02", "source": "made up for the test",
          "usd_per_mtok": {"alpha-1": {"input": 2, "output": 10, "cache_read": 0.2,
                                       "cache_write": 2.5}}}


def git(repo, *args, day=None):
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull,
           **{f"GIT_{who}_{what}": v for who in ("AUTHOR", "COMMITTER")
              for what, v in (("NAME", "t"), ("EMAIL", "t@example.com"))}}
    if day is not None:
        env["GIT_AUTHOR_DATE"] = env["GIT_COMMITTER_DATE"] = f"{T0 + int(day * DAY)} +0000"
    return subprocess.run(["git", "-C", str(repo), *args], env=env, check=True, capture_output=True,
                          text=True, timeout=60).stdout.strip()


def commit(repo, files, title, day):
    for name, text in files.items():
        (repo / name).write_text(text)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "--allow-empty", "-m", title, day=day)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()
    git(r, "init", "-q", "-b", "main")
    return r


def iso(day):
    when = datetime.datetime.fromtimestamp(T0 + day * DAY, datetime.timezone.utc)
    return when.isoformat().replace("+00:00", "Z")


def said(session, day, mid, model="alpha-1", out=10, **more):
    return {"type": "assistant", "sessionId": session, "timestamp": iso(day), **more,
            "message": {"id": mid, "model": model, "content": [{"type": "text", "text": SECRET}],
                        "usage": {"input_tokens": 100, "output_tokens": out}}}


def printed(session, day, sha, branch="main"):
    out = f"{SECRET}\n[{branch} {sha[:7]}] a title\n 1 file changed"
    return {"type": "user", "sessionId": session, "timestamp": iso(day),
            "message": {"content": SECRET}, "toolUseResult": {"stdout": out}}


def write(folder, name, rows):
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return folder


def by_title(r):
    return {c["title"]: c for c in r["changes"]}


def test_each_message_is_counted_once_and_subagent_logs_are_read(tmp_path):
    logs = write(tmp_path, "p/s1.jsonl", [said("s1", 0, "m1", out=5), said("s1", 0, "m1", out=40),
                                          said("s1", 0, "m2")])
    # s1 resumed as s2: its message is copied under the new id
    write(logs, "p/s2.jsonl", [said("s2", 0, "m1", out=40), said("s2", 1, "m3")])
    write(logs, "p/s1/subagents/agent-a.jsonl", [said("s1", 0, "m4", isSidechain=True),
                                                 {"type": "user"}])
    (logs / "p" / "broken.jsonl").write_text('{"type": "assistant", "usage" \n')
    got = rework.read_logs(logs)
    assert got["counts"] == {"files": 4, "bytes": got["counts"]["bytes"], "repeats": 2,
                             "unreadable": 1, "messages": 4, "subagent": 1, "resumed": 1}
    # the streamed message counts once, at its final size
    assert sorted(m[5] for m in got["messages"]) == [10, 10, 10, 40]
    assert {m[0] for m in got["messages"]} == {"s1"}   # the copy is read as the session it copied


def test_a_resumed_session_keeps_the_spend_it_copied(repo, tmp_path):
    a = commit(repo, {"a": "1\n"}, "made after the resume", 2)
    logs = write(tmp_path / "logs", "s1.jsonl", [said("s1", 1, "m1"), said("s1", 1.1, "m2")])
    write(logs, "s2.jsonl", [said("s2", 1, "m1"), said("s2", 1.1, "m2"), said("s2", 1.9, "m3"),
                             printed("s2", 2, a)])
    r = rework.report(repo, logs)
    assert r["changes"][0]["tokens"] == {"alpha-1": [300, 30, 0, 0, 0, 3]}
    assert r["logs"]["repeats"] == 2


def test_a_change_is_linked_only_where_a_record_states_it(repo, tmp_path):
    a = commit(repo, {"a": "1\n"}, "printed by git", 1)
    names = "\n\nClaude-Session: https://x.example/session_01"
    commit(repo, {"z": "1\n"}, "names a session whose log starts later" + names + "AB", 0)
    commit(repo, {"b": "1\n"}, "names a session" + names + "AB", 2)
    commit(repo, {"c": "1\n"}, "names a session with no log" + names + "ZZ", 3)
    d = commit(repo, {"d": "1\n"}, "shown long after it was made", 4)
    commit(repo, {"e": "1\n"}, "nothing says who made it", 5)
    logs = write(tmp_path / "logs", "s.jsonl", [
        said("s1", 0.9, "m1"), printed("s1", 1, a), printed("s1", 9, d),
        printed("s1", 9, "abcdef1234"), said("s2", 1.5, "m2"),
        {"type": "bridge-session", "sessionId": "s2", "bridgeSessionId": "cse_01AB"}])
    r = rework.report(repo, logs)
    rows = by_title(r)
    assert rows["printed by git"]["links"] == [{"session": "s1", "kind": "printed"}]
    assert rows["names a session"]["links"] == [{"session": "s2", "kind": "trailer"}]
    for title in ("names a session with no log", "shown long after it was made",
                  "nothing says who made it", "names a session whose log starts later"):
        assert rows[title]["links"] == []
    assert r["sessions_linked"] == 2
    assert r["links"] == {"printed": 1, "trailer": 1, "linked": 2, "no link in the records": 2,
                          "name a session with no log here": 2, "linked, no spend of their own": 0,
                          "printed ids not in this history": 2}
    assert "      2  changes linked in all" in rework.plain(r)


def test_spend_goes_to_the_next_change_and_the_rest_is_not_spread(repo, tmp_path):
    a = commit(repo, {"a": "1\n"}, "first", 1)
    b = commit(repo, {"b": "1\n"}, "second", 2)
    commit(repo, {"c": "1\n"}, "third", 5)
    logs = write(tmp_path / "logs", "s.jsonl", [
        said("s1", 0.5, "m1"), said("s1", 0.9, "m2"), printed("s1", 1, a),
        said("s1", 1.5, "m3", model="beta-2"), printed("s1", 2, b), printed("s9", 2, b),
        said("s1", 3, "m4"), said("s2", 1, "m5"), said("s2", 1, "m6")])
    prices = tmp_path / "prices.json"
    prices.write_text(json.dumps(PRICES))
    r = rework.report(repo, logs, window=1, prices=str(prices))
    rows = by_title(r)
    assert rows["first"]["tokens"] == {"alpha-1": [200, 20, 0, 0, 0, 2]}
    assert rows["first"]["usd"] == pytest.approx((200 * 2 + 20 * 10) / 1e6)
    assert rows["second"]["tokens"] == {"beta-2": [100, 10, 0, 0, 0, 1]}
    # unpriced: never guessed, and never averaged in as $0
    assert rows["second"]["usd"] is None
    assert (r["cost"]["averaged"], r["cost"]["left_out_unpriced"]) == (1, 1)
    assert r["cost"]["average_usd"] == rows["first"]["usd"] and "untouched" not in str(r["cost"])
    # two sessions, one change
    assert [x["session"] for x in rows["second"]["links"]] == ["s1", "s9"]
    one = (100 * 2 + 10 * 10) / 1e6
    assert r["cost"]["not_linked_usd"] == pytest.approx(3 * one)
    text = rework.plain(r)
    assert [line for line in text.splitlines() if "beta-2" in line] == [
        "  beta-2" + " " * 28 + "        1      0.0      0.0         0.0         0.0    unpriced",
        "  not in any of these sums, no price given: beta-2"]
    assert "as of 2026-01-02 (made up for the test)" in text and "your bill is the flat fee" in text
    assert "no record ties to a change    $0.00 (60%)" in text
    assert "This is an average, not what any one change cost." in text
    assert "(1 more left out: they used a model with no price)" in text
    assert r["cost"]["total_usd"] == pytest.approx(5 * one)
    assert "alpha-1: input 2, output 10, cache read 0.2, cache write 2.5" in text


def test_after_the_merge(repo):
    commit(repo, {"a": "one\ntwo\n"}, "stands", 0)
    commit(repo, {"keep": "x\n"}, "stood a month, then taken out", 0)
    commit(repo, {"b": "one\ntwo\n"}, "has a bug", 1)
    commit(repo, {"b": "one\nTWO\n"}, "fix: the second line", 3)
    commit(repo, {"c": "one\n"}, "fixed too late to count", 1)
    commit(repo, {"d": "one\ntwo\n"}, "only reindented", 1)
    commit(repo, {"d": "  one\n  two\n"}, "fix the layout", 2)
    commit(repo, {"e": "one\n"}, "taken out", 2)
    git(repo, "revert", "--no-edit", "HEAD", day=3)
    commit(repo, {"f": "one\n"}, "taken out and put back", 2)
    git(repo, "revert", "--no-edit", "HEAD", day=3)
    git(repo, "revert", "--no-edit", "HEAD", day=4)
    commit(repo, {"g": "one\n"}, "undone with no revert message", 2)
    git(repo, "rm", "-q", "g")
    git(repo, "commit", "-q", "-m", "drop g", day=5)
    commit(repo, {"c": "ONE\n"}, "fix c", 30)
    git(repo, "rm", "-q", "keep")
    git(repo, "commit", "-q", "-m", "drop the old file", day=30)
    commit(repo, {"i j": "one\n"}, "a path with a space", 31)
    commit(repo, {"i j": "ONE\n"}, "fix the path with a space", 32)
    old = "".join(f"line {i}\n" for i in range(9))
    commit(repo, {"k": old, "notes.md": "one\n"}, "nine lines, long ago", 0)
    commit(repo, {"l": "one\n", "notes.md": "one\ntwo\n"}, "one line beside a big fix", 31)
    commit(repo, {"k": old.upper(), "l": "ONE\n", "notes.md": "ONE\nTWO\n"},
           "fix nine old lines and one new", 32)
    commit(repo, {"m": "one\n"}, "young and already fixed", 55)
    commit(repo, {"m": "ONE\n"}, "fix m", 56)
    commit(repo, {"h": "one\n"}, "young", 55)
    commit(repo, {"n": "y\n"}, "newest", 60)
    changes = rework.history(repo)
    rework.after_merge(repo, changes, window=14)
    got = {c["title"]: c["status"] for c in changes.values()}
    fixed, undone, young = "rewritten by a later fix", "undone", "too young"
    assert {t: v for t, v in got.items() if v != "untouched"} == {
        "has a bug": fixed, "a path with a space": fixed, "one line beside a big fix": fixed,
        "young and already fixed": fixed, "taken out": undone,
        "undone with no revert message": undone, 'Revert "taken out and put back"': undone,
        "fix m": young, "young": young, "newest": young}
    # fixed too late, only reindented, put back, taken out after a month: all untouched
    assert len(got) == 25
    by = {c["title"]: c for c in changes.values()}
    # which fix, and how many of the lines it rewrote were this change's: 1 of 10
    assert [(x["lines"], x["of"])
            for x in by["one line beside a big fix"]["rewritten_by"]] == [(1, 10)]
    assert not by["young and already fixed"]["old"] and by["has a bug"]["old"]
    # of 25 changes, 21 are old enough and 15 of those untouched
    old = [c["status"] for c in changes.values() if c["old"]]
    assert (old.count("untouched"), len(old)) == (15, 21)


def test_what_does_not_count_as_a_fix_and_what_is_only_unclear(repo):
    body = "".join(f"line {i}\n" for i in range(6))
    commit(repo, {"moved.py": body, "notes.py": "# one\n\nx = 1\n", "yarn.lock": "a 1\n",
                  "made.py": "# Code generated by a tool. DO NOT EDIT.\nx = 1\n",
                  "api.py": "x = 1\n", "dep.py": "v = 1\n", "marked.json": "{}\n",
                  ".gitattributes": "marked.json linguist-generated\n"}, "six files", 0)
    commit(repo, {"real.py": "x = 1\n"}, "ABC-1 a change that names its issue", 0)
    commit(repo, {"shared.py": "x = 1\n"}, "ABC-2 the same issue as its fix", 0)
    commit(repo, {"moved.py": "top\n" + body.replace("line 0\n", "") + "line 0\n"},
           "fix: move a line", 1)
    commit(repo, {"notes.py": "# two\nx = 1\n", "yarn.lock": "a 2\n", "marked.json": "[]\n",
                  "made.py": "# Code generated by a tool. DO NOT EDIT.\nx = 2\n"},
           "fix a comment, a blank line, a lockfile and two generated files", 2)
    commit(repo, {"dep.py": "v = 2\n"}, "fix(deps): update a dependency", 2)
    commit(repo, {"real.py": "x = 2\n"}, "fix ABC-9, which is another issue (#77)", 3)
    commit(repo, {"shared.py": "x = 2\n"}, "bug in ABC-2 (#78)", 3)
    commit(repo, {"api.py": "x = 3\n"}, "reformat everything", 4)
    commit(repo, {"api.py": "x = 4\n"}, "fix the api", 5)
    commit(repo, {"z": "1\n"}, "newest", 40)
    (repo / ".git-blame-ignore-revs").write_text(git(repo, "log", "--format=%H", "--grep=reformat"))
    changes = rework.history(repo)
    rework.after_merge(repo, changes)
    got = {c["title"]: c["status"] for c in changes.values()}
    # fixed only through the reformat that the repository says to ignore
    assert got["six files"] == "rewritten by a later fix"
    assert [changes[x["fix"]]["title"] for c in changes.values() if c["title"] == "six files"
            for x in c["rewritten_by"]] == ["fix the api"]
    assert got["ABC-2 the same issue as its fix"] == "rewritten by a later fix"
    assert got["reformat everything"] == "untouched"


def test_no_network_call_unless_prices_are_asked_for(repo, tmp_path, monkeypatch, capsys):
    def offline(*a, **k):
        raise AssertionError("held made a network call nobody asked for")
    for where, name in ((socket.socket, "connect"), (socket, "getaddrinfo"),
                        (socket, "create_connection"), (urllib.request, "urlopen"),
                        (start, "catalogue")):
        monkeypatch.setattr(where, name, offline)
    a = commit(repo, {"a": "1\n"}, "one", 1)
    logs = write(tmp_path / "logs", "s.jsonl", [said("s1", 0.9, "m1"), printed("s1", 1, a)])
    assert cli.main(["rework", str(repo), "--logs", str(logs)]) == 0
    out = capsys.readouterr().out
    assert "No prices were given, so no dollar figure is shown" in out and "$" not in out
    listed = [{"id": "lab/alpha-1", "pricing": {"prompt": "0.000002", "completion": "0.00001"}}]
    monkeypatch.setattr(start, "catalogue", lambda: listed)
    assert cli.main(["rework", str(repo), "--logs", str(logs), "--fetch-prices", "--json"]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["changes"][0]["usd"] == pytest.approx((100 * 2 + 10 * 10) / 1e6)
    assert "OpenRouter's public model list, read " in r["prices"]


def test_a_rate_nobody_gave_is_never_guessed():
    rate = PRICES["usd_per_mtok"]["alpha-1"]
    assert rework.usd([1e6, 1e6, 0, 0, 0], rate) == 12
    # 1-hour writes at the 5-minute rate, which the report says
    assert rework.usd([0, 0, 0, 1e6, 1e6], rate) == 5
    assert rework.usd([1e6, 0, 0, 0, 0], None) is None
    # cache reads have no rate here
    assert rework.usd([0, 0, 1e6, 0, 0], {"input": 2, "output": 10}) is None


def test_a_fix_that_also_renames_the_file_is_still_seen(repo):
    commit(repo, {"f.py": "x = 1\ny = 2\n"}, "adds f", 0)
    git(repo, "mv", "f.py", "k.py")
    commit(repo, {"k.py": "x = 9\ny = 2\n"}, "fix: rename and wrong x", 1)
    changes = rework.history(repo)
    rework.after_merge(repo, changes)
    got = {c["title"]: c["status"] for c in changes.values()}
    assert got["adds f"] == "rewritten by a later fix"


def test_a_fix_made_on_a_clock_that_ran_behind_is_still_seen(repo):
    commit(repo, {"f.py": "x = 1\n"}, "adds f", 3)
    commit(repo, {"f.py": "x = 2\n"}, "fix: wrong x", 2)   # after it, and dated before it
    changes = rework.history(repo)
    rework.after_merge(repo, changes)
    got = {c["title"]: c["status"] for c in changes.values()}
    assert got["adds f"] == "rewritten by a later fix"


def test_a_hash_line_is_a_directive_only_in_c(repo):
    commit(repo, {"a.py": "# if this is a note\nx = 1\n"}, "python", 0)
    commit(repo, {"a.c": "#if A\nint x;\n#endif\n"}, "c", 0)
    commit(repo, {"a.py": "# else another note\nx = 1\n"}, "fix a python comment", 1)
    commit(repo, {"a.c": "#if B\nint x;\n#endif\n"}, "fix a c directive", 1)
    changes = rework.history(repo)
    rework.after_merge(repo, changes)
    got = {c["title"]: c["status"] for c in changes.values()}
    assert (got["python"], got["c"]) == ("too young", "rewritten by a later fix")


def test_git_fetches_nothing_and_runs_nothing_from_the_repository(repo, tmp_path, capsys):
    commit(repo, {"a": "1\n"}, "one", 0)
    commit(repo, {"a": "2\n"}, "fix one", 1)
    hook = tmp_path / "hook.sh"
    hook.write_text(f"#!/bin/sh\ntouch {tmp_path}/ran\n")
    hook.chmod(0o755)
    git(repo, "config", "core.fsmonitor", str(hook))
    assert cli.main(["rework", str(repo), "--logs", str(tmp_path / "none")]) == 0
    assert not (tmp_path / "ran").exists() and rework._ENV["GIT_NO_LAZY_FETCH"] == "1"
    git(repo, "config", "remote.origin.promisor", "true")
    assert cli.main(["rework", str(repo), "--logs", str(tmp_path / "none")]) == 2
    assert "is a partial clone" in capsys.readouterr().err


def test_nothing_private_is_printed_and_no_logs_still_reports(repo, tmp_path, capsys):
    a = commit(repo, {"a": "1\n"}, "one", 1)
    logs = write(tmp_path / "logs", "s.jsonl", [said("s1", 0.9, "m1"), printed("s1", 1, a)])
    for more in ([], ["--json"]):
        assert cli.main(["rework", str(repo), "--logs", str(logs), *more]) == 0
        said_ = capsys.readouterr()
        assert SECRET not in said_.out + said_.err and "a title" not in said_.out
    empty = tmp_path / "none"
    empty.mkdir()
    assert cli.main(["rework", str(repo), "--logs", str(empty), "--json"]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["links"] == {"no link in the records": 1, "linked, no spend of their own": 0}
    assert r["logs"]["messages"] == 0 and r["after_merge"]["all"]["too young"] == 1


def test_what_it_cannot_read_is_said_plainly(repo, tmp_path, capsys):
    assert cli.main(["rework", str(tmp_path / "nowhere"), "--logs", str(tmp_path)]) == 2
    # a repository with no commit yet
    assert cli.main(["rework", str(repo), "--logs", str(tmp_path)]) == 2
    commit(repo, {"a": "1\n"}, "one", 1)
    bad = tmp_path / "prices.json"
    bad.write_text('{"alpha-1": 3}')
    assert cli.main(["rework", str(repo), "--logs", str(tmp_path), "--prices", str(bad)]) == 2
    bad.write_text('{"as_of": "2026-01-02", "usd_per_mtok": {"alpha-1": 3}}')   # not an object
    assert cli.main(["rework", str(repo), "--logs", str(tmp_path), "--prices", str(bad)]) == 2
    assert cli.main(["rework", str(repo), "--logs", str(tmp_path), "--window", "0"]) == 2
    err = capsys.readouterr().err
    assert err.count("rework: could not make the report") == 5
    assert '"as_of"' in err and "Traceback" not in err
