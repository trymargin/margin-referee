"""``tasks``: a merged change becomes a task only when its tests prove something, the folder the
agent gets does not hold the answer, and the request gives what the tests need."""
import json
import os
import pathlib
import subprocess
import sys
import time

import pytest

from margin_referee import cli, tasks

#: Runs each named file as a script: the tests below are plain asserts, so no runner is needed.
RUN = f'for f in {{files}}; do "{sys.executable}" "$f" || exit 1; done'
TEST = "import sys\nsys.path.insert(0, '.')\nimport calc\n"
ASK = "Halving an odd number must round down instead of leaving a fraction behind."
OLD = "def half(n):\n    return n / 2\n"
NEW = "def half(n):\n    return n // 2  # whole numbers only, rounded down\n"
CHECK = TEST + "assert calc.half(7) == 3\n"


def git(repo, *args):
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull,
           "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@localhost", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@localhost", "GIT_ALLOW_PROTOCOL": "file"}
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, env=env,
                       timeout=60)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def commit(repo, message, **files):
    """One change: ``{"calc.py": text}``, with ``__`` for ``/`` and None to delete."""
    for name, text in files.items():
        path = repo / name.replace("__", "/")
        path.parent.mkdir(parents=True, exist_ok=True)
        if text is None:
            path.unlink()
        elif isinstance(text, bytes):
            path.write_bytes(text)
        else:
            path.write_text(text)
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", message)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "shop"
    r.mkdir()
    git(r, "init", "-q", "-b", "main")
    commit(r, "Start the calculator with a function that halves a number", **{
        "calc.py": OLD, "tests__test_old.py": TEST + "assert calc.half(4) == 2\n"})
    return r


def mine(repo, tmp_path, capsys, *more, test=RUN):
    """``(exit code, the JSON report, the out folder)``."""
    out = tmp_path / f"out{len(list(tmp_path.glob('out*')))}"
    code = cli.main(["tasks", str(repo), "--test", test, "--out", str(out), "--json", *more])
    return code, json.loads(capsys.readouterr().out), out


def only(report):
    assert len(report["changes"]) >= 1
    return report["changes"][0]


def sh(script, cwd, logs):
    subprocess.run(["sh", str(script)], cwd=cwd, env={**os.environ, "VERIFIER_LOGS": str(logs)},
                   capture_output=True, timeout=60)
    reward = logs / "reward.txt"
    return reward.read_text().strip() if reward.is_file() else None


def test_a_proven_change_becomes_a_harbor_task_whose_own_scripts_grade_it(repo, tmp_path, capsys):
    sha = commit(repo, ASK + "\n\nSigned-off-by: A Person <person@example.com>", **{
        "calc.py": NEW, "tests__test_half.py": CHECK})
    code, report, out = mine(repo, tmp_path, capsys, "--image", "python:3.12-slim",
                             "--timeout", "30")
    task = out / sha[:10]
    assert code == 0 and report["kept"] == 1 and only(report)["result"] == "kept"
    assert report["harbor_was_run_on_these_tasks"] is False
    assert sorted(p.name for p in task.iterdir()) == [
        "environment", "instruction.md", "solution", "task.toml", "tests"]
    # the request is the message, without the trailer and its address
    assert (task / "instruction.md").read_text() == ASK + "\n"
    assert "example.com" not in "".join(p.read_text() for p in task.rglob("*") if p.is_file())
    there = task / "environment" / "repo"
    assert (there / "calc.py").read_text() == OLD and (there / "tests" / "test_old.py").is_file()
    assert not (there / "tests" / "test_half.py").exists()   # the hidden test is not handed over
    assert not list(task.rglob(".git"))
    assert (task / "environment" / "Dockerfile").read_text().startswith("FROM python:3.12-slim\n")
    assert (task / "tests" / "files" / "tests" / "test_half.py").read_text() == CHECK
    assert (task / "solution" / "files" / "calc.py").read_text() == NEW
    if sys.version_info >= (3, 11):
        import tomllib
        toml = tomllib.loads((task / "task.toml").read_text())
        assert toml["task"]["name"] == f"shop/{sha[:10]}" and toml["metadata"]["commit"] == sha
        assert toml["verifier"]["timeout_sec"] == 30.0
    # what Harbor would do, without the container: an empty answer scores 0, the real one 1
    for solve, want in ((False, "0"), (True, "1")):
        work = tmp_path / f"work{solve}"
        subprocess.run(["cp", "-R", str(there), str(work)], check=True, timeout=60)
        if solve:
            subprocess.run(["sh", str(task / "solution" / "solve.sh")], cwd=work, check=True,
                           timeout=60)
        assert sh(task / "tests" / "test.sh", work, tmp_path / f"logs{solve}") == want
    # the Dockerfile's last line gives the agent one commit of its own and nothing behind it
    subprocess.run(["sh", "-c", tasks.ONE_COMMIT], cwd=there, check=True, timeout=60,
                   env={**os.environ, "GIT_CONFIG_GLOBAL": os.devnull})
    assert git(there, "rev-list", "--all", "--count") == "1" and git(there, "remote") == ""


def test_nothing_in_the_repository_is_changed_and_the_tests_never_run_in_it(repo, tmp_path, capsys):
    commit(repo, ASK, **{"calc.py": NEW, "tests__test_half.py": CHECK})
    before = git(repo, "rev-parse", "HEAD"), sorted(p.name for p in repo.rglob("*"))
    marker = tmp_path / "ran-in"
    code, report, _ = mine(repo, tmp_path, capsys, test=f'pwd >> "{marker}"; {RUN}')
    assert code == 0 and report["kept"] == 1
    assert (git(repo, "rev-parse", "HEAD"), sorted(p.name for p in repo.rglob("*"))) == before
    assert git(repo, "status", "--porcelain") == ""
    assert len(git(repo, "worktree", "list").splitlines()) == 1
    ran_in = set(marker.read_text().split())
    assert len(ran_in) == 1 and str(repo) not in "".join(ran_in)   # four runs, one temporary folder
    assert not pathlib.Path(ran_in.pop()).exists()                  # and it is gone


def flaky(repo):
    commit(repo, ASK, **{"calc.py": NEW, "tests__test_half.py": CHECK + (
        "import os\nassert not os.path.exists('seen')\nopen('seen', 'w').close()\n")})


def slow(repo):
    commit(repo, ASK, **{"calc.py": NEW, "tests__test_half.py": CHECK + (
        "import os, time\nopen(os.environ['PID_FILE'], 'w').write(str(os.getpid()))\n"
        "time.sleep(30)\n")})


def submodule(repo):
    (repo / "calc.py").write_text(NEW)
    (repo / "tests" / "test_half.py").write_text(CHECK)
    git(repo, "add", "-A")
    link = f"160000,{git(repo, 'rev-parse', 'HEAD')},vendor"
    git(repo, "update-index", "--add", "--cacheinfo", link)
    git(repo, "commit", "-qm", ASK)


DROPPED = {
    "no test file changed": lambda r: commit(r, ASK, **{"calc.py": NEW}),
    "only tests changed": lambda r: commit(r, ASK, **{"tests__test_half.py": TEST}),
    "the tests pass before the change, so they prove nothing": lambda r: commit(r, ASK, **{
        "calc.py": NEW, "tests__test_half.py": TEST + "assert calc.half(8) == 4\n"}),
    "the tests do not pass with the real change": lambda r: commit(r, ASK, **{
        "calc.py": NEW, "tests__test_half.py": TEST + "assert calc.half(7) == 99\n"}),
    "the tests gave different results on two runs": flaky,
    "the tests ran past the 1 second limit": slow,
    "it changes a binary file": lambda r: commit(r, ASK, **{
        "calc.py": NEW, "tests__test_half.py": CHECK, "logo.bin": bytes(range(256))}),
    "it changes a submodule": submodule,
    "it touches a file that looks like a secret": lambda r: commit(r, ASK, **{
        "calc.py": NEW, "tests__test_half.py": CHECK, ".env": "API_TOKEN=hunter2-not-real\n"}),
    "it has no new line long enough to search the task for": lambda r: commit(r, ASK, **{
        "calc.py": "def half(n):\n    return n // 2\n", "t_test.py": CHECK}),
}


def gone(pid, wait=2.0):
    """True once `pid` has exited. A zombie counts as exited: it is dead and only waits to be
    reaped, which is PID 1's job, and some containers run a PID 1 that never reaps."""
    deadline = time.monotonic() + wait
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        try:   # Linux: field 3 of /proc/<pid>/stat is the state; Z is a zombie
            if pathlib.Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z":
                return True
        except (OSError, IndexError):
            pass
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)


@pytest.mark.parametrize("why", DROPPED)
def test_a_change_that_proves_nothing_is_dropped_and_says_why(repo, tmp_path, capsys, monkeypatch,
                                                              why):
    pid_file = tmp_path / "pid"
    monkeypatch.setenv("PID_FILE", str(pid_file))
    DROPPED[why](repo)
    code, report, out = mine(repo, tmp_path, capsys, "--timeout", "1" if "limit" in why else "30")
    assert code == 1 and report["kept"] == 0 and not out.exists()
    assert (only(report)["result"], only(report)["why"]) == ("dropped", why)
    assert "hunter2" not in json.dumps(report)
    if pid_file.exists():   # the test that hung was stopped, not left behind
        assert gone(int(pid_file.read_text()))


def test_the_plain_report_counts_each_reason_and_is_blunt_about_what_the_tasks_can_show(
        repo, tmp_path, capsys):
    commit(repo, ASK, **{"calc.py": NEW, "tests__test_half.py": CHECK})
    commit(repo, "Say what the calculator is for in its first lines",
           **{"README.md": "A calculator.\n"})
    out = tmp_path / "tasks"
    assert cli.main(["tasks", str(repo), "--test", RUN, "--out", str(out)]) == 0
    said = capsys.readouterr().out
    assert "Looked at 3 changes" in said and "1 kept, 0 need a clearer request, 2 dropped" in said
    assert "  1  no test file changed" in said and "  1  nothing comes before it here" in said
    assert "What 1 task can show" in said and "shown to hold up 0% of the time" in said
    assert "can seldom show that a cheaper setup holds up" in said
    assert "five runs of one task are still one task" in said
    assert "Harbor was not run on these tasks" in said and "assumed, not measured" in said
    assert "not in a container" in said and "your own environment and rights" in said
    assert f"Look through {out} before you send it anywhere" in said
    assert f"harbor run -p {out} -a oracle" in said and "-k N repeats each task" in said
    assert "check jobs/<first> jobs/<second> --scorer reward" in said


def test_twenty_to_fifty_tasks_almost_never_show_that_a_setup_holds_up():
    for n in (20, 50):
        c = tasks.can_show(n)
        assert c["holds_up_if_as_good"] < 0.05 and c["caught_if_clearly_worse"] < 0.5
        assert c["tasks_for_80_percent"] > 9 * n


# ---- the request ----

def test_a_name_the_hidden_tests_need_and_the_request_never_gives_is_not_kept(repo, tmp_path,
                                                                             capsys):
    """The tests call ``calc.third``, which only the real change has. No agent could guess it."""
    more = OLD + "def third(n):\n    return n // 3  # whole numbers only\n"
    check = TEST + "assert calc.third(7) == 2\n"
    sha = commit(repo, "Add a way to split a number into three equal whole parts",
                 **{"calc.py": more, "tests__test_third.py": check})
    code, report, out = mine(repo, tmp_path, capsys)
    row = only(report)
    assert code == 1 and row["result"] == "needs_request" and row["detail"] == "third"
    assert not out.exists() and report["need_request"] == 1
    # the same change, with a request of your own that names it
    asks = tmp_path / "asks.jsonl"
    asks.write_text(json.dumps({"commit": sha[:8], "request": "Add calc.third(n): a third of n, "
                                "rounded down to a whole number."}) + "\n", encoding="utf-16")
    code, report, out = mine(repo, tmp_path, capsys, "--requests", str(asks))
    assert code == 0 and only(report)["result"] == "kept"
    assert "calc.third(n)" in (out / sha[:10] / "instruction.md").read_text()


def test_a_message_the_hidden_tests_quote_must_be_in_the_request_too(repo, tmp_path, capsys):
    commit(repo, "Add a helper that doubles a whole number for the till", **{
        "other.py": "def double(n):\n    if n is None:\n        raise ValueError('no number')\n"
                    "    return n * 2\n"})
    more = ("def half(n):\n    if n < 0:\n"
            "        raise ValueError('only whole amounts from zero up')\n    return n / 2\n")
    check = TEST + ("try:\n    calc.half(-1)\nexcept ValueError as exc:\n"
                    "    assert str(exc) == 'only whole amounts from zero up'\n"
                    "else:\n    raise SystemExit(1)\n")
    commit(repo, "Refuse to halve a negative number, with a clear error",
           **{"calc.py": more, "tests__test_neg.py": check})
    row = only(mine(repo, tmp_path, capsys)[1])
    assert (row["result"], row["detail"]) == ("needs_request", "only whole amounts from zero up")
    git(repo, "commit", "-q", "--amend", "-m",
        "Refuse to halve a negative number: ValueError 'only whole amounts from zero up'")
    assert only(mine(repo, tmp_path, capsys)[1])["result"] == "kept"


def test_a_message_with_a_number_filled_in_is_still_seen(repo, tmp_path, capsys):
    more = OLD + "def report(n):\n    return f'{n} coins could not be split evenly'\n"
    check = TEST + "assert calc.report(3) == '3 coins could not be split evenly'\n"
    commit(repo, "Add calc.report(n), which says how many coins were left over",
           **{"calc.py": more, "tests__test_report.py": check})
    row = only(mine(repo, tmp_path, capsys)[1])
    assert (row["result"], row["detail"]) == ("needs_request", "coins could not be split evenly")


def test_words_every_program_has_and_modules_the_tests_import_are_not_names(repo, tmp_path,
                                                                             capsys):
    """`import math` in the change and in its test once set a change aside for "import, math"."""
    commit(repo, "Make halving round down by using the floor of the division result", **{
        "calc.py": "import math\n\n\ndef half(n):\n    return math.floor(n / 2)  # whole only\n",
        "tests__test_half.py": "import math\n" + TEST + "assert calc.half(7) == math.floor(3.5)\n"})
    assert only(mine(repo, tmp_path, capsys)[1])["result"] == "kept"


def test_a_module_the_change_created_is_still_a_name_to_give(repo, tmp_path, capsys):
    check = "import sys\nsys.path.insert(0, '.')\nimport till\nassert till.coins(7) == 7\n"
    commit(repo, "Count the coins in a new place of their own, apart from the sums",
           **{"till.py": "def coins(n):\n    return int(n)  # whole coins only\n",
              "tests__test_till.py": check})
    row = only(mine(repo, tmp_path, capsys)[1])
    assert (row["result"], row["detail"]) == ("needs_request", "till")


def test_a_name_is_given_only_as_a_whole_word(repo, tmp_path, capsys):
    """The tests need `add`; a request that says "address" does not give it."""
    change = {"calc.py": OLD + "def add(a, b):\n    return a + b  # the sum of both numbers\n",
              "tests__test_add.py": TEST + "assert calc.add(2, 3) == 5\n"}
    commit(repo, "Give the calculator a way to put the address of two numbers together", **change)
    row = only(mine(repo, tmp_path, capsys)[1])
    assert (row["result"], row["detail"]) == ("needs_request", "add")
    git(repo, "commit", "-q", "--amend", "-m", "Give the calculator calc.add(a, b), the sum")
    assert only(mine(repo, tmp_path, capsys)[1])["result"] == "kept"


def test_a_fix_quoted_inside_a_sentence_is_the_answer_too(repo, tmp_path, capsys):
    line = NEW.strip().splitlines()[-1].strip()
    commit(repo, f"{ASK} Change it to `{line}` please.",
           **{"calc.py": NEW, "tests__test_half.py": CHECK})
    assert only(mine(repo, tmp_path, capsys)[1])["why"] == "the request holds the answer"


PY = '''# runs concurrently
"""Derives a slot
for the caret notation."""
x = 1  # don't refuse ties
url = 'http://a.b//c#d'
half = total // bucket_width
def f():
    """One line."""; y = 2
    return say(
        """a message
        that refuses
        """, 1)
'''


def test_words_that_only_stand_in_prose_are_no_names():
    """On five public projects this was most of the wrong flags: "concurrently", "refuses", "ties"."""
    got = tasks.code_only(PY, ".py")
    assert len(got) == len(PY.split("\n")) and [line.rstrip() for line in got] == [
        "", "", "", "x = 1", "url = 'http://a.b//c#d'", "half = total // bucket_width", "def f():",
        "    ; y = 2", "    return say(", '        """a message', "        that refuses",
        '        """, 1)', ""]


@pytest.mark.parametrize("ending,line,left", [
    (".go", "y := 2  // measured", "y := 2  "), (".js", "u = 'a //b'", "u = 'a //b'"),
    (".c", "#define MAX_TRIES 5", "#define MAX_TRIES 5"), (".sh", "x=1 # tries", "x=1 "),
    (".css", "#wide_name {}", "#wide_name {}"), ("", "a // b # c", "a // b # c"),
    (".py", "x = (1  # half a file", "x = (1  # half a file")])
def test_a_mark_is_a_comment_only_where_the_language_says_so(ending, line, left):
    assert tasks.code_only(line, ending) == [left]


def test_a_change_whose_comments_share_a_word_with_its_tests_is_kept(repo, tmp_path, capsys):
    commit(repo, ASK, **{"calc.py": NEW.replace("whole numbers only", "refuses a leftover fraction"),
                         "tests__test_half.py": CHECK + "# it refuses a leftover fraction\n"})
    assert only(mine(repo, tmp_path, capsys)[1])["result"] == "kept"


def test_an_ordinary_word_in_a_comment_defines_nothing():
    text = "# the function return value\nexport async function open(a) {\n    def round(x):"
    assert tasks.DEFINES.findall(text) == ["open", "round"]


def test_a_new_function_named_like_a_built_in_must_still_be_named(repo, tmp_path, capsys):
    """An agent cannot guess that the tests want a function of the change's own called `round`."""
    new = "def round(values, places):\n    return [float(f'{v:.{places}f}') for v in values]\n"
    test = TEST + "assert calc.round([1.26], 1) == [1.3]\n"
    commit(repo, "Add a helper that shortens every number in a list",
           **{"calc.py": new, "tests__test_short.py": test})
    row = only(mine(repo, tmp_path, capsys)[1])
    assert (row["result"], row["detail"]) == ("needs_request", "round")


@pytest.mark.parametrize("how", ["message", "--requests"])
def test_a_request_that_pastes_the_new_code_is_set_aside(repo, tmp_path, capsys, how):
    pasted = ASK + "\n\n```\n+    return n // 2  # whole numbers only, rounded down\n```"
    sha = commit(repo, pasted if how == "message" else ASK,
                 **{"calc.py": NEW, "tests__test_half.py": CHECK})
    asks = tmp_path / "asks.jsonl"
    asks.write_text(json.dumps({"commit": sha, "request": pasted}) + "\n")
    more = ["--requests", str(asks)] * (how != "message")
    code, report, out = mine(repo, tmp_path, capsys, *more)
    row = only(report)
    assert code == 1 and not out.exists() and (row["result"], row["why"], row["detail"]) == (
        "needs_request", "the request holds the answer", "1 of its 1 new lines are in the request")


def test_a_name_that_was_already_in_the_code_needs_no_mention(repo, tmp_path, capsys):
    commit(repo, ASK, **{"calc.py": NEW, "tests__test_half.py": CHECK})   # half was there already
    assert only(mine(repo, tmp_path, capsys)[1])["result"] == "kept"


def test_a_request_too_thin_to_act_on_is_set_aside(repo, tmp_path, capsys):
    commit(repo, "fix rounding", **{"calc.py": NEW, "tests__test_half.py": CHECK})
    row = only(mine(repo, tmp_path, capsys)[1])
    assert (row["result"], row["why"], row["detail"]) == (
        "needs_request", "the request is too thin to act on", "2 words")


# ---- the answer must not be findable ----

def test_the_real_fix_left_where_an_agent_could_find_it_is_caught(repo, tmp_path, capsys):
    """The same change twice. The second time an earlier commit left a copy of the fix in a notes
    file, as a patch. Its tests still prove it, but the answer is in the folder the agent gets."""
    fix = {"calc.py": NEW, "tests__test_half.py": CHECK}
    commit(repo, ASK, **fix)
    assert only(mine(repo, tmp_path, capsys)[1])["result"] == "kept"
    git(repo, "reset", "-q", "--hard", "HEAD~1")
    commit(repo, "Keep a note of what to try next for the rounding problem",
           **{"notes__ideas.patch": "--- a/calc.py\n+++ b/calc.py\n-    return n / 2\n"
              "+    return n // 2  # whole numbers only, rounded down\n"})
    commit(repo, ASK, **fix)
    code, report, out = mine(repo, tmp_path, capsys)
    row = only(report)
    assert code == 1 and not out.exists() and row["result"] == "dropped"
    assert row["why"] == "an agent could find the answer in the task"
    assert row["detail"] == "1 of its 1 new lines are already in notes/ideas.patch"


def test_the_fix_left_as_a_comment_in_the_file_itself_is_caught(repo, tmp_path, capsys):
    commit(repo, "Note the idea for the rounding problem beside the code", **{
        "calc.py": OLD + "    #   return n // 2  # whole numbers only, rounded down\n"})
    commit(repo, ASK, **{"calc.py": NEW, "tests__test_half.py": CHECK})
    row = only(mine(repo, tmp_path, capsys)[1])
    assert row["why"] == "an agent could find the answer in the task"


def test_history_left_in_a_finished_task_is_caught(tmp_path):
    (tmp_path / "repo" / "sub" / ".git").mkdir(parents=True)
    (tmp_path / "repo" / "calc.py").write_text(OLD)
    needle = {"anything at all that is long"}
    assert tasks.find(tmp_path, needle)[0] == "there is a .git in repo/sub"
    (tmp_path / "repo" / "sub" / ".git").rmdir()
    assert tasks.find(tmp_path, needle)[0] == ""


def test_one_shared_line_among_many_is_not_called_a_leak(repo, tmp_path, capsys):
    """A change that reuses one long line the code already has elsewhere is not a planted answer."""
    shared = "        raise ValueError('the amount must be a whole number')\n"
    commit(repo, "Add a helper that doubles a whole number for the till", **{
        "other.py": "def double(n):\n    if n != int(n):\n" + shared + "    return n * 2\n"})
    new = ("def half(n):\n    if n != int(n):\n" + shared
           + "    whole = int(n)  # no fractions here\n"
           "    return whole // 2  # rounded down, always\n"
           "    # the till never holds part of a coin\n")
    commit(repo, ASK, **{"calc.py": new, "tests__test_half.py": CHECK})
    assert only(mine(repo, tmp_path, capsys)[1])["result"] == "kept"


def test_a_secret_file_in_the_repository_is_never_copied(repo, tmp_path, capsys):
    commit(repo, "Keep the local settings beside the code for now", **{
        ".env": "API_TOKEN=hunter2-not-real\n", "deploy__server.pem": "hunter2-not-real\n"})
    sha = commit(repo, ASK, **{"calc.py": NEW, "tests__test_half.py": CHECK})
    code, report, out = mine(repo, tmp_path, capsys)
    assert code == 0 and (out / sha[:10] / "environment" / "repo" / "calc.py").is_file()
    assert not [p for p in out.rglob("*") if p.name in (".env", "server.pem")]
    assert not [p for p in out.rglob("*") if p.is_file() and b"hunter2" in p.read_bytes()]


def test_a_key_inside_an_ordinary_file_is_named_and_the_folder_is_to_be_looked_through(
        repo, tmp_path, capsys):
    fake = "AKIA" + "ABCDEFGHIJKLMNOP"   # the shape of a key, made up here
    commit(repo, "Keep the settings for the till in a module of their own", **{
        "settings.py": f"KEY = '{fake}'\n"})
    commit(repo, ASK, **{"calc.py": NEW, "tests__test_half.py": CHECK})
    code, report, _ = mine(repo, tmp_path, capsys)
    assert code == 0 and only(report)["keys"] == ["environment/repo/settings.py"]
    assert fake not in json.dumps(report)


def test_a_link_that_points_outside_the_repository_is_left_out(repo, tmp_path, capsys):
    (tmp_path / "private.txt").write_text("not part of the repository")
    (repo / "outside").symlink_to(tmp_path / "private.txt")
    (repo / "inside").symlink_to("calc.py")
    commit(repo, "Link the notes kept beside the repository, and the calculator")
    sha = commit(repo, ASK, **{"calc.py": NEW, "tests__test_half.py": CHECK})
    code, _, out = mine(repo, tmp_path, capsys)
    there = out / sha[:10] / "environment" / "repo"
    assert code == 0 and (there / "inside").is_symlink() and not (there / "outside").is_symlink()


def test_files_git_leaves_out_of_an_archive_are_named(repo, tmp_path, capsys):
    commit(repo, "Keep the helper out of release archives", **{
        ".gitattributes": "helper.py export-ignore\n", "helper.py": "def one():\n    return 1\n"})
    commit(repo, ASK, **{"calc.py": NEW, "tests__test_half.py": CHECK})
    row = only(mine(repo, tmp_path, capsys)[1])
    assert (row["why"], row["detail"]) == (
        "git left files out of the copy (export-ignore in .gitattributes)", "helper.py")


def test_told_to_stop_it_cleans_up_as_on_ctrl_c(repo, tmp_path, capsys, monkeypatch):
    commit(repo, ASK, **{"calc.py": NEW, "tests__test_half.py": CHECK})
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tasks.tempfile, "tempdir", str(scratch))
    monkeypatch.setenv("PID_FILE", str(tmp_path / "pid"))
    slow = "import os, time\nopen(os.environ['PID_FILE'], 'w').write(str(os.getpid()))\n"
    (tmp_path / "t.py").write_text(slow + "time.sleep(30)\n")
    real = tasks._sh

    def told_to_stop(*a, **k):   # SIGTERM arrives while the tests are running
        tasks.signal.setitimer(tasks.signal.ITIMER_REAL, 1.5)
        return real(*a, **k)
    before = tasks.signal.signal(tasks.signal.SIGALRM,
                                 lambda *_: os.kill(os.getpid(), tasks.signal.SIGTERM))
    monkeypatch.setattr(tasks, "_sh", told_to_stop)
    try:
        code = cli.main(["tasks", str(repo), "--out", str(tmp_path / "out"), "--test",
                         f'"{sys.executable}" "{tmp_path / "t.py"}"'])
    finally:
        tasks.signal.signal(tasks.signal.SIGALRM, before)
    assert code == 130 and "stopped" in capsys.readouterr().out
    assert list(scratch.iterdir()) == [] and not (tmp_path / "out").exists()
    assert gone(int((tmp_path / "pid").read_text()))   # what the tests started is gone too
    assert tasks.signal.getsignal(tasks.signal.SIGTERM) is tasks.signal.SIG_DFL


# ---- every kind of history ends in a sentence ----

def test_a_rename_is_put_back_by_the_solution(repo, tmp_path, capsys):
    git(repo, "mv", "calc.py", "sums.py")
    check = "import sys\nsys.path.insert(0, '.')\nimport sums\nassert sums.half(7) == 3\n"
    sha = commit(repo, "Move the calculator to sums.py and make halving round down",
                 **{"sums.py": NEW, "tests__test_sums.py": check,
                    "tests__test_old.py": check.replace("7) == 3", "4) == 2")})
    code, report, out = mine(repo, tmp_path, capsys)
    assert code == 0 and only(report)["result"] == "kept"
    assert "rm -f -- calc.py\n" in (out / sha[:10] / "solution" / "solve.sh").read_text()
    assert (out / sha[:10] / "environment" / "repo" / "calc.py").is_file()


def test_a_merge_is_read_as_everything_it_brought_in(repo, tmp_path, capsys):
    git(repo, "checkout", "-q", "-b", "rounding")
    commit(repo, "wip", **{"calc.py": NEW})
    commit(repo, "wip tests", **{"tests__test_half.py": CHECK})
    git(repo, "checkout", "-q", "main")
    git(repo, "merge", "-q", "--no-ff", "rounding", "-m", "Merge branch 'rounding'")
    sha = git(repo, "rev-parse", "HEAD")
    code, report, _ = mine(repo, tmp_path, capsys)
    assert [x["commit"] for x in report["changes"]] == [sha, git(repo, "rev-parse", "HEAD~1")]
    # a merge that says nothing of its own is a sync, not a change somebody asked for
    assert (only(report)["result"], only(report)["why"]) == (
        "dropped", "it is a merge with no description of its own")
    git(repo, "commit", "-q", "--amend", "-m", f"Merge pull request #7 from shop/rounding\n\n{ASK}")
    sha = git(repo, "rev-parse", "HEAD")
    code, report, out = mine(repo, tmp_path, capsys)
    assert code == 0 and (out / sha[:10] / "instruction.md").read_text() == ASK + "\n"


def test_a_squash_is_one_change(repo, tmp_path, capsys):
    git(repo, "checkout", "-q", "-b", "rounding")
    commit(repo, "wip", **{"calc.py": NEW})
    commit(repo, "wip tests", **{"tests__test_half.py": CHECK})
    git(repo, "checkout", "-q", "main")
    git(repo, "merge", "-q", "--squash", "rounding")
    git(repo, "commit", "-qm", f"{ASK} (#7)\n\n* wip\n* wip tests")
    code, report, _ = mine(repo, tmp_path, capsys)
    assert code == 0 and len(report["changes"]) == 2 and only(report)["result"] == "kept"


def test_a_shallow_clone_says_its_history_is_cut(repo, tmp_path, capsys):
    commit(repo, ASK, **{"calc.py": NEW, "tests__test_half.py": CHECK})
    git(tmp_path, "clone", "-q", "--depth", "1", f"file://{repo}", "cut")
    code, report, _ = mine(tmp_path / "cut", tmp_path, capsys)
    assert code == 1 and "This clone is shallow" in report["notes"][0]
    assert only(report)["why"] == "nothing comes before it here"
    assert only(report)["detail"] == "the first change, or the end of a shallow clone"


def test_a_partial_clone_says_git_will_download_what_it_lacks(repo, tmp_path, capsys):
    commit(repo, ASK, **{"calc.py": NEW, "tests__test_half.py": CHECK})
    git(repo, "config", "uploadpack.allowFilter", "true")
    git(tmp_path, "clone", "-q", "--filter=blob:none", f"file://{repo}", "part")
    code = cli.main(["tasks", str(tmp_path / "part"), "--test", RUN, "--out", str(tmp_path / "o"),
                     "--json"])
    said = capsys.readouterr()
    report = json.loads(said.out)
    assert "This is a partial clone" in said.err   # at once, before the first download
    assert code == 0 and report["kept"] == 1 and "This is a partial clone" in report["notes"][0]


def test_a_bare_repository_works_because_only_commits_are_read(repo, tmp_path, capsys):
    commit(repo, ASK, **{"calc.py": NEW, "tests__test_half.py": CHECK})
    git(tmp_path, "clone", "-q", "--bare", str(repo), "bare.git")
    code, report, _ = mine(tmp_path / "bare.git", tmp_path, capsys)
    assert code == 0 and report["kept"] == 1 and report["notes"] == []


def test_work_that_is_not_committed_is_left_out_and_said_to_be(repo, tmp_path, capsys):
    sha = commit(repo, ASK, **{"calc.py": NEW, "tests__test_half.py": CHECK})
    (repo / "calc.py").write_text(NEW + "# half done, not committed\n")
    code, report, out = mine(repo, tmp_path, capsys)
    assert code == 0 and report["notes"] == [
        "Work that is not committed is left out: tasks are made from commits only."]
    assert "half done" not in (out / sha[:10] / "solution" / "files" / "calc.py").read_text()


def test_one_package_of_a_larger_repository(repo, tmp_path, capsys):
    (repo / "pkg").mkdir()
    git(repo, "mv", "calc.py", "pkg/calc.py")
    git(repo, "mv", "tests", "pkg/tests")
    commit(repo, "Move the calculator into its own package folder",
           **{"web__app.js": "// the site\n"})
    sha = commit(repo, ASK, **{"pkg__calc.py": NEW, "pkg__tests__test_half.py": CHECK,
                               "web__app.js": "// the site, changed in the same commit\n"})
    code, report, out = mine(repo, tmp_path, capsys, "--dir", "pkg/")
    there = out / sha[:10] / "environment" / "repo"
    assert code == 0 and (there / "calc.py").is_file() and not (there / "web").exists()
    assert [x["why"] for x in report["changes"]] == ["", "--dir is not there before it"]
    assert cli.main(["tasks", str(repo / "pkg"), "--test", RUN, "--out", str(tmp_path / "x")]) == 2
    assert "give the top folder and --dir pkg" in capsys.readouterr().out


def test_tests_named_another_way_are_found_with_a_pattern(repo, tmp_path, capsys):
    commit(repo, ASK, **{"calc.py": NEW, "checks__half.py": CHECK})
    assert only(mine(repo, tmp_path, capsys)[1])["why"] == "no test file changed"
    code, report, _ = mine(repo, tmp_path, capsys, "--tests", "checks/*.py")
    assert code == 0 and only(report)["result"] == "kept"


@pytest.mark.parametrize("case", ["huge", "not a repository", "a file", "missing", "no commits",
                                  "out in use", "bad requests", "bad numbers"])
def test_what_cannot_be_mined_is_refused_in_a_sentence(repo, tmp_path, capsys, monkeypatch, case):
    empty = tmp_path / "empty"
    empty.mkdir()
    (tmp_path / "used").mkdir()
    (tmp_path / "used" / "mine.txt").write_text("keep me")
    (tmp_path / "asks.jsonl").write_text('{"commit": "abc", "request": "too short an id"}\n')
    target, more, want = {
        "huge": (repo, [], "too much. Point --dir at one package"),
        "not a repository": (empty, [], "is not a git repository"),
        "a file": (repo / "calc.py", [], "is not a git repository"),
        "missing": (tmp_path / "gone", [], "is not a git repository"),
        "no commits": (empty, [], "has no commits yet"),
        "out in use": (repo, ["--out", str(tmp_path / "used")], "already there and not empty"),
        "bad requests": (repo, ["--requests", str(tmp_path / "asks.jsonl")], "line 1 of"),
        "bad numbers": (repo, ["--last", "0"], "--last and --timeout are 1 or more"),
    }[case]
    if case == "huge":
        monkeypatch.setattr(tasks, "TOO_BIG_MB", 0)
    if case == "no commits":
        git(empty, "init", "-q")
    order = ["tasks", str(target), "--test", RUN, "--out", str(tmp_path / "new"), *more]
    assert cli.main(order) == 2
    said = capsys.readouterr().out
    assert said.startswith("tasks: nothing was made: ") and want in said and "Traceback" not in said
    assert not (tmp_path / "new").exists()
    assert (tmp_path / "used" / "mine.txt").read_text() == "keep me"


def test_ctrl_c_leaves_no_temporary_copy_and_keeps_what_was_made(repo, tmp_path, capsys,
                                                                 monkeypatch):
    first = commit(repo, "Add calc.third(n): a third of n, rounded down to a whole number.", **{
        "calc.py": OLD + "def third(n):\n    return n // 3  # whole numbers only\n",
        "tests__test_third.py": TEST + "assert calc.third(7) == 2\n"})
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tasks.tempfile, "tempdir", str(scratch))
    real, seen = tasks.prove, []

    def stop_after_one(*a, **k):   # Ctrl-C lands while the second change's tests run
        if seen:
            raise KeyboardInterrupt
        seen.append(1)
        return real(*a, **k)
    monkeypatch.setattr(tasks, "prove", stop_after_one)
    commit(repo, ASK, **{"calc.py": NEW, "tests__test_half.py": CHECK})   # newest: done first
    order = ["tasks", str(repo), "--test", RUN, "--out", str(tmp_path / "out")]
    assert cli.main(order) == 130 and "stopped" in capsys.readouterr().out
    assert list(scratch.iterdir()) == [] and len(list((tmp_path / "out").iterdir())) == 1
    monkeypatch.setattr(tasks, "prove", real)   # nothing half-made is in the way of a second go
    assert cli.main([*order[:-1], str(tmp_path / "again")]) == 0
    assert (tmp_path / "again" / first[:10] / "task.toml").is_file()


def test_stopped_while_python_holds_its_own_lock_it_still_ends(tmp_path, monkeypatch):
    """Once in some hundred runs the signal landed between taking the lock and using it, and the command hung for
    good on a child that had long ended (2026-12-30)."""
    started = []

    class Unlucky(tasks.subprocess.Popen):
        def wait(self, timeout=None):
            started.append(self.pid)
            assert self._waitpid_lock.acquire(timeout=5), "it waits for a lock that nobody will give back"
            raise KeyboardInterrupt
    monkeypatch.setattr(tasks.subprocess, "Popen", Unlucky)
    (tmp_path / "s.sh").write_text("sleep 30\n")
    with pytest.raises(KeyboardInterrupt):
        tasks._sh(tmp_path / "s.sh", tmp_path, tmp_path, 20)
    assert len(started) == 1 and gone(started[0])
