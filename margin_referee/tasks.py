"""``tasks``: turn your own merged changes into proven test tasks for a coding agent, so two setups
(model, prompt, skill, harness) can be compared on your own code.

    margin-referee tasks . --test "python -m pytest -q {files}" --out tasks

It walks the last changes on the branch you are on (``--first-parent``, so a merge is read as
everything it brought in and a squash as one change) and makes a Harbor task from each one that
can be proven. Nothing is checked out or changed in your repository: every file comes out of
``git archive`` into a temporary folder, and your test command is started in that copy, with a
time limit. The copy is not a sandbox: the command has your own environment and rights. The
folder is removed when it ends, also on Ctrl-C or when the run is told to stop, and what the
tests started is stopped with it. Test output is thrown away, never printed or kept. The one
exception: in a partial clone git downloads the files it lacks and keeps them there, and says so.

A change is kept only when all of this holds:

* It changed a test file and something that is not a test. The changed tests become the hidden
  tests; ``{files}`` in ``--test`` is replaced by them.
* The hidden tests PASS with the real change and FAIL without it, each twice, run through the
  task's own ``solution/solve.sh`` and ``tests/test.sh``. Failing without it is what an empty
  answer scores, so an agent that does nothing fails.
* The folder the agent gets (``environment/repo``) is the tracked files from before the change
  with the changed tests taken out: no ``.git``, no history, no remote. It is then searched for
  the lines the real change added outside the tests (20 characters or more). When one file holds
  half of them or more, the answer is findable and the change is dropped.
* The request is the change's own message (trailers taken off), or yours from ``--requests``.
  It is never written from the diff. A request under five words, or hidden tests that use a
  name or a quoted message that only the real change has and the request never gives, is not
  kept: no agent could guess it. Those are listed apart, proven otherwise, for you to write.
  Names and messages are compared as text, so a message put together from parts is seen only
  where the tests quote a piece of it as the code writes it. Words every program has (``import``,
  ``return``, ``len``) and a module the tests import themselves are not such names.
* The request does not hold the answer. A message that pastes the new lines is set aside too.

Files that look like secrets (``.env``, keys, credential files) are never copied, and a change
that touches one is dropped. A secret written inside an ordinary source file IS copied: kept
tasks are searched for a few well-known key shapes and the files are named, but look through
the folder before you send it anywhere. A link that points outside the repository is left out.
"""
from __future__ import annotations

import argparse
import builtins
import fnmatch
import io
import json
import keyword
import os
import pathlib
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import tokenize

from margin_referee import breaks, files as files_mod, forecast

TEST_NAME = re.compile(r"(^|/)(test_[^/]*|[^/]*(_test|\.test|\.spec|_spec|Tests?)\.[^/.]+)$")
TEST_DIR = re.compile(r"(^|/)(tests?|__tests__|specs?|testdata)/")
SECRETS = (".env", ".env.*", "*.pem", "*.key", "*.p12", "*.pfx", "*.keystore", "*.tfvars", "id_rsa",
           "id_dsa", "id_ecdsa", "id_ed25519", ".netrc", ".npmrc", ".pypirc", ".htpasswd",
           "credentials.json", "secrets.json", "secrets.y*ml")
MERGE = re.compile(r"^Merge (pull request|branch|remote-tracking branch|tag) .*\n?")
WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
QUOTED = re.compile(r"""(["'])((?:(?!\1).){4,})\1""")
IMPORT = re.compile(r"\s*(?:import|from|use|using|require|#\s*include)\s+<?([\w.:/]+)")
BRINGS_IN = re.compile(r"^\s*(import|from|use|#\s*include)\b|\brequire\s*\(|\bfrom\s+[\"']")
KEY = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----|\bAKIA[0-9A-Z]{16}\b|\bgh[pousr]_\w{36,}"
                 r"|\bsk-[\w-]{32,}|\bxox[abprs]-[\w-]{10,}|\bAIza[\w-]{35}")
#: Words every program in a language has: never a name that only one change has.
COMMON = set(keyword.kwlist) | set(dir(builtins)) | set("""
    abstract any async await boolean break case catch char class console const constructor
    continue default defer delete describe double else enum error expect export extends false
    final finally float fmt func function implements import instanceof interface let long module
    namespace new nil null number object override package private protected public require
    return self static string struct super switch test this throw throws true try typeof
    undefined unless use var void while yield Array Error JSON Math Number Object Promise String
    """.split())
#: A new line shorter than this is in too many files by chance to be searched for.
LINE = 20
HUNK = re.compile(r"^@@ -\S+ \+(\d+)(?:,(\d+))? @@", re.M)
#: What starts a comment, by file ending. A file not named here keeps every word.
MARK = {**dict.fromkeys(".c .cc .cpp .cs .go .h .hpp .java .js .jsx .kt .mjs .rs .swift .ts .tsx".split(), "//"),
        **dict.fromkeys(".rb .sh .toml .yaml .yml".split(), "#")}
# at the start of a line, so "the function return value" in a comment defines nothing
DEFINES = re.compile(r"^\s*(?:(?:export|default|async|pub|public|static)\s+)*"
                     r"(?:def|class|function|func|fn|const|let|var|type|struct)\s+(\w+)", re.M)
#: A request with fewer words than this cannot be acted on.
WORDS = 5
#: The tracked files are copied three times for each change.
TOO_BIG_MB = 200
GIT_SECONDS = 120
#: The agent starts from one commit of its own, when the image has git.
ONE_COMMIT = ("if command -v git >/dev/null; then git init -q && git add -A && git -c "
              "user.name=task -c user.email=task@localhost commit -qm Start; fi")
SHELL = """#!/bin/sh
# Made by margin-referee tasks. {what}
here=$(cd "$(dirname "$0")" && pwd)
"""


def _git(repo, *args, literal: bool = False, ok: bool = False) -> str:
    env = {**os.environ, "GIT_LITERAL_PATHSPECS": "1"} if literal else None
    r = subprocess.run(["git", "--no-optional-locks", "-c", "core.fsmonitor=", "-C", str(repo),
                        *args], capture_output=True, env=env, timeout=GIT_SECONDS)
    if r.returncode and not ok:
        said = r.stderr.decode("utf-8", "replace").strip().splitlines()
        raise ValueError(said[-1] if said else f"git {args[0]} failed")
    return "" if r.returncode else r.stdout.decode("utf-8", "replace")


def _secret(path: str) -> bool:
    return any(fnmatch.fnmatch(path.rsplit("/", 1)[-1], s) for s in SECRETS)


def _unpack(repo, tree: str, dest: pathlib.Path, paths=None) -> list:
    """The tracked files of ``tree`` into ``dest``: all but the secrets, or only ``paths``.
    Returns the files git itself left out. Links that point outside ``dest`` are taken out."""
    dest.mkdir(parents=True, exist_ok=True)
    if paths == []:
        return []
    spec = paths if paths else [".", *(f":(exclude,glob)**/{s}" for s in SECRETS)]
    tar = dest.parent / f"{dest.name}.tar"
    _git(repo, "archive", "--format=tar", "-o", str(tar), tree, "--", *spec, literal=bool(paths))
    with tarfile.open(tar) as t:   # the "tar" filter keeps links as git stored them
        t.extractall(dest, **({"filter": "tar"} if hasattr(tarfile, "tar_filter") else {}))
    tar.unlink()
    want = paths or _git(repo, "ls-tree", "-r", "-z", "--name-only", tree).split("\0")
    left_out = [p for p in want if p and not _secret(p) and not os.path.lexists(dest / p)]
    for root, dirs, names in os.walk(dest):
        for p in (pathlib.Path(root, n) for n in dirs + names):
            if p.is_symlink() and not p.resolve().is_relative_to(dest.resolve()):
                p.unlink()
    return left_out


def code_only(text: str, ending: str) -> list:
    """The file's lines without comments and docstrings: a word that only stands in prose
    ("concurrently", "refuses") is nothing an agent has to guess. On five public projects a third of
    the changes set aside for a name were set aside for such words. When in doubt a word stays: a
    change set aside for nothing is seen, an unfair task that was kept is not."""
    lines = text.split("\n")
    if ending != ".py":
        if mark := MARK.get(ending):   # to the end of the line, unless it stands inside quotes
            rx = re.compile(rf"(?:^|(?<=\s)){mark}(?![^\"]*\"[^\"]*$)(?![^']*'[^']*$).*")
            lines = [rx.sub("", line) for line in lines]
        return lines
    try:
        tokens = [t for t in tokenize.generate_tokens(io.StringIO(text).readline)
                  if t.type != tokenize.NL]
    except (tokenize.TokenError, SyntaxError):
        return lines
    code = [t for t in tokens if t.type != tokenize.COMMENT]
    starts = {tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT}
    prose = [t for t in tokens if t.type == tokenize.COMMENT]
    prose += [t for before, t, after in zip([None, *code], code, code[1:])   # a string on its own
              if t.type == tokenize.STRING and (before is None or before.type in starts)
              and (after.type == tokenize.NEWLINE or after.string == ";")]
    for t in sorted(prose, key=lambda t: t.start, reverse=True):
        (top, left), (end, right) = t.start, t.end
        rest = lines[end - 1][right:]
        lines[top:end] = [""] * (end - top)
        lines[top - 1] = lines[top - 1][:left] + rest
    return lines


def _new_code(folder: pathlib.Path, rows: dict) -> str:
    """What the change added to these files, without its comments and docstrings."""
    out = []
    for path, numbers in rows.items():
        if numbers and (folder / path).is_file():
            lines = code_only((folder / path).read_bytes().decode("utf-8", "replace"),
                              pathlib.PurePosixPath(path).suffix)
            out += [lines[n - 1] for n in numbers if n <= len(lines)]
    return "\n".join(out)


def keys(folder: pathlib.Path) -> list:
    """The files under ``folder`` that hold what looks like a well-known kind of key."""
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*")
                  if p.is_file() and not p.is_symlink()
                  and KEY.search(p.read_bytes().decode("utf-8", "ignore")))


def _norm(line: str) -> str:
    """A line as it would still be found inside a patch or behind a comment mark."""
    return line.strip().lstrip("+-#/*;>` ").strip().rstrip("`")


def find(folder: pathlib.Path, needles: set, names=None) -> tuple:
    """``(why an agent could find the answer under folder, or "", which of names are there)``."""
    seen: set = set()
    for root, dirs, names_here in os.walk(folder):
        if ".git" in dirs or ".git" in names_here:
            return f"there is a .git in {pathlib.Path(root).relative_to(folder).as_posix()}", seen
        for name in names_here:
            p = pathlib.Path(root, name)
            data = b"" if p.is_symlink() else p.read_bytes()
            if b"\0" in data:   # not text: a line cannot be looked for in it
                continue
            text, rel = data.decode("utf-8", "ignore"), p.relative_to(folder).as_posix()
            if names:
                seen.update(names.findall(text))
            hits = needles & {_norm(line) for line in text.splitlines()}
            if needles and 2 * len(hits) >= len(needles):
                return f"{len(hits)} of its {len(needles)} new lines are already in {rel}", seen
    return "", seen


def _sh(script: pathlib.Path, cwd: pathlib.Path, logs: pathlib.Path, seconds: int):
    """Run one of the task's own scripts in a copy. None when it ran past the limit. What it
    prints is thrown away, and everything it started is stopped."""
    quiet = subprocess.DEVNULL
    p = subprocess.Popen(["sh", str(script)], cwd=cwd, stdin=quiet, stdout=quiet, stderr=quiet,
                         env={**os.environ, "VERIFIER_LOGS": str(logs)}, start_new_session=True)
    try:
        return p.wait(seconds)
    except subprocess.TimeoutExpired:
        return None
    finally:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        breaks.reap(p)


def prove(task: pathlib.Path, tmp: pathlib.Path, seconds: int) -> tuple:
    """``("", "")`` when the task's tests pass with the real change and fail without it, twice
    each; else ``(why not, detail)``."""
    work, logs = tmp / "run", tmp / "logs"
    for solved in (True, False):
        shutil.rmtree(work, ignore_errors=True)
        shutil.copytree(task / "environment" / "repo", work, symlinks=True)
        if solved and _sh(task / "solution" / "solve.sh", work, logs, seconds) != 0:
            return "the real change could not be put back on the files before it", ""
        for again in (False, True):
            shutil.rmtree(logs, ignore_errors=True)
            if _sh(task / "tests" / "test.sh", work, logs, seconds) is None:
                return f"the tests ran past the {seconds} second limit", ""
            said = [(logs / f).read_bytes().decode().strip() if (logs / f).is_file() else "?"
                    for f in ("reward.txt", "exit_code.txt")]
            if (said[0] == "1") != solved:
                why = ("the tests gave different results on two runs" if again else
                       "the tests do not pass with the real change" if solved else
                       "the tests pass before the change, so they prove nothing")
                return why, f"exit {said[1]}"
    return "", ""


def _write(task: pathlib.Path, name: str, sha: str, request: str, run: list, gone: list, a) -> None:
    command = a.test.replace("{files}", " ".join(shlex.quote(p) for p in run))
    (task / "instruction.md").write_text(request + "\n", encoding="utf-8")
    (task / "task.toml").write_text(
        f'[task]\nname = "{name}/{sha[:10]}"\n\n[metadata]\nmade_by = "margin-referee tasks"\n'
        f'commit = "{sha}"\n\n[verifier]\ntimeout_sec = {float(a.timeout)}\n', encoding="utf-8")
    (task / "environment" / "Dockerfile").write_text(
        f"FROM {a.image}\nWORKDIR /app\nCOPY repo/ /app/\nRUN {ONE_COMMIT}\n", encoding="utf-8")
    scripts = {
        "solution/solve.sh": SHELL.format(
            what="Puts the real change in place: the answer, for Harbor's oracle only.")
        + 'cp -R "$here/files/." .\n' + "".join(f"rm -f -- {shlex.quote(p)}\n" for p in gone),
        "tests/test.sh": SHELL.format(
            what="Puts the hidden tests back, runs them and writes the reward.")
        + 'logs=${VERIFIER_LOGS:-/logs/verifier}\nmkdir -p "$logs"\n'
        + f'cp -R "$here/files/." . && ( {command} )\ncode=$?\n'
        + 'echo "$code" > "$logs/exit_code.txt"\n'
        + 'if [ "$code" -eq 0 ]; then echo 1; else echo 0; fi > "$logs/reward.txt"\n'}
    for path, text in scripts.items():
        (task / path).write_text(text, encoding="utf-8")
        (task / path).chmod(0o755)


def _one(repo, sha: str, a, asked: dict, tmp: pathlib.Path) -> dict:
    said, _, trailers = (s.strip() for s in _git(
        repo, "show", "-s", "--format=%B%x00%(trailers)", sha).partition("\0"))
    if trailers and said.endswith(trailers):
        said = said[:-len(trailers)].strip()
    row = {"commit": sha, "subject": said.split("\n")[0][:100]}

    def end(why: str, detail: str = "", result: str = "dropped") -> dict:
        return {**row, "result": result, "why": why, "detail": detail}

    request = next((text for c, text in asked.items() if sha.startswith(c)),
                   MERGE.sub("", said)).strip()
    if not request and _git(repo, "rev-parse", "--verify", "-q", f"{sha}^2", ok=True):
        return end("it is a merge with no description of its own")
    parent = _git(repo, "rev-parse", "--verify", "-q", f"{sha}^1", ok=True).strip()
    t0, t1 = (_git(repo, "rev-parse", "--verify", "-q", f"{c}:{a.dir}" if a.dir else
                   f"{c}^{{tree}}", ok=True).strip() if c else "" for c in (parent, sha))
    if not t0 or not t1:
        return end("nothing comes before it here" if not parent else "--dir is not there before it",
                   "" if parent else "the first change, or the end of a shallow clone")
    raw = _git(repo, "diff-tree", "-r", "--no-renames", "-z", t0, t1).split("\0")
    changed = [(meta.split()[4], path, meta) for meta, path in zip(raw[::2], raw[1::2])]
    if any("160000" in meta.split()[:2] for _, _, meta in changed):
        return end("it changes a submodule")
    if any(_secret(p) for _, p, _ in changed):
        return end("it touches a file that looks like a secret")

    def runs(p: str) -> bool:
        return bool(fnmatch.fnmatch(p, a.tests) if a.tests else TEST_NAME.search(p))

    def side(p: str) -> bool:
        return bool(runs(p) or TEST_DIR.search(p))

    hidden = [p for s, p, _ in changed if s != "D" and side(p)]
    run = [p for p in hidden if runs(p)]
    source = [(s, p) for s, p, _ in changed if not side(p)]
    if not run:
        return end("no test file changed")
    if not source:
        return end("only tests changed")
    added, new_rows = [], []
    for paths in (hidden, [p for _, p in source]):
        diff = _git(repo, "diff", "-U0", "--no-renames", "--no-ext-diff", "--no-textconv",
                    "--no-color", t0, t1, "--", *paths, literal=True)
        if re.search(r"^Binary files .* differ$", diff, re.M):
            return end("it changes a binary file")
        added.append([line[1:] for line in diff.splitlines()
                      if line.startswith("+") and not line.startswith("+++ ")])
        rows = {}
        for p in paths:
            one = _git(repo, "diff", "-U0", "--no-renames", "--no-ext-diff", "--no-textconv",
                       "--no-color", t0, t1, "--", p, literal=True)
            rows[p] = [n for start, many in HUNK.findall(one)
                       for n in range(int(start), int(start) + int(many or 1))]
        new_rows.append(rows)

    task = tmp / sha[:10]
    if left_out := _unpack(repo, t0, task / "environment" / "repo"):
        return end("git left files out of the copy (export-ignore in .gitattributes)", left_out[0])
    for s, p, _ in changed:   # the changed tests are not in what the agent gets
        if side(p) and (s == "D" or p in run):
            (task / "environment" / "repo" / p).unlink(missing_ok=True)
    _unpack(repo, t1, task / "tests" / "files", hidden)
    _unpack(repo, t1, task / "solution" / "files", [p for s, p in source if s != "D"])
    name = re.sub(r"[^a-z0-9]+", "-", pathlib.Path(repo).resolve().name.lower()).strip("-")
    _write(task, name or "repo", sha, request, run, [p for s, p in source if s == "D"], a)

    needles = {n for n in map(_norm, added[1]) if len(n) >= LINE}   # the answer, line by line
    if not needles:
        return end("it has no new line long enough to search the task for",
                   f"under {LINE} characters")
    tests_use, change_has = (_new_code(task / side / "files", rows)
                             for side, rows in zip(("tests", "solution"), new_rows))
    # a quoted message is cut at its numbers: those are filled in when it is printed
    quoted = {part.strip() for m in QUOTED.findall(tests_use) for part in re.split(r"\d+", m[1])}
    names = ((set(WORD.findall(QUOTED.sub("", tests_use))) & set(WORD.findall(change_has))
              | {part for part in quoted if len(part) >= 4 and part in change_has})
             - (COMMON - set(DEFINES.findall(change_has))))   # a new `round` is not the usual one
    modules = {w for line in added[0] if (m := IMPORT.match(line)) for w in WORD.findall(m[1])}
    modules |= {q[1] for line in added[0] if BRINGS_IN.search(line) for q in QUOTED.findall(line)}
    made = {pathlib.PurePosixPath(p).stem for s, p in source if s == "A"}
    names = names - (modules - made) | (modules & made)   # only a module the change made counts
    rx = re.compile("|".join(rf"(?<!\w){n}(?!\w)" if WORD.fullmatch(n) else re.escape(n)
                             for n in sorted(names, key=len, reverse=True))) if names else None
    leak, there = find(task / "environment" / "repo", needles, rx)
    if leak:
        return end("an agent could find the answer in the task", leak)
    why, detail = prove(task, tmp, a.timeout)
    if why:
        return end(why, detail)
    words = len(request.split())
    if words < WORDS:
        return end("the request is too thin to act on", f"{words} words", "needs_request")
    said = "".join(request.split())   # also when it is quoted in the middle of a sentence
    pasted = {n for n in needles if "".join(n.split()) in said}
    if 2 * len(pasted) >= len(needles):
        return end("the request holds the answer", f"{len(pasted)} of its {len(needles)} new "
                   "lines are in the request", "needs_request")
    there |= {n for n in names if any(n in longer for longer in there)}

    def given(n: str) -> bool:   # a name as a whole word: "add" is not given by "address"
        return bool(re.search(rf"(?<!\w){re.escape(n)}(?!\w)", request, re.I)
                    if WORD.fullmatch(n) else n.lower() in request.lower())
    unsaid = sorted(n for n in names - there if not given(n))
    if unsaid:
        more = f" and {len(unsaid) - 6} more" * (len(unsaid) > 6)
        return end("the hidden tests use what only the real change has and the request never gives",
                   ", ".join(unsaid[:6]) + more, "needs_request")
    return {**end("", "", "kept"), "keys": keys(task)}


def _requests(path: str) -> dict:
    out = {}
    for n, line in enumerate(files_mod.text(path).splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not (isinstance(row, dict) and isinstance(row.get("commit"), str)
                and len(row["commit"]) >= 7 and isinstance(row.get("request"), str)):
            raise ValueError(f'line {n} of {path}: each line is {{"commit": "<7 or more characters '
                             'of its id>", "request": "<what was asked for>"}')
        out[row["commit"].lower()] = row["request"]
    return out


def _open(repo: pathlib.Path, a) -> tuple:
    """``(things to say first, the changes to look at, newest first)``."""
    if not repo.is_dir() or not _git(repo, "rev-parse", "--git-dir", ok=True):
        raise ValueError(f"{repo} is not a git repository")
    if inside := _git(repo, "rev-parse", "--show-prefix", ok=True).strip():
        raise ValueError(f"{repo} is a folder inside a repository: give the top folder and "
                         f"--dir {inside.strip('/')}")
    if not _git(repo, "rev-parse", "--verify", "-q", "HEAD", ok=True):
        raise ValueError(f"{repo} has no commits yet")
    notes = []
    if _git(repo, "config", "--get-regexp", r"^(extensions\.partialclone|remote\..*\.promisor)$",
            ok=True):
        notes.append("This is a partial clone: git downloads the files it lacks from its remote "
                     "as they are read, and keeps them in the clone.")
        print(notes[0], file=sys.stderr, flush=True)   # before the first download, not after
    tree = f"HEAD:{a.dir}" if a.dir else "HEAD"
    sizes = [int(line.split()[3]) for line in _git(repo, "ls-tree", "-r", "-l", tree).splitlines()
             if line.split()[1] == "blob"]
    if sum(sizes) > TOO_BIG_MB * 1e6:
        raise ValueError(f"{repo / a.dir} holds {sum(sizes) / 1e6:.0f} MB in {len(sizes)} tracked "
                         "files, and they are copied three times for each change: over "
                         f"{TOO_BIG_MB} MB is too much. Point --dir at one package")
    if _git(repo, "rev-parse", "--is-shallow-repository").strip() == "true":
        notes.append("This clone is shallow, so its oldest change has nothing before it: "
                     "`git fetch --unshallow` brings the rest.")
    if (_git(repo, "rev-parse", "--is-bare-repository").strip() != "true"
            and _git(repo, "status", "--porcelain", "-uno", ok=True).strip()):
        notes.append("Work that is not committed is left out: tasks are made from commits only.")
    shas = _git(repo, "rev-list", "--first-parent", "-n", str(a.last), "HEAD",
                *(["--", a.dir] if a.dir else [])).split()
    return notes, shas


def can_show(n: int) -> dict:
    """What a comparison on ``n`` tasks can settle, from ``forecast`` and its usual assumptions."""
    f = forecast.look(n, base=0.9, changed=0.05)
    as_good, _, worse = f["scenarios"]
    return {"tasks": n, "assumed": {"pass_today": 0.9, "results_that_differ": 0.05},
            "holds_up_if_as_good": as_good["holds"], "points_clearly_worse": worse["points_worse"],
            "caught_if_clearly_worse": worse["worse"],
            "tasks_for_80_percent": f["cases_for_80_percent"]}


def plain(r: dict, out: str) -> str:
    rows = r["changes"]
    lines = [*r["notes"], f"Looked at {len(rows)} changes in {r['minutes']} minutes: {r['kept']} "
             f"kept, {r['need_request']} need a clearer request, {r['dropped']} dropped."]
    for title, result in ((f"Kept, in {out}:", "kept"),
                          ("Proven, but the request is not enough. Write it yourself (--requests), "
                           "never from the diff:", "needs_request")):
        mine = [x for x in rows if x["result"] == result]
        lines += [title] * bool(mine) + [f"  {x['commit'][:10]}  " + (
            f"{x['why']}: {x['detail']}" if x["why"] else x["subject"]) for x in mine]
    why = [x["why"] for x in rows if x["result"] == "dropped"]
    lines += ["Dropped (--json gives the reason for each one):"] * bool(why) + [
        f"  {why.count(w):>3}  {w}" for w in sorted(set(why), key=why.count, reverse=True)]
    if c := r.get("can_show"):
        n, more = c["tasks"], c["tasks_for_80_percent"]
        lines += [
            f"What {n} task{'s' * (n != 1)} can show (a forecast, never a verdict; that 90% pass "
            "today and 5% of results differ between two setups is assumed, not measured):",
            f"  a setup that is truly as good is shown to hold up {c['holds_up_if_as_good']:.0%} "
            "of the time",
            f"  a setup that is {c['points_clearly_worse']} points worse is caught "
            f"{c['caught_if_clearly_worse']:.0%} of the time",
            f"  about {more} tasks bring \"holds up\" to 80%" if more else
            "  no number of tasks we tried brings \"holds up\" to 80%"]
        if not more or n < more:
            lines.append("20 to 50 tasks can seldom show that a cheaper setup holds up. Expect too "
                         "close to call unless the setup breaks a lot.")
        lines += ["Running each task five times steadies each result. It does not add tasks: five "
                  "runs of one task are still one task.",
                  "Harbor was not run on these tasks. They were proven with your test command on "
                  "this machine, with your own environment and rights, not in a container.",
                  f"Look through {out} before you send it anywhere: a secret written inside an "
                  "ordinary source file is copied with it."]
        found = sorted({f"{x['commit'][:10]}/{k}" for x in rows for k in x.get("keys", ())})
        lines += [f"What looks like a key is in: {', '.join(found)} (a few "
                  "known key shapes only: no passwords, no connection strings)"] * bool(found)
        lines += [f"Next (FROM {r['image']} must hold what your tests need): the oracle should "
                  "score 1 on every task, then one run for each setup (-k N repeats each task), "
                  "then the verdict:",
                  f"  harbor run -p {out} -a oracle",
                  f"  harbor run -p {out} -a <agent> -m <model>",
                  "  margin-referee check jobs/<first> jobs/<second> --scorer reward"]
    return "\n".join(lines)


def main(a) -> int:
    def stop(*_):   # told to stop: the same way out as Ctrl-C, so the copies are removed
        raise KeyboardInterrupt
    try:
        was = signal.signal(signal.SIGTERM, stop)
    except ValueError:   # not the main thread: nothing to set
        return _main(a)
    try:
        return _main(a)
    finally:
        signal.signal(signal.SIGTERM, was)


def _main(a) -> int:
    began, rows, out = time.monotonic(), [], pathlib.Path(a.out)
    try:
        if a.last < 1 or a.timeout < 1:
            raise ValueError("--last and --timeout are 1 or more")
        if out.exists() and (not out.is_dir() or any(out.iterdir())):
            raise ValueError(f"{out} is already there and not empty: give a new folder")
        asked = _requests(a.requests) if a.requests else {}
        notes, shas = _open(pathlib.Path(a.repo), a)
        with tempfile.TemporaryDirectory(prefix="margin-tasks-") as tmp:
            for sha in shas:
                try:
                    row = _one(a.repo, sha, a, asked, pathlib.Path(tmp))
                except (ValueError, subprocess.TimeoutExpired) as exc:
                    row = {"commit": sha, "subject": "", "result": "dropped",
                           "why": "git could not read this change", "detail": str(exc)}
                if row["result"] == "kept":
                    out.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(pathlib.Path(tmp, sha[:10])), str(out / sha[:10]))
                shutil.rmtree(pathlib.Path(tmp, sha[:10]), ignore_errors=True)
                rows.append(row)
    except KeyboardInterrupt:
        print(f"tasks: stopped. The temporary copies are removed; {len(rows)} changes were done "
              f"and the tasks kept so far are in {out}")
        return 130
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        print(f"tasks: nothing was made: {exc}")
        return 2
    count = {k: sum(x["result"] == k for x in rows) for k in ("kept", "needs_request", "dropped")}
    r = {"changes": rows, "kept": count["kept"], "need_request": count["needs_request"],
         "dropped": count["dropped"], "minutes": round((time.monotonic() - began) / 60, 1),
         "notes": notes, "image": a.image, "harbor_was_run_on_these_tasks": False,
         **({"can_show": can_show(count["kept"])} if count["kept"] else {})}
    print(json.dumps(r, indent=2) if a.json else plain(r, a.out))
    return 0 if count["kept"] else 1


def add_command(sub) -> None:
    p = sub.add_parser("tasks",
        formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__,
        help="turn your own merged changes into proven Harbor tasks for a coding agent: kept only "
             "when the tests fail before the change and pass with it (free, no key, runs your "
             "tests in temporary copies)",
        epilog="exit codes: 0 at least one task kept, 1 none kept, 2 nothing was made")
    p.add_argument("repo", help="a clone of your repository; nothing in it is changed")
    p.add_argument("--test", required=True, metavar="COMMAND",
                   help='what runs named test files, for example "python -m pytest -q {files}" or '
                        '"node --test {files}". It runs in a copy, so it must test the copy, not '
                        "an installed package. Leave {files} out when your runner takes none")
    p.add_argument("--out", required=True, metavar="FOLDER", help="a new folder for the tasks")
    p.add_argument("--last", type=int, default=50, metavar="N",
                   help="how many changes to look at (default 50)")
    p.add_argument("--dir", default="", metavar="FOLDER", type=lambda d: d.strip("/"),
                   help="one package inside the repository: only it is copied, and the test "
                        "command runs in it")
    p.add_argument("--tests", metavar="GLOB",
                   help="which changed files are tests to run, when their names do not say so "
                        "(test_x.py, x_test.go, x.test.js, x.spec.ts, XTest.java are known): for "
                        "example 'test/*.js'")
    p.add_argument("--requests", metavar="FILE",
                   help='your own request for a change, as JSON lines: {"commit": "<its id>", '
                        '"request": "<what was asked for>"}. A pull request title and body go here')
    p.add_argument("--image", default="ubuntu:24.04",
                   help="the Dockerfile's FROM line: an image that holds what your test command "
                        "needs (default ubuntu:24.04)")
    p.add_argument("--timeout", type=int, default=120, metavar="SECONDS",
                   help="the limit for one run of the tests (default 120)")
    p.add_argument("--json", action="store_true", help="print the whole report as JSON")
