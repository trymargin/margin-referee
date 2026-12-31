"""Every command, given a file that is not what it expects: a sentence, never a stack trace.

The commands and their arguments are read from the parser itself, so a new command is covered the
day it is added. Every free-text argument is tried as a file, and the test watches which bad paths a
command really opened, so a command whose files were never read fails here instead of passing.
No network: a command that got as far as a model call would raise here.
"""
import argparse
import contextlib
import io
import itertools
import json
import socket
import sys
import traceback

from margin_referee import cli

# A grader that passes everything it is given.
PASSES = (f"{sys.executable} -c \"import json, sys; "
          "[print(json.dumps({'row': i, 'passed': True})) for i, _ in enumerate(sys.stdin)]\"")
# A job that reads every case and notices nothing.
READ_ALL = (f"{sys.executable} -c \"import json, sys; "
            "print(json.dumps({'done': sum(1 for _ in sys.stdin)}))\"")
# A command line that works, by argument, where "x" for each required one does not. GOOD, TOOLS and
# the like become a real file or folder.
WORKS = {
    "check": {"baseline": "GOOD", "candidate": "GOOD", "scorer": "pass"},
    "judge": {"files": ["GOOD", "GOOD"], "scorer": "pass"},
    "replay": {"file": "GOOD"}, "fit": {"file": "GOOD"}, "audit": {"file": "GOOD"},
    "noise": {"runs": "GOOD"}, "forecast": {"cases": "GOOD"}, "trend": {"results": "GOOD"},
    "controls": {"must_pass": "GOOD", "must_fail": "GOOD"},
    "leak": {"diff": "GOOD", "cases": "GOOD"},
    "break": {"answers": "GOOD", "grader": PASSES}, "nokey": {"answers": "GOOD", "grader": "true"},
    "draft-tool-cases": {"file": "GOOD", "tools": "TOOLS"}, "facts": {"messages": "FACTS"},
    "runs": {"file": "GOOD"}, "verify": {"file": "GOOD"}, "ontology-sql": {"run_dir": "HERE"},
    "hurdle": {"root": "HERE"}, "propose": {"jobs": "MODELS"},
    "corrections": {"file": "GOOD", "out": "NEW"},
    "tasks": {"repo": "HERE", "test": "true", "out": "NEW"},
    "more": {"now": "GOOD", "trying": "GOOD", "scorer": "pass"}, "accepted": {"file": "GOOD"},
    "fields": {"truth": "FIELDS", "reader": "FIELDS", "new": "FIELDS"},
}
# What one argument needs beside it, when that differs from the line above.
WITH = {
    ("check", "traffic"): {"labels": "LABELS"},
    **{("job", x): {"name": "j", "cases": "GOOD", "run": READ_ALL}
       for x in ("cases", "accepted", "proposed")},
}
# Arguments that take a word, a name or a command, never a file.
WORDS = {
    "audit": "scorer run_suffix", "break": "grader ignore plant",
    "changes": "since", "accepted": "shop", "more": "scorer",
    "check": "also_at baseline_model baseline_provider candidate_model candidate_provider critical  candidate_scorer fail_words id_column pass_words "
             "judge_model langfuse_project scorer second_scorer",
    "controls": "scorer run_suffix", "corrections": "shop", "feedback": "about said",
    "fit": "baseline_model critical scorer run_suffix", "forecast": "scorer", "strategy": "scorer unit",
    "rework": "branch since", "hurdle": "baseline candidate", "job": "name only run", "judge": "scorer old_scorer new_scorer",
    "noise": "scorer run_suffix", "nokey": "grader", "ontology-sql": "critical",
    "replay": "baseline baseline_endpoint candidate candidate_endpoint candidate_system critical "
              "models",
    "retiring": "models", "runs": "outward", "suggest": "model", "tasks": "test tests image",
    "trend": "scorer abstain_values pass_values", "verify": "key key_url",
}
_WRITTEN = "it is written, not read; main() checks it can be before anything runs"
UNREAD = {
    ("replay", "cases_out"): _WRITTEN, ("replay", "receipt"): _WRITTEN,
    ("runs", "scores"): _WRITTEN, ("corrections", "out"): "it is made, not read; tests/test_corrections.py",
    ("hurdle", "receipt"): _WRITTEN, ("ontology-sql", "receipt"): _WRITTEN,
    ("strategy", "options"): "the file sits inside NAME=FILE@COST; tests/test_strategy.py tries every bad file there",
    ("ontology-sql", "run_dir"): "only its arms' folders are opened, and those two are tried",
    ("tasks", "out"): "it is made, not read; tests/test_tasks.py",
    ("tasks", "repo"): "git opens it, not Python; tests/test_tasks.py gives it a file, a missing "
                       "path and folders that are no repository",
    ("rework", "repo"): "git opens it, not this program; tests/test_rework.py gives it a folder that is no repository",
    ("rework", "logs"): "a folder, read after the repository is; tests/test_rework.py gives it a broken log",
}
GOOD = "".join(json.dumps({"id": f"c{i}", "input": "q", "expected": "a", "output": "a",
                           "model": "m", "pass": True}) + "\n" for i in range(3))
TOOLS = json.dumps([{"type": "function", "function": {"name": "look_up", "parameters": {
    "type": "object", "properties": {"q": {"type": "string"}}}}}])
BAD = {"empty": b"", "binary": bytes(range(256)), "not json": b"hello\nworld\n", "a number": b"7",
       "null": b"null", "a list of numbers": b"[1,2]", "lines of lists": b"[1]\n[2]\n",
       "another object": b'{"a":1}', "results that are a number": b'{"results":3}',
       "null fields": b'{"id":null,"input":null,"output":null}\n',
       "number fields": b'{"id":1,"input":2,"output":3,"expected":4,"model":5}\n'}


class _Parser(Exception):
    pass


def commands(main) -> dict:
    """The subparsers ``main`` builds, by name."""
    real = argparse.ArgumentParser.parse_args

    def stop(self, *a, **k):
        raise _Parser(self)
    argparse.ArgumentParser.parse_args = stop
    try:
        main(["x"])
    except _Parser as got:
        return next(a for a in got.args[0]._actions
                    if isinstance(a, argparse._SubParsersAction)).choices
    finally:
        argparse.ArgumentParser.parse_args = real
    raise AssertionError("main() never parsed its arguments")


def _free_text(a) -> bool:
    return bool(a.nargs != 0 and a.type is None and not a.choices)


_opened: set = set()
_watching = [False]


def _note(event: str, args: tuple) -> None:
    if _watching[0] and event in ("open", "os.listdir", "os.scandir") and args:
        _opened.add(str(args[0]))


sys.addaudithook(_note)  # Python has no way to take one off, so it only looks when told to


def _argv(cmd: str, acts: list, target, path, good: dict) -> list:
    """The working command line for ``cmd`` with ``target`` set to the bad ``path``."""
    argv, works = [cmd], {**WORKS.get(cmd, {}), **WITH.get((cmd, target.dest), {})}
    for a in acts:
        need = a.required if a.option_strings else a.nargs not in ("*", "?")
        if a is not target and a.dest not in works and not need:
            continue
        value = path if a is target else works.get(
            a.dest, next(iter(a.choices)) if a.choices else "1" if a.type else "x")
        values = value if isinstance(value, list) else [value] * (
            a.nargs if isinstance(a.nargs, int) else 1)
        if a is target and isinstance(works.get(a.dest), list):
            values = [path, *works[a.dest][1:]]
        argv += a.option_strings[:1] + [str(good.get(v, v)) for v in values]
    return argv


def _crash(main, argv: list):
    """``(function, error)`` when ``main`` raises instead of refusing."""
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            main(argv)
    except SystemExit:
        return None
    except Exception as exc:  # noqa: BLE001 - whatever it is, a person sees a trace
        return traceback.extract_tb(exc.__traceback__)[-1].name, exc
    return None


def crashes(main, folder) -> tuple[list, set, set]:
    """``(what crashed, the arguments a bad file was opened through, every text argument)``."""
    good = {"GOOD": folder / "good.jsonl", "TOOLS": folder / "tools.json",
            "FACTS": folder / "facts.jsonl", "FIELDS": folder / "fields.jsonl", "MODELS": folder / "models.jsonl",
            "LABELS": folder / "labels.jsonl", "HERE": folder, "NEW": folder / "new"}
    good["GOOD"].write_text(GOOD)
    good["TOOLS"].write_text(TOOLS)
    good["FIELDS"].write_text(json.dumps({"id": "d1", "fields": {"total": 1}}))
    good["FACTS"].write_text(json.dumps({"id": "m1", "output": "6 pm", "source": "6 pm"}))
    good["MODELS"].write_text(json.dumps(
        {"job": "j", "model": "openai/gpt-4.1", "cases": "good.jsonl", "monthly_usd": 1}))
    good["LABELS"].write_text("".join(
        json.dumps({"case": f"c{i}", "label": "a"}) + "\n" for i in range(3)))
    bad = {"missing": folder / "gone.json", "a folder": folder / "folder"}
    bad["a folder"].mkdir()
    for i, (name, data) in enumerate(BAD.items()):
        bad[name] = folder / f"bad{i}.json"
        bad[name].write_bytes(data)
    out: dict = {}
    read, every = set(), set()
    for cmd, sub in commands(main).items():
        acts = [a for a in sub._actions if a.nargs != 0 and a.dest != "help"]
        texts = [a for a in acts if _free_text(a)]
        every |= {(cmd, a.dest) for a in texts}
        files = [a for a in texts if a.dest not in WORDS.get(cmd, "").split()]
        for target, (name, path) in itertools.product(files, bad.items()):
            _opened.clear()
            _watching[0] = True
            got = _crash(main, _argv(cmd, acts, target, path, good))
            _watching[0] = False
            if any(p == str(path) or p.startswith(f"{path}/") for p in _opened):
                read.add((cmd, target.dest))
            if got:
                out.setdefault((cmd, got[0], type(got[1])),
                               f"{cmd}: {target.dest} is {name}: {got[1]}")
    return list(out.values()), read, every


def test_no_command_shows_a_stack_trace_for_a_file_it_cannot_use(tmp_path, monkeypatch):
    def offline(*a, **k):
        raise OSError("no network in this test")
    monkeypatch.setattr(socket.socket, "connect", offline)
    monkeypatch.setattr(socket, "getaddrinfo", offline)
    monkeypatch.setattr(socket, "create_connection", offline)
    monkeypatch.chdir(tmp_path)
    got, read, every = crashes(cli.main, tmp_path)
    words = {(cmd, d) for cmd, names in WORDS.items() for d in names.split()}
    silent = every - read - words - UNREAD.keys()
    assert not silent, (
        "no bad file was ever opened through these, so nothing about them was tested. Give what "
        "they need in WORKS or WITH, or list them in WORDS, or in UNREAD with a reason: "
        f"{sorted(silent)}")
    assert not (words | UNREAD.keys()) - every, "WORDS or UNREAD names an argument that is gone"
    assert not got, ("say what is wrong with the file and exit 2 (3 for a verdict command), where "
                     "it is read:\n  " + "\n  ".join(got))


def _main(read):
    def main(argv):
        ap = argparse.ArgumentParser()
        ap.add_subparsers(dest="cmd", required=True).add_parser("read").add_argument("file")
        return read(ap.parse_args(argv).file)
    return main


def test_the_walk_sees_a_crash_and_is_quiet_on_a_refusal(tmp_path):
    def careless(path):
        with open(path) as fh:
            return json.load(fh)["results"]["n"]

    def careful(path):
        try:
            careless(path)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise SystemExit(f"cannot read {path}: {exc}")

    def run(read, name):
        (tmp_path / name).mkdir()
        got, opened, every = crashes(_main(read), tmp_path / name)
        assert every == {("read", "file")}
        return got, bool(opened)
    got, opened = run(careless, "careless")
    assert opened and any("results that are a number" in x or "a folder" in x for x in got)
    assert run(careful, "careful") == ([], True)
    assert run(lambda path: 0, "never looks") == ([], False)
