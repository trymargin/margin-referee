"""Results saved on Windows are read like any other (2026-12-29: PowerShell's `>` writes UTF-16 or a
byte-order mark, and both were refused as unreadable)."""
import json
import pathlib
import re

import pytest

from margin_referee import cli, files

WAYS = {"utf-8": "utf-8", "a mark": "utf-8-sig", "utf-16": "utf-16", "utf-16 big": "utf-16-be"}


def save(path, text, way):
    data = text.replace("\n", "\r\n").encode(WAYS[way])
    path.write_bytes(b"\xfe\xff" + data if way == "utf-16 big" else data)
    return str(path)


def rows(bad=0):
    return "\n".join(json.dumps({"id": f"c{i}", "input": f"où {i} 😀", "output": "x", "scores": {"ok": int(i >= bad)}},
                                ensure_ascii=False) for i in range(120))


def promptfoo(bad=0):
    return json.dumps({"results": {"results": [
        {"testIdx": i, "promptIdx": 0, "vars": {"q": f"où {i}"}, "success": i >= bad, "score": int(i >= bad),
         "provider": {"id": "alpha"}, "response": {"output": "x"}, "testCase": {"vars": {"q": f"où {i}"}}}
        for i in range(120)]}}, indent=1, ensure_ascii=False)


@pytest.mark.parametrize("way", WAYS)
def test_every_way_gives_the_same_verdict(tmp_path, capsys, way):
    plain = (tmp_path / "plain"), (tmp_path / "other")
    for d in plain:
        d.mkdir()
    for make, name, flags in ((rows, "r.jsonl", ["--scorer", "ok"]), (promptfoo, "p.json", [])):
        said = []
        for d, w in ((plain[0], "utf-8"), (plain[1], way)):
            a, b = save(d / f"a-{name}", make(), w), save(d / f"b-{name}", make(47), "utf-8")
            assert cli.main(["check", a, b, *flags, "--json"]) == 1
            v = json.loads(capsys.readouterr().out)
            said.append({k: v[k] for k in ("decision", "cases", "lost", "worse_cases", "questions")})
        assert said[0] == said[1]


@pytest.mark.parametrize("way", WAYS)
def test_noise_and_fit_read_them_too(tmp_path, capsys, way):
    a, b = save(tmp_path / "a.json", promptfoo(), way), save(tmp_path / "b.json", promptfoo(3), way)
    assert cli.main(["noise", a, b]) == 0
    cases = save(tmp_path / "cases.jsonl", '{"id": "où", "input": "q", "expected": "x"}\n' * 3, way)
    cli.main(["fit", cases])
    assert "not one" not in capsys.readouterr().err


def test_a_command_that_cannot_use_the_file_says_what_it_is(tmp_path, capsys):
    f = save(tmp_path / "p.json", promptfoo(), "utf-8")
    for argv in (["judge", f, f, "--scorer", "ok"], ["check", f, f, "--scorer", "ok", "--source", "braintrust"]):
        try:
            code = cli.main(argv)
        except SystemExit as exc:
            code = exc.code
        out = capsys.readouterr()
        assert code in (2, 3) and "holds promptfoo results" in out.err + str(code)
        assert "0 cases" not in out.err and "no case ran" not in out.err


def test_one_document_over_many_lines_is_not_read_as_rows():
    """promptfoo indents its results, and `noise` read each line as a row (every version to 0.1.80)."""
    from margin_referee import replay
    assert replay.only_side(promptfoo()) == promptfoo()
    two = '{"id": 1, "side": "baseline"}\n{"id": 1, "side": "candidate"}'
    assert replay.only_side(two, "candidate") == '{"id": 1, "side": "candidate"}\n'
    assert replay.only_side(two.splitlines()[0]) == two.splitlines()[0] + "\n"


def test_the_text_is_the_text(tmp_path):
    for way in WAYS:
        assert files.text(save(tmp_path / "f", "é\nb", way)) == "é\nb"


#: Reads that are not a file somebody gave us, each with why. Anything else goes through files.text.
OWN = {
    ("cli.py", "out.read_text()"): "the draft just written",
    ("cli.py", "'SKILL'}.md"): "ships in the package",
    ("cli.py", "f.read_text("): "ships in the package",
    ("changes.py", "LIST.read_text("): "ships in the package",
    ("corrections.py", "p.read_text("): "its own ledger",
    ("feedback.py", "path.read_text("): "its own log",
    ("forecast.py", "path.read_text("): "its own log",
    ("propose.py", "memory.read_text("): "its own memory",
    ("replay.py", "ledger.read_text("): "its own ledger",
    ("experiments.py", 'open(path, "rb")'): "a peek at the first bytes, then files.text",
    ("trajectory.py", "open(sys.argv[1]"): "an example in the docs",
}


def test_every_read_of_a_given_file_goes_through_the_one_reader():
    here = pathlib.Path(files.__file__).parent
    reads = re.compile(r"\.read_text\(|(?<![.\w])open\((?!.*[\"'](?:w|a|x|xb|wb)[\"'])")
    bare = [f"{p.name}:{n}: {line.strip()}" for p in sorted(here.glob("*.py")) if p.name != "files.py"
            for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
            if reads.search(line) and not any(p.name == f and part in line for f, part in OWN)]
    assert bare == []


@pytest.mark.parametrize("way", WAYS)
def test_corrections_trend_and_start_read_them_too(tmp_path, way):
    from margin_referee import start, trend
    day = save(tmp_path / "d.csv", "day,pass\n2026-12-01,1\n2026-12-01,0\n", way)
    plain = save(tmp_path / "e.csv", "day,pass\n2026-12-01,1\n2026-12-01,0\n", "utf-8")
    assert trend.read(day) == trend.read(plain) == {"2026-12-01": [1, 2]}
    save(tmp_path / "results.jsonl", rows(), way)
    assert "results.jsonl" in json.dumps(start.look(tmp_path), default=str)
