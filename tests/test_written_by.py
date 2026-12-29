"""`check` recognises a results file by its own shape (2026-12-29: two promptfoo files without
--source answered "no case ran on both models")."""
import json
import zipfile

import pytest

from margin_referee import cli, experiments


def promptfoo(bad=0, provider="alpha"):
    return {"results": {"results": [
        {"testIdx": i, "promptIdx": 0, "vars": {"q": f"q{i}"}, "success": i >= bad, "score": int(i >= bad),
         "provider": {"id": provider}, "response": {"output": "x"}, "testCase": {"vars": {"q": f"q{i}"}}}
        for i in range(120)]}}


def inspect_log(bad=0):
    return {"version": 2, "status": "success", "eval": {"task": "t", "model": "m"}, "samples": [
        {"id": i, "epoch": 1, "input": f"q{i}", "target": "x", "scores": {"match": {"value": "I" if i < bad else "C"}}}
        for i in range(120)]}


def write(tmp_path, a, b):
    out = []
    for name, doc in (("a", a), ("b", b)):
        out.append(str(tmp_path / f"{name}.json"))
        (tmp_path / f"{name}.json").write_text(json.dumps(doc))
    return out


@pytest.mark.parametrize("make, flags, source", [
    (promptfoo, [], "promptfoo"), (inspect_log, ["--scorer", "match"], "inspect")])
def test_a_file_that_says_what_it_is_needs_no_source(tmp_path, capsys, make, flags, source):
    files = write(tmp_path, make(), make(47))
    assert cli.main(["check", *files, *flags, "--json"]) == 1
    bare = capsys.readouterr()
    assert f"--source {source}" in bare.err
    assert cli.main(["check", *files, *flags, "--source", source, "--json"]) == 1
    asked = json.loads(capsys.readouterr().out)
    assert {k: v for k, v in json.loads(bare.out).items()} == asked


def test_promptfoo_with_a_scorer_is_told_to_drop_it(tmp_path):
    with pytest.raises(SystemExit, match="drop --scorer"):
        cli.main(["check", *write(tmp_path, promptfoo(), promptfoo()), "--scorer", "pass"])


def test_only_shapes_no_other_reader_shares_are_named(tmp_path):
    def of(doc):
        (tmp_path / "x.json").write_text(doc if isinstance(doc, str) else json.dumps(doc))
        return experiments.written_by(str(tmp_path / "x.json"))
    assert of(promptfoo()) == "promptfoo" and of(inspect_log()) == "inspect"
    assert of({"testCases": [{"name": "t"}]}) == of({"testRunData": {"testCases": []}}) == "deepeval"
    for other in ([{"id": 1}], {"events": []}, {"id": 1, "scores": {}}, {"results": []}, {}, "", '{"a":1}\n{"a":2}', "a,b\n1,2"):
        assert of(other) == "", other
    assert [experiments.written_by(p) for p in (None, "bt:1", str(tmp_path / "gone.json"))] == ["", "", ""]


def test_an_inspect_archive_and_a_harbor_job_are_named(tmp_path):
    with zipfile.ZipFile(tmp_path / "log.eval", "w") as z:
        z.writestr("header.json", "{}")
    assert experiments.written_by(str(tmp_path / "log.eval")) == "inspect"
    with zipfile.ZipFile(tmp_path / "sheet.xlsx", "w") as z:
        z.writestr("xl/workbook.xml", "")
    assert experiments.written_by(str(tmp_path / "sheet.xlsx")) == ""
    (tmp_path / "job" / "trial").mkdir(parents=True)
    assert experiments.written_by(str(tmp_path / "job")) == ""
    (tmp_path / "job" / "trial" / "result.json").write_text("{}")
    assert experiments.written_by(str(tmp_path / "job")) == "harbor"


def test_a_pipe_is_left_for_the_reader(tmp_path, capsys):
    import os
    import threading
    rows = [json.dumps({"id": f"c{i}", "scores": {"ok": 1}}) for i in range(120)]
    (tmp_path / "b.jsonl").write_text("\n".join(rows))
    os.mkfifo(tmp_path / "pipe")
    t = threading.Thread(target=(tmp_path / "pipe").write_text, args=("\n".join(rows),), daemon=True)
    t.start()
    assert cli.main(["check", str(tmp_path / "pipe"), str(tmp_path / "b.jsonl"), "--scorer", "ok", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["cases"] == 120


def test_two_different_tools_are_not_guessed(tmp_path, capsys):
    cli.main(["check", *write(tmp_path, promptfoo(), inspect_log()), "--scorer", "match"])
    assert "Reading both" not in capsys.readouterr().err
