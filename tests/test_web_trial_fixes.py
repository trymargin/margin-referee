"""What an agent met when it came to the product from the website alone (2026-12-26)."""
import json

from margin_referee import cli


def test_a_plain_segment_on_the_row_is_read(tmp_path, capsys):
    """It was ignored without a word, and the answer went from "got worse in allergy" to "too close to call"."""
    for name, lost in (("a", 0), ("b", 10)):
        rows = [{"id": f"{k}{i}", "input": f"{k} {i}", "segment": k, "scores": {"ok": int(not (k == "allergy" and i < lost))}}
                for k in ("allergy", "timing") for i in range(60)]
        (tmp_path / f"{name}.jsonl").write_text("\n".join(map(json.dumps, rows)))
    assert cli.main(["check", str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl"), "--scorer", "ok"]) == 1
    out, err = capsys.readouterr()
    assert {s["segment"] for s in json.loads(out)["segments"]} == {"allergy", "timing"} and "allergy" in err


def test_a_plain_group_on_the_row_never_turns_got_worse_into_too_close(tmp_path):
    for name, lost in (("a", 0), ("b", 30)):
        rows = [{"id": f"c{i}", "input": f"q{i}", "group": "x", "scores": {"ok": int(i >= lost)}} for i in range(150)]
        (tmp_path / f"{name}.jsonl").write_text("\n".join(map(json.dumps, rows)))
    assert cli.main(["check", str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl"), "--scorer", "ok"]) == 1


def test_a_file_in_another_shape_is_not_called_too_few_cases(tmp_path, capsys):
    f = tmp_path / "cases.jsonl"
    f.write_text("\n".join(json.dumps({"id": f"c{i}", "question": "q", "must_say": "a"}) for i in range(120)))
    assert cli.main(["fit", str(f)]) == 2
    err = capsys.readouterr().err
    assert "none of the 120 rows can be read as a case" in err and '"input"' in err and "0 cases" not in err
