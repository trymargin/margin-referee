"""The clause gap: a buyer's clause names concerns; which of them no case or segment label
mentions. A keyword match on labels only, never a claim that the cases cover anything."""
import json

from margin_referee import cases, checkup, cli


def test_tags_are_read_from_the_row_or_its_metadata():
    rows = [{"id": "a", "input": "q", "expected": "y", "tags": ["PII", " refunds "]},
            {"id": "b", "input": "q2", "expected": "y", "metadata": {"tags": "safety, x"}},
            {"id": "c", "input": "q3", "expected": "y", "tags": 7.5}]
    got = cases.parse("\n".join(json.dumps(r) for r in rows)).cases
    assert [c.tags for c in got] == [("PII", "refunds"), ("safety", "x"), ()]
    assert checkup.label_words(got) == ["a", "b", "c", "pii", "refunds", "safety", "x"]


def test_a_concern_counts_as_labelled_only_at_a_word_start():
    clause = "The supplier re-tests for bias and for prompt injection."
    # "unbiased" holds "bias" but not at a word start, so it is no label of bias
    gap = checkup.clause_gap(clause, ["unbiased", "prompt", "injection"], "labels")
    assert gap["named"] == ["bias and fairness", "prompt injection"]
    assert gap["unlabelled"] == ["bias and fairness"] and gap["labelled"] == ["prompt injection"]
    assert gap["kind"] == "observation" and (gap["count"], gap["n"]) == (1, 2)
    assert checkup.clause_gap("", [], "labels")["kind"] == "not_measured"


def test_fit_adds_the_clause_line_only_when_asked(tmp_path, capsys):
    f = tmp_path / "cases.jsonl"
    f.write_text("\n".join(json.dumps({"id": f"refund-{i}", "input": f"q{i}", "expected": "y",
                                       "segment": "privacy"}) for i in range(3)))
    c = tmp_path / "clause.txt"
    c.write_text("Re-test for safety and privacy before any model change.")
    cli.main(["fit", str(f)])
    assert "clause gap" not in capsys.readouterr().out
    cli.main(["fit", str(f), "--clause", str(c)])
    line = [x for x in json.loads(capsys.readouterr().out)["lines"] if x["line"] == "clause gap"]
    assert line[0]["unlabelled"] == ["safety"] and line[0]["labelled"] == ["privacy"]
    assert "the 3 cases' ids, segments, groups and tags" in line[0]["says"]
