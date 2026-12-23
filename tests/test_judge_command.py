"""margin-referee judge: one set of outputs, two graders; did the grader alone move scores?"""
import json

from margin_referee import cli


def _file(path, fails, n=150):
    path.write_text("".join(json.dumps({"input": {"task": f"t{i}"},
                                        "scores": {"pass": 0 if i in fails else 1}}) + "\n"
                            for i in range(n)))
    return str(path)


def test_a_stricter_new_judge_is_proven_to_move_scores(tmp_path, capsys):
    old, new = _file(tmp_path / "old.jsonl", set()), _file(tmp_path / "new.jsonl", set(range(30)))
    assert cli.main(["judge", old, new, "--scorer", "pass"]) == 1
    out, err = capsys.readouterr()
    v = json.loads(out)
    assert v["moves"] and v["direction"] == "stricter" and v["disagreed"] == 30
    assert err.startswith("THE JUDGE CHANGE ALONE MOVES SCORES:")


def test_the_same_grades_are_comparable(tmp_path, capsys):
    old, new = _file(tmp_path / "old.jsonl", {1, 2}), _file(tmp_path / "new.jsonl", {1, 2})
    assert cli.main(["judge", old, new, "--scorer", "pass"]) == 0
    assert json.loads(capsys.readouterr().out)["comparable_across_graders"] is True


def test_a_case_one_grader_missed_is_not_enough_evidence(tmp_path, capsys):
    old = _file(tmp_path / "old.jsonl", set())
    new = _file(tmp_path / "new.jsonl", set(), n=149)
    assert cli.main(["judge", old, new, "--scorer", "pass"]) == 2
    v = json.loads(capsys.readouterr().out)
    assert v["unanswered"] == 1
    # which case, which grader: a team can find the row its grader skipped
    assert [c["grader"] for c in v["unanswered_cases"]] == [new]
    assert len(v["unanswered_cases"]) == 1 and v["unanswered_cases"][0]["case"]


def test_the_audit_lists_at_most_ten_unanswered_cases_and_counts_them_all():
    from margin_referee import judge
    grades = {f"c{i}": (1, 1) for i in range(150)}
    missing = [(f"m{i}", "new", "no score") for i in range(25)]
    v = judge.audit(grades, old="old", new="new", kind="scorer", unanswered=missing)
    assert v["unanswered"] == 25 and len(v["unanswered_cases"]) == judge.UNANSWERED_LISTED
    assert v["unanswered_cases"][0] == {"case": "m0", "grader": "new", "reason": "no score"}


def test_one_file_with_both_scores(tmp_path, capsys):
    p = tmp_path / "both.jsonl"
    p.write_text("".join(json.dumps({"input": {"task": f"t{i}"},
                                     "scores": {"v1": 1, "v2": 0 if i < 30 else 1}}) + "\n"
                         for i in range(150)))
    assert cli.main(["judge", str(p), "--old-scorer", "v1", "--new-scorer", "v2"]) == 1
