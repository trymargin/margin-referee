import json

from margin_referee import cli, trend


def _write(tmp_path, days):
    p = tmp_path / "scores.jsonl"
    with open(p, "w") as fh:
        for d, (ok, n) in days.items():
            for i in range(n):
                fh.write(json.dumps({"date": d + "T10:00:00Z", "pass": i < ok}) + "\n")
    return str(p)


BASE = {f"2026-11-{d:02d}": (47, 50) for d in range(1, 21)}  # 94% for 20 days


def test_a_typical_bad_day_is_noise(tmp_path):
    days = dict(BASE, **{"2026-11-21": (45, 50)})  # 5 failures where ~3 are usual
    assert cli.main(["trend", _write(tmp_path, days)]) == 0


def test_a_real_drop_is_a_regression(tmp_path):
    days = dict(BASE, **{"2026-11-21": (35, 50)})  # 15 failures
    path = _write(tmp_path, days)
    assert cli.main(["trend", path]) == 1
    r = trend.report(trend.read(path))
    assert r["days_out_of_band"][0]["day"] == "2026-11-21"


def test_one_failure_after_a_clean_baseline_is_not_a_regression(tmp_path):
    days = {f"2026-11-{d:02d}": (20, 20) for d in range(1, 11)}
    days["2026-11-11"] = (19, 20)
    assert cli.main(["trend", _write(tmp_path, days)]) == 0


def test_one_day_has_no_baseline(tmp_path):
    assert cli.main(["trend", _write(tmp_path, {"2026-11-01": (9, 10)})]) == 2


def test_the_binomial_tail_is_exact():
    assert abs(trend.tail_at_least(1, 2, 0.5) - 0.75) < 1e-12
    assert trend.tail_at_least(0, 5, 0.1) == 1.0


def test_langfuse_trace_evaluations_categorical(tmp_path):
    rows = []
    for d in range(1, 15):
        for i in range(40):
            rows.append({"name": "outcome", "dataType": "CATEGORICAL",
                         "stringValue": "answered" if i < 38 else "escalated",
                         "timestamp": f"2026-11-{d:02d}T09:00:00.000Z",
                         "subject": {"kind": "trace", "id": f"t{d}-{i}"}})
    for i in range(40):  # the last day: 14 of 40 refused
        rows.append({"name": "outcome", "dataType": "CATEGORICAL",
                     "stringValue": "answered" if i < 26 else "refused",
                     "timestamp": "2026-11-15T09:00:00.000Z"})
    rows.append({"name": "helpfulness", "dataType": "NUMERIC", "value": 0.1,
                 "timestamp": "2026-11-15T09:00:00.000Z"})
    p = tmp_path / "scores.json"
    p.write_text(json.dumps({"data": rows}))
    argv = ["trend", str(p), "--source", "langfuse", "--scorer", "outcome"]
    assert cli.main(argv) == 2  # categorical without --pass-values is refused, not guessed
    assert cli.main(argv + ["--pass-values", "answered,escalated"]) == 1


def test_langfuse_numeric_scores_use_the_threshold(tmp_path):
    rows = [{"name": "judge", "dataType": "NUMERIC", "value": 0.9 if i % 10 else 0.2,
             "timestamp": f"2026-11-{d:02d}T00:00:00Z"} for d in range(1, 8) for i in range(30)]
    p = tmp_path / "scores.json"
    p.write_text(json.dumps(rows))
    assert cli.main(["trend", str(p), "--source", "langfuse", "--threshold", "0.5"]) == 0


def test_abstentions_scored_as_passes_hide_a_regression(tmp_path):
    # A scorer that gives "insufficient_evidence" a passing grade (Warp's test-quality rubric
    # does, so those runs skip self-improvement). On the last day the graded runs fall from
    # 90% to 70%, but a flood of ungradable runs props the pass rate up.
    rows = []
    for d in range(1, 21):
        rows += [{"date": f"2026-11-{d:02d}", "label": "well_tested" if i < 36 else "missing"}
                 for i in range(40)]
        rows += [{"date": f"2026-11-{d:02d}", "label": "insufficient_evidence"}] * 20
    rows += [{"date": "2026-11-21", "label": "well_tested" if i < 28 else "missing"}
             for i in range(40)]
    rows += [{"date": "2026-11-21", "label": "insufficient_evidence"}] * 120
    p = tmp_path / "scored.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    as_pass = ["trend", str(p), "--pass-values", "well_tested,insufficient_evidence"]
    assert cli.main(as_pass) == 0  # read the way the rubric scores it: looks like noise
    left_out = ["trend", str(p), "--pass-values", "well_tested",
                "--abstain-values", "insufficient_evidence"]
    assert cli.main(left_out) == 1
    r = trend.report(trend.read(str(p), pass_values={"well_tested"},
                                abstain_values={"insufficient_evidence"}))
    assert r["abstained"] == 20 * 20 + 120
    assert r["recent"]["runs"] == 40 and r["baseline"]["runs"] == 800


def test_a_label_without_pass_values_is_refused(tmp_path):
    p = tmp_path / "scored.jsonl"
    p.write_text(json.dumps({"date": "2026-11-01", "label": "well_tested"}))
    assert cli.main(["trend", str(p)]) == 2


def test_a_trailing_comma_names_no_empty_label(tmp_path):
    p = tmp_path / "scored.csv"
    p.write_text("date,pass,label\n2026-11-01,true,\n2026-11-01,,insufficient_evidence\n"
                 "2026-11-02,true,\n")
    assert cli._labels("insufficient_evidence, ") == {"insufficient_evidence"}
    r = trend.read(str(p), abstain_values=cli._labels("insufficient_evidence,"))
    assert r.abstained == 1 and r["2026-11-01"] == [1, 1]


def test_a_categorical_label_without_pass_values_is_not_called_not_enough_data(tmp_path, capsys):
    p = tmp_path / "s.jsonl"
    p.write_text(json.dumps({"date": "2026-11-01T10:00:00Z", "label": "good"}) + "\n")
    assert cli.main(["trend", str(p)]) == 2
    out = capsys.readouterr().out
    assert "categorical" in out and "not enough data" not in out
