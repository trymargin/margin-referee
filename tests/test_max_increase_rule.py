"""The max_increase release rule: the same pass rate for far more work does not ship unnoticed."""
import json

import pytest

from margin_referee import cli, experiments, rules

RULES = {"rules": [{"type": "max_increase", "metric": "tokens", "percent": 5}]}


def _rows(n, tokens, passed=1, cost=0.01, **more):
    return [{"id": f"c{i}", "dataset_record_id": f"c{i}", "input": f"q{i}", "scores": {"ok": passed},
             "metrics": {"estimated_cost": cost, **({} if (t := tokens(i)) is None else {"tokens": t})},
             **more} for i in range(n)]


def _verdict(cand, n=200, rule=RULES, base=lambda i: 1000 + i, **kw):
    return experiments.compare(_rows(n, base), _rows(n, cand, **kw), scorer="ok",
                               rules=rules.load(rule))


def _read(v):
    return v["rules"]["results"][0]["reading"]


def test_far_more_work_blocks_a_change_whose_pass_rate_held():
    v = _verdict(lambda i: 1.5 * (1000 + i))
    assert (v["decision"], _read(v)) == ("do_not_ship", "over")
    assert "+50% tokens" in v["why"] and "5% limit" in v["why"] and "case(s)" not in v["why"]
    assert v["rules"]["vetoed_by"] == ["max_increase"] and v["quality"] != "worse"


def test_the_same_work_ships_and_so_does_less():
    for f in (1.0, 0.8):
        v = _verdict(lambda i, f=f: f * (1000 + i), cost=0.008)
        assert (v["decision"], _read(v)) == ("ship", "within"), v["why"]


def test_what_the_cases_do_not_settle_is_not_a_pass():
    v = _verdict(lambda i: (1000 + i) * (3 if i % 10 == 0 else 0.85))  # about +6%, very uneven
    assert (v["decision"], _read(v)) == ("not_enough_evidence", "unclear")
    assert "do not show whether" in v["why"]
    assert v["next"].startswith("The pass rate holds") and "more cases, then" not in v["next"]


def test_one_case_with_no_figure_leaves_the_rule_unchecked():
    v = _verdict(lambda i: None if i == 7 else 1000 + i)
    assert (v["decision"], _read(v)) == ("not_enough_evidence", "not_measured")
    r = v["rules"]["results"][0]
    assert r["not_measured"] == 1 and r["change_percent"] is None and "1 paired case" in v["why"]


def test_a_metric_nobody_records_is_never_a_pass():
    spec = [{"type": "max_increase", "metric": "tool_calls", "percent": 5}]
    assert _verdict(lambda i: 1000, rule=spec)["decision"] == "not_enough_evidence"


def test_cost_is_read_from_the_price_of_each_case():
    spec = [{"type": "max_increase", "metric": "cost", "percent": 5}]
    assert _read(_verdict(lambda i: 1000, rule=spec, cost=0.02)) == "over"
    assert _read(_verdict(lambda i: 1000, rule=spec)) == "within"


def test_a_baseline_that_used_none():
    v = _verdict(lambda i: 5, base=lambda i: 0)
    assert v["decision"] == "do_not_ship" and "the baseline used none" in v["why"]
    assert _verdict(lambda i: 0, base=lambda i: 0)["decision"].startswith("ship")


def test_few_cases_settle_nothing_and_repeats_count_once():
    r = rules.load(RULES).rules[0]
    m = {str(i): {"baseline": {"tokens": 100}, "candidate": {"tokens": 200}} for i in range(40)}
    assert rules.increase(r, list(m), m, {}, 1.645)["reading"] == "over"
    ten = {k: f"g{int(k) % 10}" for k in m}
    assert rules.increase(r, list(m), m, ten, 1.645)["reading"] == "unclear"


def test_a_failing_change_still_says_why_it_failed():
    v = _verdict(lambda i: 2000 + i, passed=0)
    assert v["decision"] == "do_not_ship" and "tokens" in v["why"] and v["quality"] == "worse"


@pytest.mark.parametrize("bad", [
    {"percent": 5}, {"metric": "", "percent": 5}, {"metric": "tokens"},
    {"metric": "tokens", "percent": -1}, {"metric": "tokens", "percent": True},
    {"metric": "tokens", "percent": "5"}, {"metric": "tokens", "percent": 5, "limit": 1}])
def test_a_rule_it_cannot_use_is_refused(bad):
    with pytest.raises(rules.RulesError):
        rules.load([{"type": "max_increase", **bad}])


def test_replay_refuses_it_before_spending(tmp_path, monkeypatch):
    (tmp_path / "r.json").write_text(json.dumps(RULES))
    (tmp_path / "c.jsonl").write_text(json.dumps({"id": "a", "input": "q", "expected": "x"}) + "\n")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="--cases-out"):
        cli.main(["replay", "c.jsonl", "--baseline", "a/b", "--candidate", "a/c", "--cap", "1",
                  "--rules", "r.json"])


def test_a_rise_only_95_percent_sure_to_be_within_the_limit_is_not_within():
    """Tokens have a long tail, so "within" asks for 99%."""
    r = rules.load(RULES).rules[0]
    m = {str(i): {"baseline": {"tokens": 1000}, "candidate": {"tokens": 1025 + (150 if i % 2 else -150)}}
         for i in range(100)}  # mean 25 under the limit, standard error 15: 1.66 of them
    assert rules.increase(r, list(m), m, {}, 1.645)["reading"] == "unclear"
    m = {k: {**v, "candidate": {"tokens": v["candidate"]["tokens"] - 15}} for k, v in m.items()}
    assert rules.increase(r, list(m), m, {}, 1.645)["reading"] == "within"


def test_the_headline_does_not_say_got_worse_when_only_the_work_grew(tmp_path, capsys):
    for name, f, ok in (("b", 1.0, 1), ("c", 1.5, 1), ("d", 1.5, 0)):
        (tmp_path / f"{name}.jsonl").write_text("\n".join(
            json.dumps(r) for r in _rows(150, lambda i, f=f: f * (1000 + i), passed=ok)))
    (tmp_path / "r.json").write_text(json.dumps(RULES))

    def check(cand):
        code = cli.main(["check", str(tmp_path / "b.jsonl"), str(tmp_path / cand), "--scorer", "ok",
                         "--rules", str(tmp_path / "r.json")])
        out = capsys.readouterr()
        return code, json.loads(out.out).get("answer"), out.err

    code, answer, err = check("c.jsonl")
    assert code == 1 and answer == "blocked by your rule" and "BLOCKED BY YOUR RULE" in err
    code, answer, err = check("d.jsonl")
    assert code == 1 and answer == "got worse" and "GOT WORSE" in err


@pytest.mark.parametrize("huge", [10**400, 1e308])
def test_a_figure_too_big_to_add_is_not_a_crash_and_not_infinity(huge):
    """Every check reads the metrics, so this must hold with no such rule too."""
    b, c = _rows(120, lambda i: 1000), _rows(120, lambda i: huge)
    assert experiments.compare(b, c, scorer="ok")["decision"].startswith("ship")
    v = experiments.compare(b, c, scorer="ok", rules=rules.load(RULES))
    assert (v["decision"], _read(v)) == ("not_enough_evidence", "not_measured")
    json.dumps(v["rules"], allow_nan=False)


@pytest.mark.parametrize("scores", [{}, {"ok": None}, {"ok": 5}, {"ok": -1}, {"ok": float("nan")}, None, ["x"]])
def test_running_one_side_more_often_is_not_more_work_and_unscored_rows_do_not_count(scores):
    b, c = _rows(120, lambda i: 1000), _rows(120, lambda i: 1000)
    extra = [{**r, "scores": scores, "metrics": {"tokens": 9000}} for r in c]
    # what an unscored run used never reaches the figure of any case
    assert experiments.metrics_of(c * 3 + extra, "ok") == experiments.metrics_of(c * 3, "ok")
    assert _read(experiments.compare(b, c * 3, scorer="ok", rules=rules.load(RULES))) == "within"
    # a case with an unscored run has no answer; the figure is read on the other 110
    v = experiments.compare(b, c * 3 + extra[:10], scorer="ok", rules=rules.load(RULES))
    assert _read(v) == "within" and v["unanswered"] == 10
    spec = rules.load([{"type": "max_increase", "metric": "cost", "percent": 5}])
    assert _read(experiments.compare(b, c * 3, scorer="ok", rules=spec)) == "within"
