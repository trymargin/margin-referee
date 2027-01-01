"""A case tried more than once: the strict result (every try passed) cannot fall below one failed
try, so every try is held to the bar too, and the stricter answer stands (2026-12-31)."""
import json

import pytest

from margin_referee import cli, experiments, flags, hurdle, labels, receipt, rules, said, short
from margin_referee import decide as decide_mod
from margin_referee import langfuse_experiment as lf
from margin_referee.decide import Evidence, apply_judge, decide


def tries(fails, k=10):
    return [0.0] * fails + [1.0] * (k - fails)


def ev(n, before, after, **kw):
    """``before(i)`` and ``after(i)``: how many of case ``i``'s ten tries fail, not always the
    first ones (a run in which every case fails reads as drift between runs)."""
    def at(i, fails):
        got = tries(fails)
        return got[i // 2 % 10:] + got[:i // 2 % 10]
    t = {f"c{i:03}": {"baseline": at(i, before(i)), "candidate": at(i, after(i))}
         for i in range(n)}
    pairs = [(c, min(x["baseline"]), min(x["candidate"])) for c, x in t.items()]
    return Evidence(pairs=pairs, **{"tries": t, **kw})


def half(i):
    return i % 2


def whole(e):
    """The same cases with the tries forgotten: what the answer rested on before."""
    return decide(Evidence(pairs=e.pairs, **({"seg_of": e.seg_of} if e.seg_of else {})))


@pytest.mark.parametrize("carried", ["tries", "runs"])
def test_a_case_that_already_failed_one_try_can_still_get_worse(carried):
    e = ev(240, half, lambda i: 9 * half(i))
    assert whole(e)["decision"] == "ship"
    if carried == "runs":  # a replay carries its tries here
        e = Evidence(pairs=e.pairs, runs=e.tries)
    v = decide(e)
    assert v["decision"] == "do_not_ship" and v["quality"] == "worse"
    assert v["every_try"] == {"baseline_pass_rate": 0.95, "candidate_pass_rate": 0.55, "fell": 120,
                              "rose": 0, "without_an_answer": 0, "decided": True}
    assert v["why"].startswith("counting every try") and len(v["worse_cases"]) == 10
    # nothing beside the answer speaks for the other reading
    assert (v["lost"], v["baseline_passed"], v["candidate_passed"]) == (120, 120, 120)
    assert v["plan"]["cases_to_hold"] is None and "enough to show" not in v["plan"]["summary"]
    assert v["repeats"] == 10 and "one run per case" not in v["plan"].get("repeats_note", "")


def test_a_smaller_fall_is_too_close_and_says_what_to_do():
    v = decide(ev(240, half, lambda i: half(i) * (1 + 2 * (i % 8 == 1))))
    assert v["decision"] == "not_enough_evidence" and v["every_try"]["decided"]
    assert v["next"].startswith("Read the cases that pass less often now")
    assert v["settle"]["cases_to_hold"] is None and len(v["worse_cases"]) == 10


def test_a_gain_over_every_try_never_clears_what_whole_cases_refuse():
    e = ev(120, lambda i: 9 * (i % 2), lambda i: i % 2 or i % 4 == 0)
    v = decide(e)
    assert whole(e)["decision"] != "ship" and v["decision"] == whole(e)["decision"]
    assert v["every_try"]["rose"] == 60 and not v["every_try"]["decided"]


def test_one_try_a_case_reads_exactly_as_before():
    pairs = [(f"c{i}", 1.0, float(i > 2)) for i in range(150)]
    one = {c: {"baseline": [b], "candidate": [x]} for c, b, x in pairs}
    assert decide(Evidence(pairs=pairs, tries=one)) == decide(Evidence(pairs=pairs))


def test_a_judge_nobody_measured_does_not_hide_which_reading_is_stricter():
    """Whole cases say ship, held back only until the judge is measured. Kept, that reading would be
    lifted to "holds up" by the judge's numbers later, past the try-by-try one."""
    e = ev(240, half, lambda i: half(i) * (1 + 2 * (i % 8 == 1)), scored_by="model_judge")
    v = decide(e)
    assert v["decision"] == "not_enough_evidence" and v["every_try"]["decided"]
    assert flags.can_say(v) == "not_enough_evidence"
    assert flags.can_say(decide(Evidence(pairs=e.pairs, scored_by="model_judge"))) == "ship"


def segment(fails, **kw):
    """2,000 cases; 200 of them are "pay", 40 of those failed one try before and ``fails`` now."""
    return ev(2000, lambda i: i < 40, lambda i: fails * (i < 40),
              seg_of={f"c{i:03}": "pay" if i < 200 else "rest" for i in range(2000)}, **kw)


def test_a_segment_that_falls_try_by_try_is_named_in_its_own_words(capsys):
    v = decide(segment(4))
    pay = v["segments"][0]
    assert v["decision"] == "do_not_ship" and pay["worse"] and not pay["holds"]
    assert "pay (40 pass less often, 0 more often of 200)" in v["why"]
    assert v["every_try"]["decided"] and "c001" in v["worse_cases"]
    told = short.plain({**v, "answer": "got worse"})
    assert "pay: 40 of 200 cases pass less often now." in told and "Luck" not in told
    assert "passed before and fail now" not in told
    assert "pay 40 pass less often, 0 more often of 200 (PROVEN WORSE)" in said.segments_line(v)


def test_a_critical_segment_with_enough_cases_is_not_told_it_needs_fewer():
    e = segment(3, critical=("pay",))
    e.tries.update({c: {**t, "candidate": t["baseline"]} for c, t in e.tries.items()
                    if 16 <= int(c[1:]) < 40})
    v = decide(e)
    assert v["quality"] == "unproven_in_critical_segment" and "needs about" not in v["why"]
    assert v["next"].startswith("Add cases to pay, then run it again")
    assert "split_route" not in v


@pytest.mark.parametrize("now, stops", [(9, True), (6, True), (4, False), (1, False)])
def test_a_critical_or_must_pass_case_may_not_go_from_mostly_right_to_mostly_wrong(now, stops):
    def one(**kw):
        return decide(ev(240, lambda i: i == 0, lambda i: now * (i == 0), **kw))
    must = rules.load({"rules": [{"type": "must_pass", "cases": ["c000"]}]})
    for v in (one(critical_cases=("c000",)), one(rules=must)):
        assert (v["decision"] == "do_not_ship") is stops, v["why"]
    assert one(critical_cases=("c000",))["critical_cases"]["newly_failed"] == int(stops)


def test_flagged_tries_are_counted_as_failed_too():
    e = ev(240, half, half)
    hit = [(f"c{i:03}", "candidate") for i in range(1, 80, 2)]
    v = flags.decide_three_ways(e, hit, [c for c, _, _ in e.pairs])
    # whole cases cannot fall: every flagged one had already failed a try
    assert v["flagged"]["counted_as_failed"] == "do_not_ship" and v["decision"] != "ship"


def rows(name, n, fails):
    return [{"experimentName": name, "level": "DEFAULT", "input": {"q": f"t{i}"},
             "expectedOutput": "e", "output": f"o{r}",
             "scores": [{"name": "ok", "dataType": "BOOLEAN", "value": r >= fails(i)}]}
            for i in range(n) for r in range(10)]


def events(n, fails):
    return [{"id": f"r{i}-{r}", "input": {"q": f"t{i}"}, "expected": "e", "output": f"o{r}",
             "scores": {"ok": float(r >= fails(i))}} for i in range(n) for r in range(10)]


def test_every_source_carries_its_tries():
    worse = (half, lambda i: 9 * half(i))
    got = [lf.compare(*(rows(x, 240, f) for x, f in zip("ab", worse)), scorer="ok"),
           experiments.compare(*(events(240, f) for f in worse), scorer="ok")]
    for v in got:
        assert v["decision"] == "do_not_ship" and v["every_try"]["fell"] == 120


def test_a_try_with_no_answer_counts_for_neither_and_is_said():
    b, _ = experiments.combine({"c": [(1.0, None), ("cut off", None), (0.0, None)]})
    assert b == {"c": (0.0, None)} and b.tries == {"c": [1.0, "cut off", 0.0]}
    both = {"baseline": b.tries["c"], "candidate": [0.0, "x", 0.0]}
    v = decide(Evidence(pairs=[("c", 0.0, 0.0)], tries={"c": both}))
    assert v["every_try"]["baseline_pass_rate"] == 0.5 and v["repeats"] == 2
    assert v["every_try"]["without_an_answer"] == 2
    got, unscored = experiments.cases([{"id": "a", "input": "q", "scores": {"ok": 0.0}},
                                       {"id": "b", "input": "q", "scores": {}}], "ok", 1.0)
    assert unscored == 1 and list(got.tries.values()) == [[0.0, "no usable score"]]


def outage(fails, blanks):
    return tries(fails, 10 - blanks) + ["errored"] * blanks


def test_tries_lost_to_an_outage_never_read_as_worse():
    """One real failure before and after; the other nine tries of the second run never answered."""
    t = {f"c{i:03}": {"baseline": tries(1), "candidate": outage(1, 9)} for i in range(240)}
    pairs = [(c, 0.0, 0.0) for c in t]
    v = decide(Evidence(pairs=pairs, tries=t, critical_cases=("c000",)))
    assert v["decision"] == "not_enough_evidence" and v["critical_cases"]["newly_failed"] == 0
    assert "2160 tries had no answer" in v["why"] and v["next"].startswith("Run the tries")
    # ... and a fall that is there whatever they said is still proven
    t = {c: {**x, "candidate": tries(7, 9) + ["errored"]} for c, x in t.items()}
    assert decide(Evidence(pairs=pairs, tries=t))["decision"] == "do_not_ship"


@pytest.mark.parametrize("fails, blanks", [(4, 6), (1, 9), (5, 5)])
def test_a_critical_case_that_mostly_went_silent_does_not_ship(fails, blanks):
    t = {f"c{i:03}": {"baseline": tries(i == 0), "candidate": tries(0)} for i in range(240)}
    t["c000"]["candidate"] = outage(fails, blanks)
    pairs = [(c, min(x["baseline"]), float(c != "c000")) for c, x in t.items()]
    must = rules.load({"rules": [{"type": "must_pass", "cases": ["c000"]}]})
    for kw in ({"critical_cases": ("c000",)}, {"rules": must}):
        v = decide(Evidence(pairs=pairs, tries=t, **kw))
        assert v["decision"] == "not_enough_evidence" and "had no answer" in v["why"]


def test_when_both_readings_say_worse_the_larger_fall_speaks():
    """One critical case lost outright, and 300 cases that went from 9 of 10 to 1 of 10."""
    v = decide(ev(1500, lambda i: 0 < i <= 300, lambda i: 10 if i == 0 else 9 * (i <= 300),
                  critical_cases=("c000",)))
    assert v["decision"] == "do_not_ship" and v["quality"] == "worse" and v["every_try"]["decided"]
    assert v["critical_cases"]["newly_failed"] == 1 and v["plan"]["cases_to_hold"] is None


def test_it_never_says_it_holds_overall_when_the_rates_do_not():
    seg = {f"c{i:03}": "pay" if i >= 210 else "rest" for i in range(240)}
    v = decide(ev(240, lambda i: i < 30, lambda i: 4 * (i < 30), seg_of=seg, critical=("pay",)))
    assert v["decision"] == "not_enough_evidence" and "holds overall" not in v["why"]
    assert v["settle"]["cases_to_hold"] is None


def test_a_fall_that_is_held_back_is_proven_nowhere():
    t = {f"c{i:03}": {"baseline": [0.0, 1.0, 1.0] + ["errored"] * 7, "candidate": tries(5)}
         for i in range(400)}
    v = decide(Evidence(pairs=[(c, 0.0, 0.0) for c in t], tries=t,
                        seg_of={c: "a" if i % 2 else "b" for i, c in enumerate(t)}))
    assert v["decision"] == "not_enough_evidence" and not any(s["worse"] for s in v["segments"])
    assert "PROVEN WORSE" not in said.segments_line(v)
    assert "real mistake" not in short.plain({**v, "answer": "too close to call"})


def test_with_labels_each_row_speaks_for_its_own_reading():
    e = ev(1000, lambda i: i < 20, lambda i: 9 * (i < 20),
           seg_of={f"c{i:03}": "a" if i % 2 else "b" for i in range(1000)})
    v = labels.both_ways(e, {f"c{i:03}": "x" if i < 40 else "y" for i in range(1000)}, decide)
    line = said.segments_line(v)
    assert "x 20 pass less often" in line
    for s in v["segments"]:
        assert ("pass less often" in decide_mod.moved(s)) is bool(s.get("by_rate"))
        assert not s.get("by_rate") or s["segment"] != "a" or s["lost"] == 10


def test_work_is_routed_only_to_a_segment_that_holds_both_ways():
    """"strict" lost one try in every case, which whole cases call a loss. "soft" holds on whole
    cases, but 20 of its 400 cases went from 9 of 10 to 1 of 10. Only "good" is unchanged."""
    e = ev(1200, lambda i: 200 <= i < 220,
           lambda i: 1 if i < 200 else 9 if i < 220 else 0,
           seg_of={f"c{i:03}": "strict" if i < 200 else "soft" if i < 600 else "good"
                   for i in range(1200)})
    assert whole(e)["split_route"]["ship_in"] == ["good", "soft"]
    v = decide(e)
    assert not v["every_try"]["decided"] and v["split_route"]["ship_in"] == ["good"]


def test_an_answer_held_back_routes_nothing():
    t = {f"c{i:03}": {"baseline": [0.0, 1.0, 1.0] + ["errored"] * 7, "candidate": tries(5)}
         if i < 200 else {"baseline": tries(0), "candidate": tries(0)} for i in range(400)}
    v = decide(Evidence(pairs=[(c, float(c >= "c200"), float(c >= "c200")) for c in t], tries=t,
                        seg_of={c: "a" if c < "c200" else "b" for c in t}))
    assert v["decision"] == "not_enough_evidence" and "split_route" not in v


def test_a_critical_case_does_not_hide_a_segment_that_falls_by_rate():
    seg = {f"c{i:03}": "small" if 1 <= i <= 40 else "rest" for i in range(1200)}
    e = ev(1200, lambda i: 1 <= i <= 20, lambda i: 10 if i == 0 else 9 * (i <= 20), seg_of=seg,
           critical_cases=("c000",))
    v = decide(e)
    small = next(s for s in v["segments"] if s["segment"] == "small")
    assert v["decision"] == "do_not_ship" and v["critical_cases"]["newly_failed"] == 1
    assert small["worse"] and small["lost"] == 20 and small["by_rate"] and not small["holds"]


def test_the_cases_it_was_not_tuned_on_show_their_rates():
    v = decide(ev(240, half, lambda i: 9 * half(i), tuned_on=("c000",)))
    assert v["decision"] == "do_not_ship" and v["tuned_on"]["never_saw"]["change_points"] < -39


def test_hurdle_runs_carry_their_tries(monkeypatch):
    seen = []

    def keep(e):
        seen.append(e)
        return decide(e)
    monkeypatch.setattr(hurdle, "decide", keep)
    monkeypatch.setattr(hurdle, "tally", lambda runs, by, arm: {
        "case": {"passed": 9 if arm == "a" else 1, "failed": 1 if arm == "a" else 9,
                 "undecided": 0, "cost": [None]}})
    hurdle.compare([], by="model", baseline="a", candidate="b")
    got = seen[0].tries["case"]
    assert (sum(got["baseline"]), sum(got["candidate"]), len(got["baseline"])) == (9, 1, 10)


def silent(after):
    """200 cases of ten tries, 50 of them half right before; ``after`` is those 50 cases' tries."""
    t = {f"c{i:03}": {"baseline": tries(5 * (i < 50)), "candidate": after if i < 50 else tries(0)}
         for i in range(200)}
    return dict(tries=t, pairs=[(c, min(x["baseline"]), float("errored" not in x["candidate"]))
                                for c, x in t.items()])


@pytest.mark.parametrize("scored_by", ["code_check", "model_judge"])
def test_an_agent_that_goes_silent_on_hard_cases_does_not_look_better(scored_by):
    v = decide(Evidence(**silent(outage(1, 6)), scored_by=scored_by))   # 3 right of 10, not 5
    assert v["every_try"]["candidate_pass_rate"] > v["every_try"]["baseline_pass_rate"]
    assert flags.can_say(v) == v["decision"] == "not_enough_evidence"
    assert "it holds only if they are left out" in v["why"]
    lifted = apply_judge(dict(v), {"trusted": True, "why": ""})
    assert lifted["decision"] == "not_enough_evidence"


def test_silence_that_only_replaces_wrong_answers_is_not_a_loss():
    assert decide(Evidence(**silent(outage(1, 4))))["decision"] == "ship"   # still 5 right of 10


def test_a_few_silent_tries_do_not_stop_a_change_that_holds_anyway():
    t = {f"c{i:03}": {"baseline": tries(i < 5),
                      "candidate": outage(1, 1) if i < 2 else tries(i < 5)} for i in range(400)}
    pairs = [(c, min(x["baseline"]), float(c > "c004")) for c, x in t.items()]
    v = decide(Evidence(pairs=pairs, tries=t))
    assert v["decision"] == "ship" and v["every_try"]["without_an_answer"] == 2


def test_a_person_reads_the_rates_and_not_zero_lost(tmp_path, capsys):
    for name, fails in (("a", half), ("b", lambda i: 9 * half(i))):
        (tmp_path / name).write_text(json.dumps({"data": rows(name, 240, fails), "meta": {}}))
    code = cli.main(["check", str(tmp_path / "a"), str(tmp_path / "b"), "--source", "langfuse",
                     "--scorer", "ok"])
    err = capsys.readouterr().err
    assert code == 1 and "95.0% of the time before and 55.0% after" in err
    assert "Passed every try 120 -> 120 of 240; 120 pass less often, 0 more often" in err
    assert "Passed less often: " in err and "Lost: " not in err


def test_a_forecast_from_whole_cases_is_refused_when_cases_repeat(tmp_path, capsys):
    for name, n in (("now", 240), ("trying", 120)):
        (tmp_path / name).write_text("\n".join(json.dumps(e) for e in events(n, half)))
    code = cli.main(["more", str(tmp_path / "now"), str(tmp_path / "trying"), "--scorer", "ok"])
    assert code == 2 and "were run more than once" in capsys.readouterr().err


def test_a_receipt_carries_the_rates_only_when_a_case_was_tried_twice():
    def predicate(v):
        return receipt.statement(v, baseline="a", candidate="b", issuer="t", assurance_level="self",
                                 created_at="2026-01-01")["predicate"]
    assert predicate(decide(ev(240, half, lambda i: 9 * half(i))))["everyTry"] == {
        "baselinePassRate": 0.95, "candidatePassRate": 0.55, "casesPassingLessOften": 120,
        "casesPassingMoreOften": 0, "triesWithoutAnswer": 0, "decided": True}
    assert predicate(decide(ev(240, half, half)))["everyTry"]["decided"] is False
    assert "everyTry" not in predicate(decide(Evidence(pairs=[("c", 1.0, 1.0)])))


def test_a_case_that_lost_one_try_is_not_said_to_fail_now():
    """From a real run (2026-12-31): three cases each failed one of three tries, and the short text
    said they "fail now"."""
    v = decide(ev(118, lambda i: i in (50, 60), lambda i: i in (10, 20, 30)))
    told = short.plain({**v, "answer": "cannot say"})
    assert v["decision"] == "not_enough_evidence" and not v["every_try"]["decided"]
    assert "3 passed every try before and failed at least one now, 2 the other way" in told
    assert "fail now" not in told
    listed = cli._next_block({**v, "changed_cases": {"old_pass_new_fail": ["c010"],
                                                     "old_fail_new_pass": ["c050"]}})
    assert "passed every try before, failed at least one now: c010" in listed
    assert "failed at least one try before, passes every try now: c050" in listed
    assert "fails now" not in listed


def test_missing_cases_do_not_hide_that_the_bound_misses_the_bar_too():
    pairs = [(f"c{i:03}", float(i > 1), float(i not in (0, 5, 6, 7))) for i in range(118)]
    gone = ["x1", "x2", "x3"]
    both = decide(Evidence(pairs=pairs, unanswered=gone))["why"]
    assert "3 case(s) got no gradable answer" in both and "the comparison is incomplete" in both
    assert "the quality bound is" in both and "the bar allows" in both
    clear = [(f"c{i:03}", 1.0, 1.0) for i in range(400)]
    assert "quality bound" not in decide(Evidence(pairs=clear, unanswered=gone))["why"]
