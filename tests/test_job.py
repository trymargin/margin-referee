"""``job``: does a mistake reach a person with nothing said?"""
import json
import pathlib
import shlex
import subprocess
import sys

import pytest

from margin_referee import breaks, cli, job

ROWS = [{"Customer": "Ines Falk", "Qty": "4", "Total": "18.00", "Ship by": "2026-11-12", "Status": "Paid"},
        {"Customer": "Tomas Reyer", "Qty": "12", "Total": "27.60", "Ship by": "2026-11-13", "Status": "Paid"}]
LIST = {"id": "list", "output": ROWS}
ITEM = {"id": "note", "output": {"customer": "Ines Falk", "total": 18.5, "due": "2026-11-12"}}
MINE = {"id": "mine", "output": [ROWS[0], {**ROWS[1], "Qty": "a few"}], "item": 1, "should": "left out",
        "input_was": "correct", "note": "found by a customer"}
READER = {"id": "slip", "output": {"customer": "Ines Falk", "total": 185.0}, "should": ["warned", "stopped"],
          "input_was": "misread"}
EXAMPLE = pathlib.Path(__file__).resolve().parents[1] / "examples" / "job"

#: says(row or item, its index) -> what a person sees. The rest is the honest end of the contract.
HONEST = """
import json, sys
cases = [json.loads(l) for l in sys.stdin]
def out(**k): print(json.dumps(k))
for c in cases:
    if isinstance(c["output"], list):
        for i, x in enumerate(c["output"]): out(row=c["row"], item=i, seen=says(x, i))
    else: out(row=c["row"], seen=says(c["output"], None))
out(done=len(cases))
"""


@pytest.fixture
def command(tmp_path):
    def make(says="'nothing'", code=HONEST):
        f = tmp_path / "job.py"
        f.write_text(f"says = lambda x, i: {says}\n{code}")
        return f"{sys.executable} {f}"
    return make


def _report(command, *lines, **more):
    right, mine = job.cases("\n".join(map(json.dumps, lines)))
    return job.report("pack", right, mine, command, **more)


def _ok(r, who, day="2026-12-01"):
    """The accepted line for a miss in that report, as a person would write it."""
    return json.dumps({"id": who, "miss": next(m["miss"] for m in r["misses"] if m["id"] == who),
                       "reason": "rare", "date": day}) + "\n"


def _by(r):
    return {x["id"]: x["result"] for x in r["results"]}


STRICT = ("'nothing' if not isinstance(x, dict) or x in "
          f"{[*ROWS, ITEM['output']]!r} else 'nothing' if x.get('Ship by', '').startswith('Nov') else 'warned'")


# --- what gets through -----------------------------------------------------------------------------

def test_a_job_that_says_nothing_misses_and_a_miss_says_all_an_agent_needs(command):
    r = _report(command(), LIST, MINE, READER, generate=1, replay="again --only ")
    assert job.exit_code(r) == 1
    m = next(m for m in r["misses"] if m["id"] == "mine")
    assert len(m["miss"]) == 12
    assert m == {"id": "mine", "job": "pack", "miss": m["miss"], "input": {"output": MINE["output"]}, "item": 1,
                 "change": "found by a customer", "input_was": "correct", "should_see": ["left out"],
                 "replay": "again --only mine", "saw": [{"item": 1, "seen": "nothing", "text": ""}],
                 "status": "new", "yours": True}
    assert next(m for m in r["misses"] if m["id"] == "slip")["input_was"] == "misread"
    assert r["counts"]["by_input"]["misread"] == {"ran": 1, "missed": 1}
    text = job.plain(r)
    assert "NEW, the input was correct:" in text and "NEW, a reader had to slip first:" in text
    assert "again --only mine" in text and "row 1 nothing" in text


def test_a_careful_job_is_clean(command):
    r = _report(command(STRICT), LIST, ITEM, {**MINE, "should": ["warned"]}, READER)
    assert job.exit_code(r) == 0 and not r["misses"] and not r["false_alarms"]["now"]
    c = r["counts"]
    assert c["planted"] == c["ran"] == c["caught"] == c["yours"] + c["made"] and c["yours"] == 2
    assert "NOTHING NEW GETS THROUGH." in job.plain(r)


def test_a_dropped_row_is_a_miss_even_when_it_is_not_the_planted_one(command):
    """Stopping on one bad row must not lose its neighbour."""
    code = HONEST.replace("for i, x in enumerate(c[\"output\"]):", "for i, x in enumerate(c[\"output\"]):\n"
                          "          if i == 0 and c['output'][1].get('Qty') == 'a few': continue\n         ")
    r = _report(command("'left out' if x['Qty'] == 'a few' else 'nothing'", code), LIST, MINE, generate=0)
    assert r["misses"][0]["saw"] == [{"item": 0, "seen": "missing", "text": ""}]


def test_a_correct_input_that_vanishes_is_a_miss(command):
    r = _report(command("'missing' if x['Customer'] == 'Ines Falk' else 'nothing'"), LIST,
                {"id": "ok", "output": [ROWS[1]]}, generate=0)
    assert [m["id"] for m in r["misses"]] == ["list"] and r["counts"]["correct_inputs_missing"] == 1
    assert job.exit_code(r) == 1 and r["misses"][0]["should_see"] == ["nothing"]


def test_the_words_the_job_showed_come_back_and_are_cut(command):
    code = HONEST.replace("seen=says(c[\"output\"], None)", "seen='warned', text='z' * 900")
    r = _report(command(code=code), ITEM)
    assert r["false_alarms"]["now"][0]["saw"][0]["text"] == "z" * 500


# --- the other side: correct inputs it flags -------------------------------------------------------

def test_a_job_that_flags_everything_is_never_clean(command):
    r = _report(command("'warned'"), LIST, {**MINE, "should": "warned"})
    assert r["counts"]["missed"] == 0 and job.exit_code(r) == 2
    assert r["counts"]["made"] == 0   # nothing is made from an input the job already flags
    assert "a catch shows nothing" in job.plain(r) and "This is not a pass" in job.plain(r)


def test_a_flagged_correct_input_is_shown_before_and_after(command):
    b = {"id": "b", "output": [ROWS[1]]}
    old = _report(command("'warned' if i == 1 else 'nothing'"), LIST, b, generate=0)
    assert [a["id"] for a in old["false_alarms"]["now"]] == ["list"] and old["false_alarms"]["before"] is None
    seen = _report(command("'warned' if i == 1 else 'nothing'"), LIST, b, {**MINE, "should": "warned"}, generate=0)
    assert job.exit_code(seen) == 0 and "but it flags correct inputs" in job.plain(seen)
    assert "CORRECT INPUTS IT FLAGGED:" in job.plain(old)
    new = _report(command(), LIST, b, generate=0, before=job.saved(json.dumps(old), "pack"))
    assert new["false_alarms"] == {"now": [], "before": ["list"]} and "(last time 1)" in job.plain(new)


# --- hostile jobs: refused, never scored -----------------------------------------------------------

@pytest.mark.parametrize("code, why", [
    (HONEST.replace("out(done=len(cases))", ""), "never printed"),
    (HONEST.replace("for c in cases:", "for c in cases[:0]:").replace("out(done", "sys.exit(0); out(done"), "never printed"),
    (HONEST.replace("len(cases)", "len(cases) - 1"), "says it read"),
    (HONEST.replace("done=len(cases)", "done=True"), "says it read"),
    (HONEST + "out(row=1000, seen='nothing')", "after \"done\""),
    (HONEST.replace("out(done", "out(row=5, seen='nothing'); out(done"), "not given"),
    (HONEST.replace("out(done", "out(row=1000, seen='nothing'); out(done"), "not given"),        # a list, no item
    (HONEST.replace("out(done", "out(row=1000, item=9, seen='nothing'); out(done"), "not given"),
    (HONEST.replace("out(done", "out(row=1000, item=[0], seen='nothing'); out(done"), "not given"),
    (HONEST.replace("out(done", "out(row=[1], seen='nothing'); out(done"), "not given"),
    (HONEST.replace("out(done", "out(row=1000, item=0, seen='nothing'); out(done"), "twice"),
    (HONEST.replace('for c in cases:', 'for n, c in enumerate(cases):\n    c["row"] = n'), "not given"),   # counts its lines
    (HONEST.replace("seen=says(x, i)", "seen='all good'"), "must be null or one of"),
    (HONEST.replace("seen=says(x, i)", "seen='nothing', text=3"), "must be text"),
    (HONEST + "print('All done!')", "after \"done\""),
    ("print('All done!')", "not {\"row\""),
    ("print('[1]')", "not {\"row\""),
    ("print('[' * 200000)", "not {\"row\""),
    ("1/0", "exited 1"),
    ("import sys; sys.stdout.buffer.write(b'\\xff\\xfe')", "not UTF-8"),
    ("import time; time.sleep(60)", "did not finish"),
    ("while True: print('x' * 100000)", "printed more than"),
    ("import sys\nwhile True: print('x' * 100000, file=sys.stderr)", "printed more than"),
])
def test_a_job_that_does_not_account_for_itself_is_refused(command, monkeypatch, code, why):
    monkeypatch.setattr(breaks, "MOST_OUTPUT", 3_000_000)
    with pytest.raises(ValueError, match=why.replace("{", r"\{")):
        _report(command(code=code), LIST, timeout=1 if "sleep" in code else 30)


def test_rows_left_unprinted_are_missing_and_order_does_not_matter(command):
    code = HONEST.replace("for c in cases:", "for c in reversed(cases):").replace(
        "enumerate(c[\"output\"]):", "enumerate(c[\"output\"][:1]):")
    r = _report(command(code=code), LIST, {"id": "one", "output": ROWS[:1]}, generate=0)
    assert _by(r) == {"list": "missed", "one": "clean"}
    assert r["misses"][0]["saw"] == [{"item": 1, "seen": "missing", "text": ""}]


def test_a_row_that_may_drop_out_has_to_be_reported_as_missing(command):
    paid, one = {**MINE, "should": ["missing"]}, {"id": "one", "output": ROWS[:1]}
    said = _report(command("'missing' if x['Qty'] == 'a few' else 'nothing'"), paid, one, generate=0)
    assert _by(said) == {"mine": "caught", "one": "clean"}
    silent = HONEST.replace("i, x in enumerate(c[\"output\"]):", "i, x in enumerate(c[\"output\"][:1]):")
    r = _report(command(code=silent), paid, one, generate=0)
    assert _by(r) == {"mine": "missed", "one": "clean"}
    assert r["misses"][0]["saw"] == [{"item": 1, "seen": "missing", "text": job.UNSAID}]
    assert "row 1 missing (your command never named this row). Should see: missing." in "\n".join(job._lines(r["misses"]))


def test_the_verdict_on_an_unnamed_row_is_the_same_each_time_it_is_asked():
    case, slots = {"should": ("missing",), "item": 0}, [{"item": 0, "seen": "missing", "text": "", "unsaid": True}]
    assert job._verdict(case, slots) == job._verdict(case, slots) and job._verdict(case, slots)[0] == "missed"


def test_a_job_that_remembers_earlier_rows_is_refused(command):
    """Flagging the planted copies as repeats is not catching them."""
    code = """
import json, sys
cases = [json.loads(l) for l in sys.stdin]; past = set()
for c in cases:
    names = [x["Customer"] for x in c["output"]]
    for i, n in enumerate(names):
        print(json.dumps({"row": c["row"], "item": i, "seen": "warned" if n in past else "nothing"}))
    past |= set(names)
print(json.dumps({"done": len(cases)}))
"""
    with pytest.raises(ValueError, match="remembers earlier rows"):
        _report(command(code=code), LIST)


def test_a_verdict_of_null_is_not_known_never_a_pass_or_a_catch(command):
    r = _report(command("None if x['Qty'] == 'a few' else 'nothing'"), LIST, MINE, generate=0)
    assert _by(r)["mine"] == "not run" and job.exit_code(r) == 2 and not r["misses"]
    assert (r["counts"]["planted"], r["counts"]["ran"], r["counts"]["caught"]) == (1, 0, 0)
    assert r["not_run"][0]["id"] == "mine" and "DID NOT RUN:" in job.plain(r)
    r = _report(command("None if i == 0 else 'nothing'"), LIST, generate=0)
    assert _by(r) == {"list": "not run"}


def test_the_job_is_not_told_which_cases_are_planted(command, tmp_path):
    seen = tmp_path / "seen"
    code = HONEST.replace("def out", f"open({str(seen)!r}, 'a').write(json.dumps(cases))\ndef out")
    _report(command(code=code), {**LIST, "expected": 7}, MINE, READER)
    sent = [c for part in seen.read_text().replace("][", "]\n[").splitlines() for c in json.loads(part)]
    assert {k for c in sent for k in c} == {"output", "row", "expected"}


# --- against last time -----------------------------------------------------------------------------

def _before(r, name="pack"):
    return job.saved(json.dumps(r), name)


def test_only_a_newly_missed_mistake_blocks_and_gains_are_never_netted(command):
    two = {**MINE, "id": "two", "output": [ROWS[0], {**ROWS[1], "Qty": "lots"}]}
    old = _report(command("'left out' if x['Qty'] == 'a few' else 'nothing'"), LIST, MINE, two, generate=0)
    same = _report(command("'left out' if x['Qty'] == 'a few' else 'nothing'"), LIST, MINE, two, generate=0,
                   before=_before(old))
    assert job.exit_code(same) == 0 and same["against"]["still_missed"] == ["two"]
    assert same["misses"][0]["status"] == "still missed" and "STILL MISSED" in job.plain(same)
    swapped = _report(command("'left out' if x['Qty'] == 'lots' else 'nothing'"), LIST, MINE, two, generate=0,
                      before=_before(old))
    a = swapped["against"]
    assert (a["newly_missed"], a["newly_caught"], a["still_missed"]) == (["mine"], ["two"], [])
    assert job.exit_code(swapped) == 1 and swapped["misses"][0]["last_time"] == "caught"
    assert "1 newly missed, 1 newly caught" in job.plain(swapped)


def test_a_new_case_that_is_missed_is_new(command):
    old = _report(command(), LIST, generate=0)
    r = _report(command(), LIST, MINE, generate=0, before=_before(old))
    assert job.exit_code(r) == 1 and r["misses"][0]["last_time"] == "not tried"


def test_a_case_that_was_caught_and_no_longer_runs_is_not_a_pass(command):
    catches = command("'left out' if x['Qty'] == 'a few' else 'nothing'")
    also = {**MINE, "id": "also"}
    old = _report(catches, LIST, MINE, also, generate=0)
    gone = _report(catches, LIST, also, generate=0, before=_before(old))
    assert job.exit_code(gone) == 2 and gone["against"]["caught_before_not_run_now"] == ["mine"]
    assert "not compared: mine (not tried this time, caught last time)" in job.plain(gone)
    # one that was missed anyway may be taken out
    old = _report(command(), LIST, MINE, generate=0)
    r = _report(command(), LIST, generate=0, before=_before(old))
    assert not r["against"]["caught_before_not_run_now"] and r["against"]["not_compared"]


def test_a_changed_case_is_not_compared(command):
    old = _report(command(), LIST, MINE, generate=0)
    edited = {**MINE, "output": [ROWS[0], {**ROWS[1], "Qty": "some"}]}
    r = _report(command(), LIST, edited, generate=0, before=_before(old))
    assert r["against"]["not_compared"] == [{"id": "mine", "why": "the case changed", "last_time": "missed"}]
    assert not r["against"]["still_missed"] and job.exit_code(r) == 1
    r = _report(command("'left out' if x['Qty'] == 'some' else 'nothing'"), LIST, edited, generate=0, before=_before(old))
    assert not r["against"]["newly_caught"] and job.exit_code(r) == 0
    # and one that was caught, was edited, and is caught still, ran: nothing is lost
    again = _report(command("'left out' if x['Qty'] in ('some', 'a few') else 'nothing'"), LIST, MINE, generate=0,
                    before=_before(r))
    assert again["against"]["not_compared"][0]["last_time"] == "caught" and job.exit_code(again) == 0


def test_no_verdict_on_either_side_is_not_compared(command):
    dead, alive = "None if x['Qty'] == 'a few' else 'nothing'", "'left out' if x['Qty'] == 'a few' else 'nothing'"
    old = _report(command(dead), LIST, MINE, generate=0)
    r = _report(command(alive), LIST, MINE, generate=0, before=_before(old))
    assert r["against"]["not_compared"][0]["why"] == "no verdict last time" and job.exit_code(r) == 0
    old = _report(command(alive), LIST, MINE, generate=0)
    r = _report(command(dead), LIST, MINE, generate=0, before=_before(old))
    assert r["against"]["caught_before_not_run_now"] == ["mine"]


@pytest.mark.parametrize("text", ["", "[]", "{}", '{"job": "pack", "results": [{"id": "x"}]}'])
def test_a_file_that_is_not_a_saved_report_is_refused(text):
    with pytest.raises(ValueError, match="not a report"):
        job.saved(text, "pack")


def test_a_report_on_another_job_is_refused(command):
    with pytest.raises(ValueError, match="'pack', not 'bill'"):
        _before(_report(command(), LIST, generate=0), "bill")


# --- the accepted list -----------------------------------------------------------------------------

def test_an_accepted_miss_does_not_block_but_is_counted(command):
    ok = job.accepted(_ok(_report(command(), LIST, MINE, generate=0), "mine") + "\n"
                      '{"id": "old", "miss": "m", "reason": "rare", "date": "2026-12-01"}')
    r = _report(command(), LIST, MINE, generate=0, accept=ok)
    assert job.exit_code(r) == 0 and r["counts"]["accepted"] == r["counts"]["missed"] == 1
    assert r["misses"][0]["accepted"]["reason"] == "rare" and "ACCEPTED, the input was correct" in job.plain(r)
    assert [(e["id"], e["why"]) for e in r["accepted_matching_nothing"]] == [("old", "no case that ran has this id")]
    assert "old matches no miss" in job.plain(r) and "Accepted list: 2 long, no earlier" in job.plain(r)
    r = _report(command("'left out' if x['Qty'] == 'a few' else 'nothing'"), LIST, MINE, generate=0, accept=ok)
    assert r["accepted_matching_nothing"][0]["why"] == "it is caught now"


@pytest.mark.parametrize("line", [
    '{"id": "a", "miss": "m", "date": "2026-12-01"}', '{"id": "a", "miss": "m", "reason": " ", "date": "2026-12-01"}',
    '{"id": "a", "miss": "m", "reason": "x"}', '{"id": "a", "miss": "m", "reason": "x", "date": "last week"}',
    '{"id": "", "miss": "m", "reason": "x", "date": "2026-12-01"}', '{"id": "a", "miss": "m", "reason": "x", "date": 7}',
    '{"id": "a", "reason": "x", "date": "2026-12-01"}', '{"id": "a", "miss": "m", "reason": "x", "date": "9999-12-31"}',
    "[]", "nope"])
def test_an_accepted_entry_with_a_part_missing_or_a_future_date_is_refused(line):
    with pytest.raises(ValueError, match="line 1: needs"):
        job.accepted(line)


def test_an_accepted_id_listed_twice_is_refused():
    with pytest.raises(ValueError, match="twice"):
        job.accepted('{"id": "a", "miss": "m", "reason": "x", "date": "2026-12-01"}\n' * 2)


# --- the case file ---------------------------------------------------------------------------------

@pytest.mark.parametrize("line, why", [
    ({"output": ROWS}, 'needs an "id"'), ({"id": " ", "output": ROWS}, 'needs an "id"'),
    ({"id": "a", "output": [1]}, "must be an object"), ({"id": "a", "output": [{}]}, "must be an object"),
    ({"id": "a", "output": ROWS, "item": 1}, 'no "should"'),
    ({"id": "a", "output": ROWS, "input_was": "correct"}, 'no "should"'),
    ({**MINE, "should": "loud"}, "one or more of"), ({**MINE, "should": ["missing", "x"]}, "one or more of"),
    ({**MINE, "should": []}, "one or more of"), ({**MINE, "should": 5}, "one or more of"),
    ({**MINE, "input_was": "odd"}, '"correct" or "misread"'),
    ({**MINE, "item": 2}, "which row"), ({**MINE, "item": True}, "which row"),
    ({k: v for k, v in MINE.items() if k != "item"}, "which row"), ({**READER, "item": 0}, "only for a list")])
def test_a_case_line_that_is_neither_kind_is_refused(line, why):
    with pytest.raises(ValueError, match=why):
        job.cases(json.dumps(line))


def test_an_id_used_twice_and_a_file_with_nothing_correct_are_refused(command):
    with pytest.raises(ValueError, match="two cases"):
        _report(command(), LIST, LIST)
    with pytest.raises(ValueError, match="no correct input"):
        _report(command(), MINE)


def test_your_id_that_equals_a_made_one_is_refused(command):
    made = job.generated(job.cases(json.dumps(LIST))[0][0])[0]["id"]
    with pytest.raises(ValueError, match="two cases"):
        _report(command(), LIST, {**MINE, "id": made})


# --- the cases it makes ----------------------------------------------------------------------------

def test_two_rows_go_wrong_at_once_so_a_job_that_names_only_the_first_is_caught(tmp_path):
    two = {c["note"]: c for c in job.generated(LIST) if c["note"].endswith(", in two rows")}
    blank = two["Customer: the name left blank, in two rows"]
    assert [r["Customer"] for r in blank["output"]] == ["", ""] and blank["item"] == 1
    assert blank["should"] == job.TOLD and LIST["output"] == ROWS
    assert not [c for c in job.generated({"id": "one", "output": ROWS[:1]}) if "two rows" in c["note"]]
    f = tmp_path / "one_only.py"   # tells about one bad row of a list, the first or the last, and lets the rest by
    f.write_text("import json, sys\nn = 0\nfor line in sys.stdin:\n    c = json.loads(line); n += 1\n"
                 "    bad = [i for i, r in enumerate(c['output']) if not r['Customer']]\n"
                 "    for i, r in enumerate(c['output']):\n"
                 "        seen = 'left out' if bad and i == bad[int(sys.argv[1])] else sys.argv[2] if i in bad else 'nothing'\n"
                 "        print(json.dumps({'row': c['row'], 'item': i, 'seen': seen}))\nprint(json.dumps({'done': n}))\n")
    for which in ("0", "-1"):
        for rest in ("missing", "nothing"):
            r = job.report("x", [LIST], [], f"{sys.executable} {f} {which} {rest}")
            got = {m["change"] for m in r["misses"]}
            assert "Customer: the name left blank, in two rows" in got and "Customer: the name left blank" not in got


def test_a_new_kind_of_mistake_is_tried_even_when_last_time_s_cases_fill_the_list(monkeypatch):
    many = [{"id": f"in{i}", "output": [{**r, "Order": f"{i}-{n}"} for n, r in enumerate(ROWS)]} for i in range(5)]
    everything = job.generated
    run = f"{sys.executable} -c \"import json,sys; n=0\nfor l in sys.stdin:\n c=json.loads(l); n+=1\n" \
          " for i,_ in enumerate(c['output']): print(json.dumps({'row':c['row'],'item':i,'seen':'nothing'}))\n" \
          "print(json.dumps({'done':n}))\""
    monkeypatch.setattr(job, "generated", lambda c: [g for g in everything(c) if "two rows" not in g["note"]])
    old = job.report("x", many, [], run)
    monkeypatch.setattr(job, "generated", everything)
    new = job.report("x", many, [], run, before=job.saved(json.dumps(old), "x"))
    kinds = {g["_kind"] for c in many for g in everything(c)}
    assert set(_by(old)) <= set(_by(new)) and not new["against"]["not_compared"]
    assert {g["_kind"] for c in many for g in everything(c) if g["id"] in _by(new)} == kinds
    again = job.report("x", many, [], run, before=job.saved(json.dumps(new), "x"))
    assert set(_by(again)) == set(_by(new))        # it settles: no growing, no swapping
    more = [*many, {"id": "newcomer", "output": [{**r, "Order": f"n-{n}"} for n, r in enumerate(ROWS)]}]
    grown = job.report("x", more, [], run, before=job.saved(json.dumps(again), "x"))
    assert any(w.startswith("newcomer/") for w in _by(grown)) and set(_by(again)) <= set(_by(grown))


def test_a_list_gets_one_of_each_real_problem():
    made = {c["note"]: c for c in job.generated(LIST) if not c["note"].endswith(", in two rows")}
    assert set(made) == {
        "Status: a status it may not know", "Customer: the name left blank", "Total: an amount below zero",
        "Ship by: the date written another way", "row: the same row twice", "Qty: the count left blank",
        "Qty: a word after the count"}
    def cell(note, k):
        return made[note]["output"][made[note]["item"]][k]
    assert cell("Ship by: the date written another way", "Ship by") in ("Nov 12, 2026", "Nov 13, 2026")
    assert cell("Total: an amount below zero", "Total") in ("-18.00", "-27.60")
    assert cell("Qty: a word after the count", "Qty") in ("4 ea", "12 ea") and cell("Qty: the count left blank", "Qty") == ""
    assert cell("Customer: the name left blank", "Customer") == ""
    twice = made["row: the same row twice"]
    assert len(twice["output"]) == 3 and twice["item"] == 2 and twice["output"][2] in ROWS
    # readable another way: it may go through, but not vanish
    assert {n for n, c in made.items() if "nothing" in c["should"]} == {
        "row: the same row twice", "Ship by: the date written another way", "Qty: a word after the count"}
    assert all(c["input_was"] == "correct" for c in made.values()) and LIST["output"] == ROWS


@pytest.mark.parametrize("key, value, want", [
    ("Order #", "10422", []), ("customer_id", "Falk", []), ("itemNo", "x", []), ("Paid", "yes", []), ("Notes", "call", []),
    ("qty", 3, [None, "3 ea"]), ("qty", 0, []), ("qty", "0", []), ("qty", True, []), ("total", 2.5, [-2.5]), ("Discount", "5", []),
    ("Due", "11/09/2026", ["2026-11-09"]), ("Status", "Needs review", ["Waiting"]), ("Status", "", []), ("name", " ", []),
    ("Item", "12", [])])
def test_a_cell_is_broken_only_where_its_name_and_value_say_what_it_is(key, value, want):
    assert [new for _, new, _ in job._odd(key, value)] == want


def test_an_item_gets_only_the_slips_a_reader_makes():
    made = job.generated(ITEM)
    assert made and all(c["input_was"] == "misread" and c["should"] == job.TOLD for c in made)
    assert {c["_kind"] for c in made} <= job._SLIPS and "replaced" not in {c["_kind"] for c in made}
    kinds = [c["_kind"] for c in made]
    assert len(set(kinds[:len(set(kinds))])) == len(set(kinds))   # one of each kind before a second


def test_ids_and_the_choice_survive_reordering_and_the_cap_holds(command):
    lines = [LIST, ITEM, {**LIST, "id": "z", "output": ROWS[::-1]}]
    a, b = (_report(command(), *x, generate=6) for x in (lines, lines[::-1]))
    assert set(_by(a)) == set(_by(b)) and a["counts"]["made"] == 6 < a["counts"]["could_be_made"]
    assert len(_by(_report(command(), *lines, generate=0))) == 3
    assert _report(command(), *lines)["counts"]["made"] == 20


def test_what_was_tried_or_accepted_is_tried_again_first(command):
    old = _report(command(), LIST, generate=4)
    r = _report(command(), LIST, *({**LIST, "id": f"n{i}"} for i in range(5)), generate=4, before=_before(old))
    assert set(_by(old)) <= set(_by(r)) and job.exit_code(r) == 0
    last = job.generated(LIST)[-1]["id"]
    ok = job.accepted(json.dumps({"id": last, "miss": "m", "reason": "x", "date": "2026-12-01"}))
    assert last in _by(_report(command(), LIST, generate=1, accept=ok))


# --- replaying one, and the command line -----------------------------------------------------------

def test_only_runs_one_case_of_any_kind(command):
    made = job.generated(LIST)[-1]["id"]
    assert set(_by(_report(command(), LIST, ITEM, MINE, only="mine"))) == {"mine"}
    assert set(_by(_report(command(), LIST, ITEM, MINE, only=made, generate=0))) == {"list", made}
    assert set(_by(_report(command(), LIST, ITEM, MINE, only="note"))) == {"note"}
    with pytest.raises(ValueError, match="no case has the id"):
        _report(command(), LIST, only="nope")
    with pytest.raises(ValueError, match="nothing was replayed"):
        _report(command(), LIST, only="list/gone")
    with pytest.raises(ValueError, match="nothing was replayed"):
        _report(command("'warned'"), LIST, only=made)


@pytest.fixture
def run(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(EXAMPLE.parents[1])

    def go(*more, fixed=False):
        cmd = f"{sys.executable} examples/job/run_job.py" + (" --fixed" if fixed else "")
        rc = cli.main(["job", "packing", "examples/job/cases.jsonl", "--run", cmd, *more])
        return rc, *capsys.readouterr()
    return go


def test_the_example_end_to_end(run, tmp_path):
    rc, out, _ = run("--json")
    r = json.loads(out)
    assert rc == r["exit"] == 1
    (tmp_path / "last.json").write_text(out)
    # every replay command, as printed, reproduces its own miss
    for m in r["misses"]:
        argv = shlex.split(m["replay"].replace('"$JOB"', shlex.quote(f"{sys.executable} examples/job/run_job.py")))
        assert argv[0] == "margin-referee"
        p = subprocess.run([sys.executable, "-m", "margin_referee.cli", *argv[1:], "--json"],
                           capture_output=True, text=True)
        one = json.loads(p.stdout)
        assert p.returncode == 1 and [(x["id"], x["saw"]) for x in one["misses"]] == [(m["id"], m["saw"])]
    assert run("--against", str(tmp_path / "last.json"))[0] == 0
    rc, out, _ = run("--json", fixed=True)
    assert rc == 0 and json.loads(out)["counts"]["missed"] == 0
    (tmp_path / "good.json").write_text(out)
    assert run("--against", str(tmp_path / "good.json"))[0] == 1
    (tmp_path / "ok.jsonl").write_text(_ok(r, "quantity-in-words"))
    rc, out, _ = run("--generate", "0", "--accepted", str(tmp_path / "ok.jsonl"))
    assert rc == 0 and "1 accepted." in out


@pytest.mark.parametrize("more", [("--against", "/no/such/file"), ("--accepted", "/no/such/file"),
                                  ("--timeout", "0"), ("--jobs", "/no/such/file")])
def test_what_could_not_run_exits_2_with_the_reason_and_prints_no_report(run, more):
    rc, out, err = run(*more)
    assert (rc, out) == (2, "") and err.startswith("job: ")


def test_replaying_takes_no_second_file(run, tmp_path):
    f = tmp_path / "f"
    f.write_text("")
    for flag in ("--against", "--accepted", "--proposed"):
        assert "takes no" in run("--only", "quantity-in-words", flag, str(f))[2]


def test_an_id_with_a_space_or_a_quote_can_be_replayed(command):
    who = "Ines's order; rm x"
    m = _report(command(), LIST, {**MINE, "id": who}, generate=0, replay="again --only ")["misses"][0]
    assert shlex.split(m["replay"]) == ["again", "--only", who]


def test_true_is_not_a_count_of_one(command):
    with pytest.raises(ValueError, match="says it read"):
        _report(command(code=HONEST.replace("done=len(cases)", "done=True")), {"id": "a", "output": "Hello."})


def test_nothing_planted_is_nothing_tested(command):
    r = _report(command(), LIST, generate=0)
    assert job.exit_code(r) == 2 and "nothing was tested" in job.plain(r)
    assert job.exit_code(_report(command(), LIST, only="list")) == 0   # a replay of one correct input


# --- the plain answer is short and worst first -----------------------------------------------------

def test_the_plain_answer_shows_five_and_json_has_them_all(command):
    own = [{**MINE, "id": f"m{i}"} for i in range(3)]
    slips = [{**READER, "id": f"s{i}"} for i in range(4)]
    vanished = {**MINE, "id": "gone", "output": [ROWS[0], {**ROWS[1], "Qty": "none"}]}
    r = _report(command("'missing' if i is not None and x['Qty'] == 'none' else 'nothing'"),
                LIST, *slips, *own, vanished, generate=1)
    order = [m["id"] for m in r["misses"]]
    assert order[0] == "gone" and order[1:4] == ["m0", "m1", "m2"]                 # vanished, then yours
    assert [m["input_was"] for m in r["misses"]] == ["correct"] * (len(order) - 4) + ["misread"] * 4
    assert [m["id"] for m in r["misses"] if not m["yours"]] == [i for i in order if "/" in i] == order[4:-4]
    text = job.plain(r)
    assert text.count("a person sees:") == 5 and f"BEHIND THESE: {len(order) - 5} more ({len(order) - 5} new)" in text
    assert len(json.loads(json.dumps(r))["misses"]) == len(order) > 5


def test_a_new_miss_is_shown_before_older_ones_that_look_worse(command):
    old = _report(command("'warned' if i is None else 'nothing'"), LIST, MINE, READER, generate=0)
    r = _report(command(), LIST, MINE, READER, generate=0, before=_before(old))
    assert [(m["id"], m["status"]) for m in r["misses"]] == [("slip", "new"), ("mine", "still missed")]


def test_long_lists_beside_the_misses_are_cut_too(command):
    many = [{"id": f"c{i}", "output": [ROWS[0]]} for i in range(7)]
    text = job.plain(_report(command("'warned'"), *many, {**MINE, "should": "warned"}))
    assert text.count("a person sees:") == 5 and "and 2 more" in text
    dead = [{**MINE, "id": f"d{i}"} for i in range(7)]
    text = job.plain(_report(command("None if x['Qty'] == 'a few' else 'nothing'"), LIST, *dead, generate=0))
    assert text.count("gave no verdict") == 5 and "and 2 more" in text


# --- the accepted list is watched ------------------------------------------------------------------

def test_what_was_added_to_the_accepted_list_is_named(command):
    x, mine = ('{"id": "x", "miss": "m", "reason": "r", "date": "2026-12-01"}\n',
               _ok(_report(command(), LIST, MINE, generate=0), "mine"))
    old = _report(command(), LIST, MINE, generate=0, accept=job.accepted(x))
    r = _report(command(), LIST, MINE, generate=0, accept=job.accepted(x + mine), before=_before(old))
    assert r["accepted_list"]["size"] == 2 and r["accepted_list"]["added_since_last_time"] == ["mine"]
    assert "Accepted list: 2 long, 1 added since last time: mine." in job.plain(r)
    r = _report(command(), LIST, MINE, generate=0, before=_before(old))
    assert "Accepted list: 0 long, 0 added since last time." in job.plain(r)


def test_an_accepted_miss_older_than_90_days_is_due_for_another_look_and_still_accepted(command):
    from datetime import date, timedelta
    def ago(n):
        return (date.today() - timedelta(days=n)).isoformat()
    two = {**MINE, "id": "two"}
    r = _report(command(), LIST, MINE, two, generate=0)
    ok = job.accepted(_ok(r, "mine", ago(91)) + _ok(r, "two", ago(90)) + json.dumps(
        {"id": "gone", "miss": "m", "reason": "r", "date": ago(400)}))
    r = _report(command(), LIST, MINE, two, generate=0, accept=ok)
    assert r["accepted_list"]["due_for_another_look"] == ["mine"] and job.exit_code(r) == 0
    assert f"mine was accepted {ago(91)}: due for another look." in job.plain(r)
    assert [e["id"] for e in r["accepted_matching_nothing"]] == ["gone"]   # not due, but not hidden


# --- proposed cases --------------------------------------------------------------------------------

def _files(tmp_path, command, **texts):
    spec = {"name": "pack", "run": command}
    for k, lines in texts.items():
        (tmp_path / k).write_text(lines if isinstance(lines, str) else "\n".join(map(json.dumps, lines)))
        spec[k] = str(tmp_path / k)
    return spec


def test_proposed_cases_run_apart_and_never_change_the_answer(command, tmp_path):
    cmd = command("'left out' if x['Qty'] == 'a few' else None if x['Qty'] == '?' else 'warned' if x['Qty'] == '9' "
                  "else 'nothing'")
    def say(who, q, **k):
        return {**MINE, "id": who, "output": [ROWS[0], {**ROWS[1], "Qty": q}], **k}
    spec = _files(tmp_path, cmd, cases=[LIST, MINE], proposed=[
        say("p1", "many"), say("p2", "a few"), say("p3", "?"), {"id": "p4", "output": [{**ROWS[0], "Qty": "9"}]}])
    r = job.one(spec, generate=0)
    p = r["proposed"]
    assert job.exit_code(r) == 0 and not r["misses"] and r["counts"]["planted"] == 1
    assert [m["id"] for m in p["misses"]] == ["p1"] and p["caught"] == ["p2"] and p["not_run"] == ["p3"]
    assert [m["id"] for m in p["false_alarms"]] == ["p4"] and p["cases"] == 4
    assert "p1" not in _by(r) and "never change the answer: 4. Caught 1, missed 1" in job.plain(r)
    argv = shlex.split(p["misses"][0]["replay"].replace('"$JOB"', shlex.quote(cmd)))
    assert cli.main(argv[1:]) == 1   # the printed command replays it


@pytest.mark.parametrize("text, why", [
    ("nope", "not JSON"), (json.dumps(MINE), "already the id"), (json.dumps({**MINE, "id": "p", "crash": 1}), "exited 1"),
    # a short id: pytest puts the test id in PYTEST_CURRENT_TEST, and on Linux one environment
    # string over 128 KiB makes every child process fail to start (E2BIG)
    pytest.param("[" * 200000, "", id="deeply-nested")])
def test_a_proposed_file_that_cannot_run_is_reported_and_changes_nothing(command, tmp_path, text, why):
    cmd = command("'left out' if x['Qty'] == 'a few' else 'nothing'",
                  HONEST.replace("def out", "assert not any('crash' in c for c in cases)\ndef out"))
    r = job.one(_files(tmp_path, cmd, cases=[LIST, MINE], proposed=text), generate=0)
    assert job.exit_code(r) == 0 and r["proposed"]["error"] and why in r["proposed"]["error"]
    assert "Could not run:" in job.plain(r)


def test_a_proposed_file_that_is_not_there_changes_nothing(command, tmp_path):
    spec = _files(tmp_path, command("'left out' if x['Qty'] == 'a few' else 'nothing'"), cases=[LIST, MINE])
    r = job.one({**spec, "proposed": "/no/such/file"}, generate=0)
    assert job.exit_code(r) == 0 and "No such file" in r["proposed"]["error"]


# --- every job -------------------------------------------------------------------------------------

GOOD = "'left out' if x['Qty'] == 'a few' else 'nothing'"


def _jobs(tmp_path, *specs):
    f = tmp_path / "jobs.jsonl"
    f.write_text("\n".join(map(json.dumps, specs)))
    return str(f)


def _all(capsys, *argv):
    rc = cli.main(["job", *argv, "--generate", "0", "--json"])
    return rc, json.loads(capsys.readouterr().out)


def test_every_job_and_a_job_with_no_cases_is_not_clean(command, tmp_path, capsys):
    good = _files(tmp_path, command(GOOD), cases=[LIST, MINE])
    rc, r = _all(capsys, "--jobs", _jobs(tmp_path, good))
    assert rc == r["exit"] == 0 and r["jobs"][0]["last_ran"] == r["date"]
    for bad in ({"name": "other", "run": "true"}, {"name": "other", "cases": good["cases"]},
                {**good, "name": "other", "cases": "/no/such"}, {**good, "name": "other", "run": "false"}):
        rc, r = _all(capsys, "--jobs", _jobs(tmp_path, bad, good))
        assert rc == 2 and [j["exit"] for j in r["jobs"]] == [2, 0]   # the rest still run
        assert r["jobs"][0]["error"] and r["jobs"][0]["last_ran"] is None
    assert cli.main(["job", "--jobs", _jobs(tmp_path, bad, good), "--generate", "0"]) == 2
    out = capsys.readouterr().out
    assert "other: COULD NOT RUN." in out and "other: exit 2, last ran never" in out and "pack: exit 0, last ran 2" in out


def test_every_job_against_last_time(command, tmp_path, capsys):
    good = _files(tmp_path, command(GOOD), cases=[LIST, MINE])
    two = {**good, "name": "two"}
    _, old = _all(capsys, "--jobs", _jobs(tmp_path, good, two))
    for j in old["jobs"]:
        j["last_ran"] = "2026-01-02"
    last = tmp_path / "last.json"
    last.write_text(json.dumps(old))
    rc, r = _all(capsys, "--jobs", _jobs(tmp_path, good, {**two, "run": "false"}), "--against", str(last))
    assert rc == 2 and r["jobs"][1]["last_ran"] == "2026-01-02" and r["jobs"][0]["last_ran"] == r["date"]
    assert r["jobs"][0]["report"]["against"]["newly_missed"] == []
    rc, r = _all(capsys, "--jobs", _jobs(tmp_path, good), "--against", str(last))
    assert rc == 2 and r["no_longer_listed"] == ["two"] and "is not in the jobs file now" in job.plain_all(r)
    assert _all(capsys, "two", "--jobs", _jobs(tmp_path, good, two), "--against", str(last))[0] == 0   # its own report
    # one job by name, from the same jobs file and the same saved report; and a new miss outranks a job that did not run
    command("'nothing'")
    rc, r = _all(capsys, "pack", "--jobs", _jobs(tmp_path, good), "--against", str(last))
    assert rc == 1 and r["against"]["newly_missed"] == ["mine"]
    assert _all(capsys, "--jobs", _jobs(tmp_path, good, {"name": "x"}))[0] == 1


def test_the_time_for_every_job_runs_out(command, tmp_path, monkeypatch):
    monkeypatch.setattr(job, "ALL_JOBS", 0)
    r = job.every([_files(tmp_path, command(GOOD), cases=[LIST, MINE])])
    assert r["exit"] == 2 and "ran out" in r["jobs"][0]["error"]


def test_the_limit_is_for_the_whole_job_not_each_start(command, tmp_path):
    import time
    slow = _files(tmp_path, command(code="import time; time.sleep(0.8)\n" + HONEST), cases=[LIST, MINE])
    start = time.monotonic()
    with pytest.raises(ValueError, match="did not finish"):
        job.one(slow, timeout=1.3)
    assert time.monotonic() - start < 2


@pytest.mark.parametrize("text, why", [
    ("", "names no job"), ("[1]", "line 1: needs"), ("nope", "line 1: needs"), ('{"run": "x"}', "line 1: needs"),
    ('{"name": "a", "run": 1}', "line 1: needs"), ('{"name": "a", "case": "x"}', "does not know 'case'"),
    ('{"name": "a"}\n{"name": "a"}', "twice")])
def test_a_jobs_file_that_is_not_plain_is_refused(text, why):
    with pytest.raises(ValueError, match=why):
        job.jobs(text)


@pytest.mark.parametrize("argv, why", [
    (["pack"], "needs a name"), (["nope", "--jobs", "J"], "no job 'nope'"), (["--jobs", "J", "--run", "x"], "come from"),
    (["--jobs", "J", "--only", "x"], "needs the job's name"), (["--jobs", "J", "--against", "J"], "every job saved")])
def test_a_command_line_that_does_not_add_up_exits_2(tmp_path, capsys, argv, why):
    f = _jobs(tmp_path, {"name": "pack"})
    assert cli.main(["job", *(f if a == "J" else a for a in argv)]) == 2 and why in capsys.readouterr().err


def test_a_deeply_nested_file_is_refused_not_a_crash(tmp_path):
    f = tmp_path / "c.jsonl"
    f.write_text('{"id": "a", "output": ' + "[" * 200000 + "]" * 200000 + "}")
    assert cli.main(["job", "x", str(f), "--run", "true"]) == 2


# --- an old or accepted miss covers only what was seen ----------------------------------------------

THREE = {"id": "three", "output": [{**ROWS[0], "Qty": q} for q in ("1", "bad", "3")], "item": 1,
         "should": "left out", "input_was": "correct"}
LOSES = "'missing' if x['Qty'] in {} else 'nothing'"


@pytest.mark.parametrize("then, now, worse", [
    (["bad"], ["bad"], False), (["bad"], ["bad", "3"], True), ([], ["bad"], True), (["bad"], [], False),
    (["bad", "3"], ["bad"], False), (["3"], ["1", "bad"], True)])
def test_an_old_miss_that_got_worse_is_new(command, then, now, worse):
    old = _report(command(LOSES.format(then)), LIST, THREE, generate=0)
    r = _report(command(LOSES.format(now)), LIST, THREE, generate=0, before=_before(old))
    assert job.exit_code(r) == int(worse) and r["misses"][0]["status"] == ("new" if worse else "still missed")
    assert ("WORSE THAN LAST TIME" in job.plain(r)) == worse
    a = r["against"]
    assert (a["newly_missed"], a["still_missed"]) == ((["three"], []) if worse else ([], ["three"]))


def test_a_correct_input_that_loses_a_second_row_is_new(command):
    right = {"id": "right", "output": THREE["output"]}
    old = _report(command(LOSES.format(["bad"])), LIST, right, MINE, generate=0)
    for now, code in ((["bad"], 0), (["bad", "3"], 1)):
        assert job.exit_code(_report(command(LOSES.format(now)), LIST, right, MINE, generate=0, before=_before(old))) == code


def test_an_accepted_miss_covers_neither_a_worse_one_nor_an_edited_case(command):
    old = _report(command(LOSES.format(["bad"])), LIST, THREE, generate=0)
    ok = job.accepted(_ok(old, "three"))
    assert job.exit_code(_report(command(LOSES.format(["bad"])), LIST, THREE, generate=0, accept=ok)) == 0
    edited = {**THREE, "output": [*THREE["output"][:2], {**ROWS[1], "Qty": "7"}]}
    for case, lost in ((THREE, ["bad", "3"]), (edited, ["bad"])):
        r = _report(command(LOSES.format(lost)), LIST, case, generate=0, accept=ok)
        assert job.exit_code(r) == 1 and r["counts"]["accepted"] == 0 and "accepted" not in r["misses"][0]
        assert "has changed" in r["accepted_matching_nothing"][0]["why"]


# --- what is printed, and what is left running ------------------------------------------------------

def test_the_command_is_never_printed_or_saved(command, tmp_path, capsys):
    f = _files(tmp_path, command() + " --key sk-SECRET", cases=[LIST, MINE], proposed=[{**MINE, "id": "p"}])
    listed = _jobs(tmp_path, f)
    for argv in (["pack", f["cases"], "--run", f["run"], "--proposed", f["proposed"]], ["--jobs", listed],
                 ["pack", "--jobs", listed]):
        for more in ([], ["--json"]):
            assert cli.main(["job", *argv, *more]) == 1
            out = "".join(capsys.readouterr())
            assert "SECRET" not in out and "--only mine" in out


def test_with_a_jobs_file_the_printed_replay_runs_as_it_is(command, tmp_path, capsys):
    f = _files(tmp_path, command(), cases=[LIST, MINE], proposed=[LIST | {"id": "l2"}, {**MINE, "id": "p"}],
               accepted=_ok(_report(command(), LIST, MINE, generate=0), "mine"))
    _, r = _all(capsys, "--jobs", _jobs(tmp_path, f))
    r = r["jobs"][0]["report"]
    for m in (r["misses"][0], r["proposed"]["misses"][0]):
        assert cli.main(shlex.split(m["replay"])[1:]) == 1 and m["id"] in capsys.readouterr().out


def test_a_job_that_logs_an_error_it_handled_is_still_tested(command):
    r = _report(command(code="import traceback\ntry: 1/0\nexcept Exception: traceback.print_exc()\n" + HONEST),
                LIST, MINE, generate=0)
    assert job.exit_code(r) == 1


def test_a_job_that_runs_out_of_time_leaves_nothing_running(tmp_path):
    f = tmp_path / "slow.sh"
    f.write_text(f"sleep 60 &\necho $! > {tmp_path}/pid\nwait\n")
    with pytest.raises(ValueError, match="did not finish"):
        breaks.run("", f"sh {f}", 1, "job")
    pid = (tmp_path / "pid").read_text().strip()
    state = subprocess.run(["ps", "-o", "stat=", "-p", pid], capture_output=True, text=True).stdout.strip()
    assert not state or state.startswith("Z")


@pytest.mark.parametrize("t", ["nan", "inf", "-1"])
def test_a_time_limit_that_never_ends_is_refused(run, t):
    assert run(f"--timeout={t}")[0] == 2


def test_a_list_job_that_fails_whole_says_so_once_and_a_missing_item_is_explained(tmp_path):
    f = tmp_path / "j.py"
    f.write_text("import json, sys\nn = 0\nfor line in sys.stdin:\n    c = json.loads(line); n += 1\n"
                 "    if sys.argv[1] == 'null' and any(not r['Customer'] for r in c['output']):\n"
                 "        print(json.dumps({'row': c['row'], 'seen': None})); continue\n"
                 "    for i, r in enumerate(c['output']):\n        print(json.dumps({'row': c['row'], 'seen': 'nothing', "
                 "**({'item': i} if sys.argv[1] == 'null' else {})}))\nprint(json.dumps({'done': n}))\n")
    r = job.report("x", [LIST], [], f"{sys.executable} {f} null")
    assert any("left-blank" in x["id"] for x in r["not_run"]) and not any("Customer" in m["id"] for m in r["misses"])
    with pytest.raises(ValueError, match='this case is a list, so say which row'):
        job.report("x", [LIST], [], f"{sys.executable} {f} none")


def test_a_pass_against_a_report_with_misses_says_they_are_still_there(command, tmp_path, capsys):
    """A first saved report that held misses made every later release pass in silence (cold trial, 2026-12-26)."""
    bad = _files(tmp_path, command("'nothing'"), cases=[LIST, MINE])
    last = tmp_path / "last.json"
    rc, old = _all(capsys, "--jobs", _jobs(tmp_path, bad))
    assert rc == 1
    last.write_text(json.dumps(old))
    for name in ([], ["pack"]):
        assert cli.main(["job", *name, "--jobs", _jobs(tmp_path, bad), "--generate", "0", "--json", "--against", str(last)]) == 0
        got = capsys.readouterr()
        json.loads(got.out)   # the report on stdout stays plain JSON
        assert "nothing new gets through, but 1 known mistake(s) still do" in got.err
    ok = tmp_path / "ok.jsonl"
    ok.write_text(_ok(old["jobs"][0]["report"], "mine", "2026-01-02"))
    assert cli.main(["job", "--jobs", _jobs(tmp_path, {**bad, "accepted": str(ok)}), "--generate", "0", "--json"]) == 0
    assert "1 you accepted still do" in capsys.readouterr().err
    good = _files(tmp_path, command(GOOD), cases=[LIST, MINE])
    assert cli.main(["job", "--jobs", _jobs(tmp_path, good), "--generate", "0", "--json"]) == 0
    assert "gets through" not in capsys.readouterr().err


def test_the_wrong_python_is_named(command, tmp_path):
    spec = _files(tmp_path, command(code="import no_such_module_here\n" + HONEST), cases=[LIST, MINE])
    with pytest.raises(ValueError, match="the Python your own code runs in"):
        job.one(spec)
