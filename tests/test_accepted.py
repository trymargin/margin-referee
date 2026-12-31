"""`accepted`: what an accepted answer cost, and how often a person changed one."""
import json

import pytest

from margin_referee import accepted, cli


def log(tmp_path, *rows):
    p = tmp_path / "d.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(p)


def row(id, decision="approved", cost=0.01, **more):
    return {"id": id, "decision": decision, **({} if cost is None else {"cost_usd": cost}), **more}


def numbers(tmp_path, capsys, *rows, shop=()):
    code = cli.main(["accepted", log(tmp_path, *rows), "--json", *shop])
    return code, json.loads(capsys.readouterr().out or "null")


def test_rejected_answers_are_paid_for_by_the_accepted_ones(tmp_path, capsys):
    code, r = numbers(tmp_path, capsys, row("a"), row("b", "edited"), row("c", "rejected", 0.04))
    assert code == 0 and r["accepted"] == 2 and r["cost_per_accepted_usd"] == pytest.approx(0.03)
    assert r["changed_or_rejected"] == 2 and r["read_by_a_person"] == 3


def test_fields_of_one_answer_count_once_by_their_worst_and_add_their_costs(tmp_path, capsys):
    _, r = numbers(tmp_path, capsys, row("p/total", "edited", answer="p"), row("p/date", answer="p"),
                   row("q/total", "rejected", answer="q"), row("q/date", "edited", answer="q"))
    assert (r["answers"], r["accepted_after_a_change"], r["rejected"]) == (2, 1, 1)
    assert r["cost_per_accepted_usd"] == pytest.approx(0.04)


def test_one_tap_for_many_is_accepted_but_not_read(tmp_path, capsys):
    path = log(tmp_path, row("a", batch=True), row("b", batch=True), row("c", "edited"))
    assert cli.main(["accepted", path]) == 0
    out = capsys.readouterr().out
    assert "3 of 3 answers were accepted" in out and "1 of the 1 they read" in out
    assert "2 went through in a tap that approved many" in out


def test_a_hole_in_one_answers_cost_makes_it_a_floor(tmp_path, capsys):
    half = [row("p/a", answer="p", cost=0.5), row("p/b", answer="p", cost=0.5), row("p/c", answer="p", cost=None)]
    assert numbers(tmp_path, capsys, *half)[1]["cost_is_a_floor"] is True
    assert numbers(tmp_path, capsys, *half[1:])[1]["cost_is_a_floor"] is False   # one line may carry it all


@pytest.mark.parametrize("x,said", [(4.156, "$4.16"), (0.3, "$0.30"), (0.0175, "$0.018"), (0.0000124, "$0.000012"),
                                    (0.99996, "$1.00"), (0, "$0"), (1234.5, "$1,234.50")])
def test_money_reads_like_money(x, said):
    assert accepted.money(x) == said


def test_a_missing_cost_makes_it_a_floor_and_none_at_all_makes_it_unknown(tmp_path, capsys):
    cli.main(["accepted", log(tmp_path, row("a"), row("b", cost=None))])
    out = capsys.readouterr().out
    assert "cost at least $0.0050" in out and "Answers with a cost missing: 1." in out
    cli.main(["accepted", log(tmp_path, row("a", cost=None))])
    assert "not known, no answer carries a cost" in capsys.readouterr().out
    cli.main(["accepted", log(tmp_path, row("a", "rejected"))])
    assert "not known, none was accepted" in capsys.readouterr().out


def test_two_customers_are_never_one_number(tmp_path, capsys):
    rows = [row("a", shop="s1"), row("a", "rejected", shop="s2")]
    assert cli.main(["accepted", log(tmp_path, *rows)]) == 2
    assert "Name one with --shop" in capsys.readouterr().err
    code, r = numbers(tmp_path, capsys, *rows, shop=("--shop", "s1"))
    assert code == 0 and r["answers"] == 1 and r["accepted"] == 1
    assert cli.main(["accepted", log(tmp_path, *rows), "--shop", "s3"]) == 2


@pytest.mark.parametrize("bad", [{"id": "a"}, {"id": "a", "decision": "maybe"}, {"decision": "approved"},
                                 row("a", cost=-1), row("a", cost="0.01"), row("a", cost=True), [1],
                                 row("a", cost=1e308), row("a", at="yesterday"), row("a", "edited", batch=True)])
def test_a_line_it_cannot_count_stops_it_by_number(bad, tmp_path, capsys):
    assert cli.main(["accepted", log(tmp_path, row("ok"), bad)]) == 2
    said = capsys.readouterr()
    assert not said.out and "line 2" in said.err


def test_the_range_is_the_known_one():
    low, high = accepted.between(2, 4)
    assert (round(low, 2), round(high, 2)) == (0.15, 0.85) and accepted.between(0, 10)[0] == 0


def test_a_decision_undone_and_made_again_counts_once_as_it_ended(tmp_path, capsys):
    _, r = numbers(tmp_path, capsys, row("a", "rejected", 0.02), row("a", "edited", 0.02), row("b", cost=0.02))
    assert (r["answers"], r["rejected"], r["accepted_after_a_change"]) == (2, 0, 1)
    assert r["spent_usd"] == pytest.approx(0.04)
    # a log that is not in order: the date decides, not the place in the file
    _, r = numbers(tmp_path, capsys, row("a", at="2027-01-09"), row("a", "rejected", at="2027-01-08"))
    assert r["accepted_as_they_were"] == 1 and r["rejected"] == 0


def test_lines_with_no_id_are_never_taken_for_each_other(tmp_path, capsys):
    a, b = {"answer": "p", "decision": "edited", "cost_usd": 0.01}, {"answer": "p", "decision": "approved", "cost_usd": 0.02}
    _, r = numbers(tmp_path, capsys, a, b)
    assert r["accepted_after_a_change"] == 1 and r["spent_usd"] == pytest.approx(0.03)


def test_an_answer_made_again_costs_its_total_whatever_the_order(tmp_path, capsys):
    for rows in ([row("a", "rejected", 0.02, at="2027-01-01"), row("a", cost=0.05, at="2027-01-02")],
                 [row("a", cost=0.05, at="2027-01-01"), row("a", cost=None, at="2027-01-02")]):
        assert numbers(tmp_path, capsys, *rows)[1]["spent_usd"] == pytest.approx(0.05)


@pytest.mark.parametrize("first,second,newest", [
    ("2027-01-08", None, 2), (None, "2027-01-08", 2), ("2027-01-09", "2027-01-08", 1), ("2027-01-08", "2027-01-08", 2),
    ("2027-01-08T10:00:00-05:00", "2027-01-08T14:00:00Z", 1), ("2027-01-08T14:00:00Z", "2027-01-08T10:00:00-05:00", 2),
    ("2027-01-08T18:00:00", "2027-01-08", 2), ("2027-01-08T18:00:00", "2027-01-08T09:00:00Z", 2)])
def test_which_of_two_decisions_is_the_newer(first, second, newest, tmp_path, capsys):
    """Kept wrong, a refusal is lost and the number flatters."""
    rows = [row("a", "rejected", at=first), row("a", at=second)]
    assert numbers(tmp_path, capsys, *rows)[1]["rejected"] == (newest == 1)


def test_two_fields_that_share_an_id_are_two_lines_not_a_second_decision(tmp_path, capsys):
    _, r = numbers(tmp_path, capsys, row("p", "edited", field="total"), row("p", field="date"))
    assert r["accepted_after_a_change"] == 1 and r["spent_usd"] == pytest.approx(0.02)


def said(tmp_path, capsys, *rows):
    assert cli.main(["accepted", log(tmp_path, *rows)]) == 0
    return capsys.readouterr().out


def test_reading_time_is_the_usual_one_the_total_and_how_many_had_one(tmp_path, capsys):
    rows = [row("a", review_seconds=20), row("b", "edited", review_seconds=100), row("c", "rejected", review_seconds=30), row("d")]
    _, r = numbers(tmp_path, capsys, *rows)
    assert (r["usual_review_seconds"], r["review_minutes"], r["answers_with_review_time"]) == (30, 2.5, 3)
    assert "Reading usually took 30 seconds an answer, 2.5 minutes in all, for the 3 of 4 with a time." in said(tmp_path, capsys, *rows)


def test_no_times_are_not_known_and_an_old_log_reads_as_before(tmp_path, capsys):
    _, r = numbers(tmp_path, capsys, row("a"))
    assert r["review_minutes"] is None and r["usual_review_seconds"] is None and r["help_minutes"] is None
    out = said(tmp_path, capsys, row("a"))
    assert "Reading" not in out and "helping" not in out


def test_a_share_on_some_fields_only_is_a_hole_and_not_a_time(tmp_path, capsys):
    three = [row("p/a", answer="p", review_seconds=10), row("p/b", answer="p", review_seconds=10), row("p/c", answer="p")]
    assert numbers(tmp_path, capsys, *three)[1]["review_minutes"] is None
    assert numbers(tmp_path, capsys, *three[1:])[1]["usual_review_seconds"] == 10   # one line may carry it all
    assert numbers(tmp_path, capsys, *three[:2])[1]["usual_review_seconds"] == 20


def test_a_very_long_look_is_counted_and_asked_about(tmp_path, capsys):
    out = said(tmp_path, capsys, row("a", review_seconds=900), row("b", review_seconds=28800))
    assert "495 minutes in all" in out and "1 took over 15 minutes, 480 minutes of that: was somebody there all the time?" in out


def test_nobody_read_a_batch_so_its_time_is_left_out(tmp_path, capsys):
    assert numbers(tmp_path, capsys, row("a", batch=True, review_seconds=5))[1]["review_minutes"] is None


def test_decided_again_keeps_the_highest_time_and_help_in_any_order(tmp_path, capsys):
    for rows in ([row("a", review_seconds=30, help_minutes=12), row("a", "edited")],
                 [row("a", "edited", at="2027-01-09"), row("a", at="2027-01-08", review_seconds=30, help_minutes=12)]):
        _, r = numbers(tmp_path, capsys, *rows)
        assert (r["usual_review_seconds"], r["help_minutes"], r["accepted_after_a_change"]) == (30, 12, 1)


def test_help_counts_for_every_answer_and_zero_is_a_time(tmp_path, capsys):
    _, r = numbers(tmp_path, capsys, row("a", batch=True, help_minutes=12), row("b", help_minutes=0), row("c"))
    assert (r["help_minutes"], r["answers_with_help_time"]) == (12, 2)


@pytest.mark.parametrize("key", ["cost_usd", "review_seconds", "help_minutes"])
@pytest.mark.parametrize("bad", [-1, True, "5", float("nan"), 1e10])
def test_an_amount_that_makes_no_sense_is_refused(tmp_path, capsys, key, bad):
    assert cli.main(["accepted", log(tmp_path, {**row("a"), key: bad})]) == 2
    assert f'line 1: "{key}" must be' in capsys.readouterr().err


@pytest.mark.parametrize("n,text", [(0, "0 seconds"), (1, "1 second"), (59.4, "59 seconds"), (59.6, "1 minute"),
                                    (150, "2.5 minutes"), (600, "10 minutes"), (598, "10 minutes"), (7500, "125 minutes")])
def test_times_read_like_times(n, text):
    assert accepted.spell(n) == text


def test_a_hole_in_the_help_makes_it_at_least(tmp_path, capsys):
    holes = [row("a/x", answer="a", help_minutes=5), row("a/y", answer="a"), row("a/z", answer="a", help_minutes=5)]
    assert "Your side spent at least 10 minutes helping" in said(tmp_path, capsys, *holes)
    assert "Your side spent 5 minutes helping" in said(tmp_path, capsys, *holes[:2])   # one line may carry it all
