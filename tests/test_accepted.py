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
