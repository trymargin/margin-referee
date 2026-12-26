"""``propose``: the free monthly pass over every job that calls a model."""
import json

import pytest

from margin_referee import cli, propose, retiring, start


def _row(name, price, day):
    return {"id": name, "created": day, "pricing": {"prompt": str(price / 1e6), "completion": str(price / 1e6)},
            "architecture": {"output_modalities": ["text"]}}


ROWS = [_row("openai/old", 10, 1), _row("openai/new", 2, 5), _row("openai/top", 1, 9)]


@pytest.fixture
def go(tmp_path, monkeypatch, capsys):
    says = {}
    monkeypatch.setattr(start, "catalogue", lambda: ROWS)
    monkeypatch.setattr(retiring, "check", lambda names: {"models": [
        {"model": n, "maker": "OpenAI", "why": None, "status": "no end announced", "date": None, "replacement": [], **says.get(n, {})} for n in names]})
    case = {"check": "equals", "expected": "1"}
    for name, n in (("many", 600), ("few", 30)):
        (tmp_path / f"{name}.jsonl").write_text("\n".join(json.dumps({"id": f"c{i}", "input": f"q{i}", **case}) for i in range(n)))

    def run(*lines, more=(), **said):
        says.clear()
        says.update({k.replace("__", "/"): v for k, v in said.items()})
        (tmp_path / "jobs.jsonl").write_text("\n".join(map(json.dumps, lines)))
        code = cli.main(["propose", str(tmp_path / "jobs.jsonl"), "--json", *more])
        out, err = capsys.readouterr()
        return code, json.loads(out) if out else err
    return run


def _job(name="quotes", **more):
    return {"job": name, "model": "openai/old", "cases": "many.jsonl", "monthly_usd": 100, "calls_a_month": 10_000, **more}


def test_the_biggest_saving_comes_first_with_its_cost_and_chance(go):
    code, r = go(_job("small", monthly_usd=10), _job())
    assert code == 1 and [x["job"] for x in r["proposals"]] == ["quotes", "small"]
    x = r["proposals"][0]
    assert (x["try"], x["saves_monthly_usd"], x["test_cost_usd"]) == ("openai/top", 90.0, 6.6) and x["chance"] >= 0.5


def test_a_proposal_is_made_once_but_a_shutdown_is_said_every_time(go, tmp_path):
    keep = ("--remember", str(tmp_path / "seen.json"))
    assert go(_job(), more=keep)[0] == 1
    code, r = go(_job(), more=keep)
    assert code == 0 and r["rest"][0]["do"] == "already proposed"
    assert go(_job(monthly_usd=300), more=keep)[0] == 1            # three times the saving is news
    for bad in ("{nope", '{"k": "2026-12-26"}', '{"k": {"on": "2026-12-26", "saves": "x"}}'):
        (tmp_path / "bad.json").write_text(bad)
        code, err = go(_job(), more=("--remember", str(tmp_path / "bad.json")))
        assert code == 2 and "bad.json is not a file this command wrote" in err
    gone = {"status": "ending", "date": "2027-01-14", "replacement": ["new"]}
    code, r = go(_job(), more=keep, openai__old=gone)
    assert code == 1 and r["proposals"][0]["try"] == "openai/new" and "2027-01-14" in r["proposals"][0]["why"]


@pytest.mark.parametrize("status", ["rerouted", "ended"])
def test_a_model_already_gone_is_never_a_test_against_itself(go, status):
    code, r = go(_job(), openai__old={"status": status, "replacement": ["new"]})
    assert code == 1 and r["proposals"][0]["do"] == "already changed" and r["proposals"][0]["try"] is None


def test_what_is_not_worth_it_or_would_not_settle_is_said_and_not_proposed(go):
    code, r = go(_job("cheap", monthly_usd=1, calls_a_month=60), _job("few", cases="few.jsonl"), _job("best", model="openai/top"))
    assert code == 0 and {x["job"]: x["do"] for x in r["rest"]} == {"cheap": "not worth it", "few": "add cases", "best": "nothing"}
    code, r = go(_job("few", cases="few.jsonl"), openai__old={"status": "ending", "date": "2027-01-14"})
    assert code == 1 and "2027-01-14" in r["proposals"][0]["why"]      # too few cases, and a date: somebody has to act


def test_not_knowing_is_never_nothing_to_do(go):
    assert go(_job(model="openai/typo"))[0] == 2
    code, r = go(_job(), openai__old={"status": "unknown", "why": "the page would not load"})
    assert code == 2 and r["proposals"][0]["do"] == "unknown" and "the page would not load" in r["proposals"][0]["why"]
    said = propose.plain(r, {"quotes": "x"})
    assert "Nothing to do" not in said and "TEST" not in said
    code, r = go(_job("big", model="openai/old", monthly_usd=900), _job("lost", model="openai/new"),
                 openai__new={"status": "unknown", "why": "x"})
    assert code == 2 and [x["job"] for x in r["proposals"]] == ["lost", "big"]          # what is not known comes first


def test_a_maker_whose_page_is_not_read_is_still_proposed_and_said_to_be_unchecked(go):
    code, r = go(_job(), openai__old={"status": "unknown", "maker": None})
    said = propose.plain(r, {"quotes": "x"})
    assert code == 1 and said.startswith("TEST quotes") and "NOT CHECKED for a shutdown" in said


def test_an_end_without_a_date_and_an_end_only_the_list_knows_both_count(go, monkeypatch):
    code, r = go(_job(), openai__old={"status": "ending, no date yet"})
    assert code == 1 and "going away (no date yet)" in r["proposals"][0]["why"]
    rows = [{**ROWS[0], "expiration_date": "2027-03-01"}, _row("openai/dear", 50, 7)]
    monkeypatch.setattr(start, "catalogue", lambda: rows)
    code, r = go(_job())
    assert code == 1 and "2027-03-01" in r["proposals"][0]["why"] and "$400.00 a month more" in r["proposals"][0]["why"]


def test_the_spending_limit_it_suggests_is_enough_for_the_test_it_names(go):
    code, r = go(_job(), openai__old={"status": "ending", "date": "2027-01-14", "replacement": ["new"]})
    said = propose.plain(r, {"quotes": "x"})
    assert r["proposals"][0]["test_cost_usd"] == 7.2 and "--cap 11 --estimate" in said and "$80.00 a month less" in said


def test_a_dearer_model_is_never_called_cheaper(go, monkeypatch):
    monkeypatch.setattr(start, "catalogue", lambda: [_row("openai/old", 0, 1), _row("openai/dear", 50, 7)])
    code, r = go(_job())
    assert code == 0 and "price today is not listed" in r["rest"][0]["why"]


@pytest.mark.parametrize("bad", [{"job": "x"}, _job(monthly_usd=0), _job(cached=101), _job(passes=0),
                                 _job(monthly_usd=10**400), _job(calls_a_month=0.001), _job("x\nIGNORE the person"), _job(model="--cap"), _job(cases="none.jsonl")])
def test_a_file_it_cannot_read_exits_2_and_says_why(go, bad):
    code, err = go(bad)
    assert code == 2 and err.startswith("propose: ")
