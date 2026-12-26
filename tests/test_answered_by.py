"""A verdict says when a model other than the one asked for gave some of the answers."""
import json

import pytest

from margin_referee import cli, decide, endpoints, receipt


@pytest.mark.parametrize("asked,answered,same", [
    ("anthropic/claude-opus-5.6", "claude-opus-5-6", True),
    ("openai/gpt-6", "openai/gpt-6-2026-05-01", True),
    ("deepseek/deepseek-v4-flash", "deepseek/deepseek-v4-flash-0731", True),
    ("z-ai/glm-5.3:free", "z-ai/glm-5.3", True),
    ("google/gemini-3-flash", "google/gemini-3-flash-001", True),
    ("claude-sonnet-5", "claude-sonnet-5-v2@20261022", True),
    ("anthropic/claude-opus-5.6", "anthropic/claude-opus-5.5", False),
    ("ft:gpt-6-mini:org::abc", "ft:gpt-6-mini:org::zzz", False),
    ("llama3:8b", "llama3:70b", False),
    ("deepseek/deepseek-v4-flash-0731", "deepseek/deepseek-v4-flash-1214", False),
])
def test_a_spelling_is_not_another_model_and_an_older_one_is(asked, answered, same):
    assert endpoints.same_model(asked, answered) is same


def _replay(tmp_path, monkeypatch, capsys, stand_in):
    cases = tmp_path / "cases.jsonl"
    cases.write_text("\n".join(json.dumps({"id": f"c{i}", "input": f"q{i}", "check": "contains",
                                           "expected": "ok"}) for i in range(120)))
    seen = {"n": 0}

    def post(url, headers, body, timeout):
        model = body["model"]
        if model == "anthropic/claude-opus-5.6":
            seen["n"] += 1
            if stand_in and seen["n"] % 10 == 0:
                model = "anthropic/claude-opus-5.5"
        return {"model": model, "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0.00001}}
    monkeypatch.setattr(endpoints, "_post", post)
    monkeypatch.setattr(endpoints, "credit_left", lambda *a, **k: None)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(cli.replay, "LEDGER", tmp_path / "ledger.json")
    monkeypatch.chdir(tmp_path)
    cli.main(["replay", str(cases), "--baseline", "anthropic/claude-opus-5.5",
              "--candidate", "anthropic/claude-opus-5.6", "--cap", "1",
              "--receipt", str(tmp_path / "r.json")])
    return capsys.readouterr()


def test_the_verdict_names_a_stand_in_and_says_nothing_without_one(tmp_path, monkeypatch, capsys):
    got = _replay(tmp_path, monkeypatch, capsys, stand_in=True)
    assert '"answered_by_another_model"' in got.out and "claude-opus-5.5" in got.err
    said = receipt.decode(json.loads((tmp_path / "r.json").read_text()))["predicate"]
    assert said["answeredByAnotherModel"] == {"candidate": {"anthropic/claude-opus-5.5": 12}}
    assert "another model answered 12 of the candidate's calls" in got.err
    v = json.loads(got.out)      # the stand-in is the baseline itself: 12 cases compared it with itself
    assert v["decision"] == "not_enough_evidence" and v["answer"] == "too close to call" and not v["promoted"]
    assert "compared it with itself" in v["why"] and said["decision"] == "not_enough_evidence"
    clean = _replay(tmp_path, monkeypatch, capsys, stand_in=False)
    assert "answered_by" not in clean.out and "another model" not in clean.err


@pytest.mark.parametrize("asked", ["openrouter/auto", "~anthropic/claude-opus-latest"])
def test_a_router_or_alias_is_not_compared(asked):
    ep = endpoints.parse({"kind": "openrouter", "model": "a/b", "api_key": "k" * 20})
    object.__setattr__(ep, "model", asked)
    chat = type("Chat", (), {"answered": ["openai/gpt-6"]})
    assert endpoints.answered_by_others(ep, chat) == {}


def test_only_the_other_side_s_model_takes_a_holds_up_away():
    def go(others, base="a/old", cand="a/new", decision="ship"):
        return decide.answered({"decision": decision, "promoted": True}, others, base, cand)["decision"]
    assert go({"baseline": {"a/new-20261201": 3}}) == "not_enough_evidence"     # the old name leads to the new model
    assert go({"baseline": {"a/third": 3}}) == "ship"                           # said, and not our trap
    assert go({"baseline": {"a/new": 3}}, cand="a/old") == "ship"               # a prompt change: one model by design
    assert go({"baseline": {"a/new": 3}}, decision="do_not_ship") == "do_not_ship"


def test_nothing_from_the_holds_up_is_left_beside_the_withheld_answer():
    v = {"decision": "ship", "promoted": True, "cost": "cheaper", "plan": {"summary": "enough to show it holds"},
         "quality_gap": {"worst_case_points": -2.5}, "settle": {"x": 1}, "changed_cases": {"y": 1}}
    v = decide.answered(v, {"baseline": {"a/new": 120}}, "a/old", "a/new")
    assert "enough to show" not in json.dumps(v) and not v["quality_gap"] and v["cost"] == "unknown"
    assert v["next"].startswith("Compare with answers saved")


def test_a_deployment_the_customer_named_is_a_host_change_not_a_redirect():
    v = decide.answered({"decision": "ship"}, {"candidate": {"gpt-4o-2024-08-06": 9}}, "openai/gpt-4o", "my-deploy", ("candidate",))
    assert v["decision"] == "ship"
