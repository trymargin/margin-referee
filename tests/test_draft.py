"""draft-tool-cases on the shapes a trace export actually has (MAR-2406)."""
import json

import pytest

from margin_referee import draft

TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}}}}}]
CALL = {"id": "c1", "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}


def _run(*rows):
    return draft.draft(TOOLS, "\n".join(json.dumps(r) for r in rows))


def test_a_chat_log_call_becomes_a_case_and_its_answer_leaves_the_input():
    r = _run({"messages": [{"role": "user", "content": "weather in Paris?"},
                           {"role": "assistant", "content": None, "tool_calls": [CALL]}]})
    (case,) = r["cases"]
    assert case["expected"] == "name=get_weather;args.city=Paris"
    assert [m["role"] for m in case["input"]] == ["user"]


def test_a_langfuse_generation_output_is_read():
    r = _run({"input": [{"role": "user", "content": "weather in Paris?"}],
              "output": {"role": "assistant", "tool_calls": [CALL]}})
    assert [c["expected"] for c in r["cases"]] == ["name=get_weather;args.city=Paris"]


def test_an_openai_response_choice_is_read():
    r = _run({"messages": [{"role": "user", "content": "weather in Paris?"}],
              "choices": [{"message": {"role": "assistant", "tool_calls": [CALL]}}]})
    assert len(r["cases"]) == 1


def test_a_trailing_assistant_turn_with_no_call_stays_for_review():
    r = _run({"messages": [{"role": "user", "content": "hi"},
                           {"role": "assistant", "content": "hello"}]})
    assert r["cases"] == [] and r["review"][0]["needs_review"] .startswith("the log records no called tool")


def test_a_logged_reply_with_no_call_outranks_an_old_call_in_the_history():
    r = _run({"messages": [{"role": "user", "content": "weather in Paris?"},
                           {"role": "assistant", "tool_calls": [CALL]}],
              "output": {"role": "assistant", "content": "hi"}})
    assert r["cases"] == [] and [m["role"] for m in r["review"][0]["input"]] == ["user"]


def test_a_top_level_call_still_strips_the_answer_turn():
    r = _run({"tool": "get_weather", "args": {"city": "Paris"},
              "messages": [{"role": "user", "content": "weather in Paris?"},
                           {"role": "assistant", "tool_calls": [CALL]}]})
    assert [m["role"] for m in r["cases"][0]["input"]] == ["user"]


def test_a_log_that_says_no_tool_was_called_becomes_a_case_that_expects_none():
    from margin_referee import cases
    said = {"role": "assistant", "content": "You are welcome."}
    r = _run({"request": "thanks!", "tool_calls": []},
             {"input": [{"role": "user", "content": "thanks!"}],
              "output": {**said, "tool_calls": []}},
             {"request": "thanks!", "tool_calls": None},            # nothing recorded
             {"input": [{"role": "user", "content": "thanks!"}], "output": said})
    assert [c["check"] for c in r["cases"]] == ["no-tool-call"] * 2 and len(r["review"]) == 2
    got = cases.parse("\n".join(map(json.dumps, r["cases"])))
    assert len(got.cases) == 2 and not got.ungraded
    c, call = got.cases[0], [{"function": {"name": "refund", "arguments": "{}"}}]
    assert cases.grade("You are welcome.", c, []) and not cases.grade("", c, call)
    with pytest.raises(ValueError):                                # the reply does not say
        cases.grade("You are welcome.", c, None)
    bare = cases.parse(json.dumps({"id": "x", "input": "hi", "check": "no-tool-call"}))
    assert not bare.cases and "offers no tools" in bare.ungraded[0][1]
