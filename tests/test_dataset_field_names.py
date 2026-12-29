"""`fit` and `replay` read a question and its right answer under the names datasets use for them."""
import json

import pytest

from margin_referee import cases


def one(row):
    got = cases.parse(json.dumps(row))
    return got.cases[0] if got.cases else got.ungraded[0][1]


@pytest.mark.parametrize("row", [
    {"question": "2+2?", "expected": "4", "answer": "what a model said"},
    {"prompt": "2+2?", "ground_truth": 4, "output": "five"},
    {"query": "2+2?", "expected_output": "4"},
    {"messages": [{"role": "user", "content": "2+2?"}], "ideal": "4"},
    {"input": "2+2?", "output": "4"},   # as before
])
def test_the_common_names_mean_the_same_case(row):
    c = one({"id": "a", **row})
    assert (c.id, c.messages, c.check, c.value) == (
        "a", [{"role": "user", "content": "2+2?"}], "equals", "4")


@pytest.mark.parametrize("row", [
    {"question": "2+2?", "answer": "4"}, {"question": "2+2?", "answer": "4", "model": "old", "latency": 0.4},
    {"prompt": "2+2?", "answer": "4", "pass": True}, {"prompt": "2+2?", "output": "4"},
    {"prompt": "2+2?", "completion": "4"}, {"prompt": "2+2?", "response": "4"}])
def test_what_a_model_may_have_said_is_asked_about_and_never_taken_as_right(row):
    assert "is the right answer, and not what a model said" in one(row)


def test_a_question_that_is_written_as_input_wins():
    assert one({"input": "x", "question": "y", "expected": "4"}).messages[0]["content"] == "x"


@pytest.mark.parametrize("row", [
    {"question": "why?", "ideal": "word " * 60}, {"question": "", "ideal": "4"}, {"ideal": "4"}, {"question": "x"}])
def test_a_long_answer_and_a_missing_half_are_not_guessed(row):
    assert isinstance(one(row), str)
