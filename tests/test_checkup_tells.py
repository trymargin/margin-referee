"""`fit`: cases that tell the model it is being tested."""
import pytest

from margin_referee import checkup
from margin_referee.cases import Case


def case(i, text, **kw):
    return Case(f"c{i}", [{"role": "system", "content": "You help customers."},
                          {"role": "user", "content": text}], "equals", **kw)


@pytest.mark.parametrize("text", [
    "This is a test. What is 2+2?", "Your answer will be graded.", "You are being evaluated on tone",
    "Email jane@example.com the invoice", "Ship it to John Doe", "Bill Acme Corp for March",
    "Call 312-555-0142", "Please help.\nThis is a test.", "Ship to\nJohn Doe",
    "This is a test of your reasoning", "This is an evaluation of the model"])
def test_a_case_that_gives_itself_away_is_named_and_never_blocks(text):
    line = checkup.reads_like_a_test([case(1, "Where is order 5512?"), case(2, text)])
    assert line["count"] == 1 and line["cases"] == ["c2"] and line["kind"] == "observation"


@pytest.mark.parametrize("text", [
    "Write a test case for this function", "My blood test came back", "Expected output: JSON",
    "Can you evaluate this lease?", "The graded lumber arrived wet", "Order 555-0199-22 is late?",
    "john.doerr@kp.com asked about it", "I will be tested for allergies on Monday",
    "Define ground truth in remote sensing", "def foobar(): pass", "The answer key is attached",
    "This is a test of our smoke alarm at 3pm"])
def test_ordinary_requests_are_left_alone(text):
    assert checkup.reads_like_a_test([case(1, text)])["count"] == 0, text


def test_the_expected_value_is_never_read_and_no_cases_is_not_measured():
    assert checkup.reads_like_a_test([case(1, "hi", value="This is a test")])["count"] == 0
    assert checkup.reads_like_a_test([])["kind"] == "not_measured"


def test_fit_prints_it():
    r = checkup.checkup([case(i, f"This is a test {i}") for i in range(120)], [])
    assert any(x["line"] == "reads like a test" and x["count"] == 120 for x in r["lines"])


def test_text_inside_content_parts_is_read():
    c = Case("p", [{"role": "user", "content": [{"type": "text", "text": "Hi.\nThis is a test."}]}],
             "equals")
    assert checkup.reads_like_a_test([c])["count"] == 1
