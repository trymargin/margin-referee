"""OpenAI's newer models refuse settings gpt-4o took. Until 0.1.35 a replay straight at OpenAI or
Azure sent ``max_tokens`` and ``temperature: 0``. gpt-6-luna, the replacement OpenAI names for
gpt-4o, refuses both with HTTP 400, so the smoke case would fail and nothing would run."""
import pytest

from margin_referee import endpoints

# OpenAI's own words. The tools one is from a recorded response (pydantic-ai's test cassette for
# gpt-6-luna, 2026-11-24); the other two are quoted in OpenAI's and SDK users' error reports.
MAX = "Unsupported parameter: 'max_tokens' is not supported with this model. Use " \
      "'max_completion_tokens' instead."
TEMP = "Unsupported value: 'temperature' does not support 0 with this model. Only the default " \
       "(1) value is supported."
TEMP2 = "Unsupported parameter: 'temperature' is not supported with this model."
TOOLS = "Function tools with reasoning_effort are not supported for gpt-6-luna in " \
        "/v1/chat/completions. To use function tools, use /v1/responses or set reasoning_effort " \
        "to 'none'."


def _ep(name="gpt-6-luna"):
    return endpoints.Endpoint("azure_openai", "https://x.example/chat", name, 1.0, 2.0, {})


class Luna:
    """Answers the way OpenAI does: one refusal at a time, then the call."""

    def __init__(self, temp=TEMP):
        self.bodies, self.temp = [], temp

    def __call__(self, url, headers, body, timeout=0):
        self.bodies.append(body)
        reasons = body.get("reasoning_effort") != "none"
        for bad, said in (("max_tokens" in body, MAX),
                          (reasons and "temperature" in body, self.temp),
                          (reasons and bool(body.get("tools")), TOOLS)):
            if bad:
                raise RuntimeError(f"HTTP 400 from the endpoint: {said}")
        return {"model": "gpt-6-luna", "choices": [{"message": {"content": "12"}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1}}


@pytest.mark.parametrize("temp", [TEMP, TEMP2])
def test_a_refused_setting_is_changed_once_and_said(monkeypatch, temp):
    luna, ep = Luna(temp), _ep("our-prod-deployment")  # an Azure name says nothing of the model
    monkeypatch.setattr(endpoints, "_post", luna)
    chat = endpoints.chat_for(ep)
    assert chat([{"role": "user", "content": "7+5"}], max_tokens=50).text == "12"
    assert luna.bodies[-1]["max_completion_tokens"] == 50 and len(luna.bodies) == 3
    chat([{"role": "user", "content": "7+5"}], max_tokens=50)
    assert len(luna.bodies) == 4, "the next call is right the first time"
    said = endpoints.describe(ep)
    assert said["sampling"] == "the model's default (the endpoint refuses temperature 0)"
    assert said["adjusted"] == ["max_completion_tokens instead of max_tokens", "no temperature"]


def test_a_tool_case_turns_reasoning_off_and_says_so(monkeypatch):
    luna, ep = Luna(), _ep()
    monkeypatch.setattr(endpoints, "_post", luna)
    chat = endpoints.chat_for(ep)
    chat([{"role": "user", "content": "x"}], tools=[{"type": "function"}])
    assert luna.bodies[-1]["reasoning_effort"] == "none"
    chat([{"role": "user", "content": "x"}])
    assert "reasoning_effort" not in luna.bodies[-1], "a case with no tools keeps its reasoning"
    chat([{"role": "user", "content": "x"}], tools=[{"type": "function"}])
    assert luna.bodies[-1]["temperature"] == 0, "the same request before and after a plain case"
    said = endpoints.describe(ep)
    assert endpoints.TOOLS_OFF in said["adjusted"]
    assert said["sampling"].endswith("; temperature 0 for tool calls")


@pytest.mark.parametrize("said", [
    "HTTP 400 from the endpoint: Invalid value for 'max_tokens': must be at most 4096.",
    "HTTP 400 from the endpoint: Input too long: \"" + TEMP + MAX + "\"",
    "HTTP 400 from the endpoint: Tool calling requires the Responses API for gpt-6.2-sol.",
    f"HTTP 500 from the endpoint: {MAX}"])
def test_any_other_refusal_is_raised_as_it_came(monkeypatch, said):
    calls = []

    def post(*a, **k):
        calls.append(1)
        raise RuntimeError(said)
    monkeypatch.setattr(endpoints, "_post", post)
    ep = _ep()
    with pytest.raises(RuntimeError) as e:
        endpoints.chat_for(ep)([{"role": "user", "content": "x"}])
    assert str(e.value) == said and calls == [1] and "adjusted" not in endpoints.describe(ep)


def test_an_endpoint_that_keeps_refusing_stops(monkeypatch):
    calls = []

    def post(*a, **k):
        calls.append(1)
        raise RuntimeError(f"HTTP 400 from the endpoint: {MAX}")
    monkeypatch.setattr(endpoints, "_post", post)
    with pytest.raises(RuntimeError):
        endpoints.chat_for(_ep())([{"role": "user", "content": "x"}])
    assert len(calls) == 2


def test_an_older_model_is_sent_what_it_always_was(monkeypatch):
    sent = []

    def post(url, headers, body, timeout=0):
        sent.append(body)
        return {"choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
    monkeypatch.setattr(endpoints, "_post", post)
    ep = _ep("gpt-4-1")
    endpoints.chat_for(ep)([{"role": "user", "content": "x"}], max_tokens=9)
    assert sent == [{"model": "gpt-4-1", "messages": [{"role": "user", "content": "x"}],
                     "max_tokens": 9, "temperature": 0.0}]
    assert endpoints.describe(ep)["sampling"] == "temperature 0"


def test_the_receipt_and_the_summary_say_a_side_was_sent_differently(monkeypatch, capsys):
    from margin_referee import cli, receipt
    ep = _ep()
    monkeypatch.setattr(endpoints, "_post", Luna())
    endpoints.chat_for(ep)([{"role": "user", "content": "x"}], tools=[{"type": "function"}])
    v = {"decision": "ship", "cases": 100, "why": "w", "candidate_endpoint": endpoints.describe(ep),
         "baseline_endpoint": endpoints.describe(_ep("gpt-4-1"))}

    def predicate(verdict):
        return receipt.statement(verdict, baseline="a", candidate="b", issuer="self",
                                 assurance_level="self-run", verdict_id="1", created_at="t",
                                 cases_digest=None)["predicate"]
    assert predicate(v)["requestAdjustments"] == {"candidate": endpoints.describe(ep)["adjusted"]}
    assert "requestAdjustments" not in predicate({"decision": "ship"})
    cli._report(v)
    assert "Sent to the candidate differently" in capsys.readouterr().err


def test_the_changes_share_one_time_limit(monkeypatch):
    left, t = [], [0.0]
    monkeypatch.setattr(endpoints.time, "monotonic", lambda: t[0])

    def post(url, headers, body, timeout=0):
        left.append(timeout)
        t[0] += 40
        raise RuntimeError(f"HTTP 400 from the endpoint: {MAX if 'max_tokens' in body else TEMP}")
    monkeypatch.setattr(endpoints, "_post", post)
    with pytest.raises(RuntimeError):
        endpoints.chat_for(_ep())([{"role": "user", "content": "x"}], timeout_s=100)
    assert left == [100, 60, 20]
