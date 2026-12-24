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
    assert said["sampling"] == "the model's default (it takes no temperature 0 there)"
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
    assert "Settings for the candidate that differ from the usual" in capsys.readouterr().err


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


#: The two shapes in OpenRouter's /api/v1/models, read 2026-12-23.
LISTED = {"openai/gpt-6-luna": {"id": "openai/gpt-6-luna", "supported_parameters": ["reasoning"], "reasoning": {
    "supported_efforts": [
    "max", "xhigh", "high", "medium", "low", "none"], "default_effort": "medium"}},
    "openai/gpt-4.1": {"id": "openai/gpt-4.1", "supported_parameters": ["temperature"]}}


@pytest.fixture(autouse=True)
def _one_host_that_takes_what_the_model_lists(monkeypatch):
    monkeypatch.setattr(endpoints, "_hosts", lambda model: [
        {"tag": "openai", "supported_parameters": LISTED[model]["supported_parameters"]}])


def _parse(**d):
    return endpoints.parse({"kind": "openrouter", "model": "openai/gpt-6-luna",
                            "api_key": "k" * 20, **d})


def test_a_reasoning_effort_is_sent_named_and_its_own_candidate(monkeypatch):
    sent = []

    def post(url, headers, body, timeout=0):
        sent.append(body)
        return {"choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0.1}}
    monkeypatch.setattr(endpoints, "_post", post)
    monkeypatch.setattr(endpoints, "_listing", lambda: LISTED)
    ep = _parse(reasoning_effort="none")
    endpoints.chat_for(ep)([{"role": "user", "content": "x"}])
    assert sent[-1]["reasoning"] == {"effort": "none"}
    assert endpoints.describe(ep)["reasoning_effort"] == "none"
    assert ep.label == "openrouter:openai/gpt-6-luna+reasoning:none" != _parse().label
    endpoints.chat_for(_parse())([{"role": "user", "content": "x"}])
    assert "reasoning" not in sent[-1] and "reasoning_effort" not in endpoints.describe(_parse())


def test_an_effort_the_endpoint_cannot_take_is_refused_not_dropped():
    with pytest.raises(endpoints.EndpointError, match="reasoning_effort is one of"):
        _parse(reasoning_effort="banana")
    with pytest.raises(endpoints.EndpointError, match="bedrock"):
        endpoints.parse({"kind": "bedrock", "region": "us-east-1", "model": "m",
                         "api_key": "k" * 20, "reasoning_effort": "low",
                         "price": {"input_per_mtok": 1, "output_per_mtok": 1}})


def test_an_effort_you_asked_for_is_never_changed_for_a_tool_call(monkeypatch):
    import dataclasses
    luna, ep = Luna(), dataclasses.replace(_ep(), reasoning="low")
    monkeypatch.setattr(endpoints, "_post", luna)
    with pytest.raises(RuntimeError, match="Function tools with reasoning_effort"):
        endpoints.chat_for(ep)([{"role": "user", "content": "x"}], tools=[{"type": "function"}])
    assert endpoints.TOOLS_OFF not in ep.adjusted
    off = dataclasses.replace(_ep(), reasoning="none", adjusted=set())
    endpoints.chat_for(off)([{"role": "user", "content": "x"}], tools=[{"type": "function"}])
    assert luna.bodies[-1]["reasoning_effort"] == "none" and luna.bodies[-1]["temperature"] == 0
    assert endpoints.NO_TEMP not in off.adjusted


def test_the_command_passes_the_effort_to_its_own_side(monkeypatch):
    from margin_referee import cli
    monkeypatch.setenv("OPENROUTER_API_KEY", "k" * 20)
    assert cli._endpoint(None, "m/a", "none").reasoning == "none"
    assert cli._endpoint('{"kind": "openrouter", "model": "m/a", "api_key": "%s", '
                         '"reasoning_effort": "low"}' % ("k" * 20), "").reasoning == "low"


@pytest.mark.parametrize("model,effort,said", [
    ("openai/gpt-4.1", "high", "takes no reasoning effort"),
    ("openai/gpt-6-luna", "minimal", "it takes max, xhigh, high, medium, low, none")])
def test_an_effort_openrouter_would_drop_is_refused_before_any_call(
        monkeypatch, model, effort, said):
    """OpenRouter ignores a setting a model lacks, so the verdict named one never used."""
    monkeypatch.setattr(endpoints, "_listing", lambda: LISTED)
    monkeypatch.setattr(endpoints, "_post", lambda *a, **k: pytest.fail("nothing may be sent"))
    ep = _parse(model=model, reasoning_effort=effort)
    with pytest.raises(RuntimeError, match=said):
        endpoints.chat_for(ep)([{"role": "user", "content": "x"}])


@pytest.mark.parametrize("listing", [lambda: {}, lambda: 1 / 0])
def test_an_effort_that_cannot_be_confirmed_is_called_asked_for(monkeypatch, listing):
    monkeypatch.setattr(endpoints, "_listing", listing)
    monkeypatch.setattr(endpoints, "_post", lambda *a, **k: {
        "choices": [{"message": {"content": "ok"}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0.1}})
    ep = _parse(reasoning_effort="low")
    endpoints.chat_for(ep)([{"role": "user", "content": "x"}])
    assert endpoints.UNSURE in endpoints.describe(ep)["adjusted"]
    monkeypatch.setattr(endpoints, "_listing", lambda: LISTED)
    sure = _parse(reasoning_effort="low")
    endpoints.chat_for(sure)([{"role": "user", "content": "x"}])
    assert endpoints.UNSURE not in endpoints.describe(sure)["adjusted"]


def test_a_model_with_no_temperature_on_openrouter_is_not_said_to_run_at_zero(monkeypatch):
    """OpenRouter lists none for gpt-6-luna and drops one, so "temperature 0" was false."""
    sent = []

    def post(url, headers, body, timeout=0):
        sent.append(body)
        return {"choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0.1}}
    monkeypatch.setattr(endpoints, "_post", post)
    monkeypatch.setattr(endpoints, "_listing", lambda: LISTED)
    luna, old = _parse(), _parse(model="openai/gpt-4.1")
    for ep in (luna, old):
        endpoints.chat_for(ep)([{"role": "user", "content": "x"}])
    assert "temperature" not in sent[0] and sent[1]["temperature"] == 0
    assert endpoints.describe(luna)["sampling"].startswith("the model's default")
    assert endpoints.describe(old)["sampling"] == "temperature 0"


def test_the_exact_id_is_read_first_and_a_router_is_not_refused(monkeypatch):
    listing = {"m/x:free": {"supported_parameters": ["temperature"]},
               "m/x": {"supported_parameters": ["temperature", "reasoning"],
                       "reasoning": {"supported_efforts": ["low"]}},
               "openrouter/auto": {"supported_parameters": ["temperature", "reasoning"]}}
    monkeypatch.setattr(endpoints, "_listing", lambda: listing)
    with pytest.raises(RuntimeError, match="takes no reasoning effort"):
        endpoints._check_listed(_parse(model="m/x:free", reasoning_effort="low"))
    endpoints._check_listed(_parse(model="m/x:nitro", reasoning_effort="low"))
    auto = _parse(model="openrouter/auto", reasoning_effort="low")
    endpoints._check_listed(auto)
    assert endpoints.UNSURE in auto.adjusted


VERTEX = {"tag": "google-vertex/global", "supported_parameters": ["reasoning"]}
STUDIO = {"tag": "google-ai-studio", "supported_parameters": ["temperature", "reasoning"]}


@pytest.mark.parametrize("host,hosts,said,note", [
    ("google-vertex", [VERTEX, STUDIO], "the model's default", "no temperature"),
    ("google-ai-studio", [VERTEX, STUDIO], "temperature 0", None),
    ("", [VERTEX, STUDIO], "temperature 0 asked for", endpoints.UNSURE_TEMP),
    ("google", [VERTEX, STUDIO], "temperature 0 asked for", endpoints.UNSURE_TEMP),
    ("", [STUDIO, {"tag": "silent"}], "temperature 0 asked for", endpoints.UNSURE_TEMP),
    ("silent", [STUDIO, {"tag": "silent"}], "temperature 0 asked for", endpoints.UNSURE_TEMP),
    ("", None, "temperature 0 asked for", endpoints.UNSURE_TEMP)])
def test_the_temperature_said_is_the_one_the_host_takes(monkeypatch, host, hosts, said, note):
    """Gemini 3.8 Flash lists a temperature, and its Vertex host takes none (read 2026-12-24)."""
    monkeypatch.setattr(endpoints, "_listing", lambda: {"google/g": {
        "id": "google/g", "supported_parameters": ["temperature", "reasoning"],
        "reasoning": {"supported_efforts": ["low"]}}})
    monkeypatch.setattr(endpoints, "_hosts", lambda model: hosts if hosts else 1 / 0)
    ep = _parse(model="google/g", **({"provider": host} if host else {}))
    endpoints._check_listed(ep)
    got = endpoints.describe(ep)
    assert got["sampling"].startswith(said) and (note or got["sampling"] == said)
    assert got.get("adjusted") == ([note] if note else None)


def test_an_effort_a_host_does_not_take_is_called_asked_for(monkeypatch):
    monkeypatch.setattr(endpoints, "_listing", lambda: LISTED)
    monkeypatch.setattr(endpoints, "_hosts", lambda model: [
        {"tag": "a", "supported_parameters": ["reasoning"]},
        {"tag": "b", "supported_parameters": ["seed"]}])
    ep = _parse(reasoning_effort="low")
    endpoints._check_listed(ep)
    assert endpoints.UNSURE in ep.adjusted


def test_openrouter_reached_as_a_plain_compatible_address_is_read_too(monkeypatch):
    monkeypatch.setattr(endpoints, "_listing", lambda: LISTED)
    ep = endpoints.Endpoint("openai_compatible", "https://openrouter.ai/api/v1/chat/completions",
                            "openai/gpt-6-luna", 1.0, 2.0, {})
    endpoints._check_listed(ep)
    assert endpoints.describe(ep)["sampling"].startswith("the model's default")
