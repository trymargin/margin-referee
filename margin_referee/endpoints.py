"""A model endpoint for the replay: OpenRouter, or a model in the team's OWN account (Bedrock,
Vertex AI, Azure OpenAI, any OpenAI-compatible endpoint: a fine-tune, vLLM, a self-hosted
model). One module for margin-referee and the hosted product (release-gate review F14).

⛔ THE CREDENTIAL IS NEVER STORED OR LOGGED. It lives in this object for the replay and is gone
with it; ``__repr__`` hides it, and an HTTP error carries the endpoint's status and body, never
the request headers.
⛔ THE PRICE IS THE TEAM'S, AND IT IS REQUIRED for their own account. It is billed at their own
rate (including any negotiated discount), which nobody else can know. An unpriced candidate would
read as free and win on cost, so ``parse`` refuses one rather than guessing. OpenRouter returns
its billed cost on every answer, so it needs no price.
⭐ CACHED INPUT HAS ITS OWN RATE (MAR-2316). Most providers bill a prompt-cache read at a fraction
of fresh input, so pricing every input token fresh overstates the bill on exactly the workloads
where a change can break caching. ``price.cached_input_per_mtok`` is optional: without it a cached
read is priced as fresh (an upper figure; on a Bedrock reply it now also counts the cache reads
and writes, which older versions left out of the bill), and the reply's own split is still
read, so the cache-hit share is reported either way. When the reply carries no split, it is
"not recorded", never guessed as zero. ``price.cache_write_per_mtok`` is optional too: a provider
that reports cache writes (Bedrock) and bills them at a premium (Anthropic models there, 1.25x
input) is priced at that rate; without it a write is priced as fresh input, a lower figure.
⛔ A CUSTOM URL IS HTTPS AND PUBLIC, and the call goes to the address that was checked. When
Margin's servers make the call, a URL that resolves to a private, loopback or link-local address
would reach into Margin's own network, so it is refused, the connection is pinned to the checked
address (no DNS rebinding), and redirects and proxies are not followed.
"""
from __future__ import annotations

import functools
import http.client
import json
import re
import socket
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Optional

from margin_referee import netguard

KINDS = ("openrouter", "openai_compatible", "azure_openai", "vertex_ai", "bedrock")
OPENROUTER = "https://openrouter.ai/api/v1/chat/completions"
_NAME = re.compile(r"^[A-Za-z0-9._:/@-]{1,200}$")
_SLUG = re.compile(r"^[a-z0-9-]{1,63}$")
_HOST = re.compile(r"^[a-z0-9][a-z0-9/._-]{0,62}$")
TIMEOUT_S = 120


class EndpointError(ValueError):
    """The endpoint description cannot be used; the message says why."""


@dataclass(frozen=True)
class Endpoint:
    kind: str
    url: str
    model: str
    input_per_mtok: float
    output_per_mtok: float
    headers: dict = field(repr=False)
    #: OpenRouter only: the one host (OpenRouter's provider slug) every call must go to.
    host: str = ""
    #: Your rate for a prompt-cache read, USD per million tokens. None: priced as fresh input.
    cached_per_mtok: Optional[float] = None
    #: Your rate for a prompt-cache write, USD per million tokens. None: priced as fresh input.
    cache_write_per_mtok: Optional[float] = None
    #: The reasoning effort every call asks for. Empty: none is sent, so the model's own default.
    reasoning: str = ""
    #: How this endpoint made the replay change its requests (:data:`_ADJUST`), filled as it runs.
    adjusted: set = field(default_factory=set, repr=False, compare=False)
    #: ``{"listed": True}`` once the settings were held against OpenRouter's list.
    confirmed: dict = field(default_factory=dict, repr=False, compare=False)

    @property
    def label(self) -> str:
        """What the verdict and the best-of-N count call this candidate."""
        return f"{self.kind}:{self.model}" + (f"@{self.host}" if self.host else "") + (
            f"+reasoning:{self.reasoning}" if self.reasoning else "")

    def __repr__(self) -> str:  # never the credential
        return f"Endpoint({self.label!r}, {self.url!r})"


def _need(d: dict, key: str, pattern: re.Pattern = _NAME) -> str:
    v = d.get(key)
    if not isinstance(v, str) or not pattern.match(v.strip()):
        raise EndpointError(f"candidate_endpoint.{key} is missing or not a plain name")
    return v.strip()


def _secret(d: dict, key: str) -> str:
    v = d.get(key)
    if not isinstance(v, str) or not v.strip() or len(v) > 8192:
        raise EndpointError(f"candidate_endpoint.{key} is required (it is used for this replay "
                            "only and never stored)")
    return v.strip()


def _public_ip(host: str, port: int) -> str:
    """One address for ``host``, after checking that EVERY address it resolves to is public
    (the shared :mod:`margin_referee.netguard` rule, with its DNS timeout)."""
    try:
        addrs = netguard.addresses(host, port)
    except OSError:
        raise EndpointError(f"candidate_endpoint.base_url: {host} does not resolve")
    if not addrs or not all(netguard.is_global(a) for a in addrs):
        raise EndpointError("candidate_endpoint.base_url resolves to a private address, "
                            "which Margin will not call")
    return addrs[0]


def _public_https(url: str) -> str:
    u = urllib.parse.urlparse(url)
    if u.scheme != "https" or not u.hostname:
        raise EndpointError("candidate_endpoint.base_url must be an https URL")
    _public_ip(u.hostname, u.port or 443)
    return url.rstrip("/")


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """Connects to the address it just checked, so a host cannot pass the check and then resolve
    to a private one (DNS rebinding). The certificate is still checked against the hostname."""

    def connect(self):
        ip = _public_ip(self.host, self.port or 443)
        sock = socket.create_connection((ip, self.port or 443), self.timeout)
        self.sock = self._context.wrap_socket(sock, server_hostname=self.host)


class _PinnedHTTPS(urllib.request.HTTPSHandler):
    def https_open(self, req):
        return self.do_open(_PinnedHTTPSConnection, req, context=ssl.create_default_context())


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect is refused, not followed: urllib would carry the customer's credential header
    to wherever the endpoint points, including an address the check never saw."""

    def redirect_request(self, *args, **kwargs):
        return None


#: No proxy (a tunnel would bypass the pinned connect), no redirects, pinned addresses.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect, _PinnedHTTPS)


#: What OpenRouter accepts (its own refusal lists them, read 2026-12-23). A model may take fewer.
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def parse(d: object) -> Endpoint:
    """An ``Endpoint`` from the tool's ``candidate_endpoint`` object, or ``EndpointError``."""
    if not isinstance(d, dict):
        raise EndpointError("candidate_endpoint is an object")
    kind = d.get("kind")
    if kind not in KINDS:
        raise EndpointError(f"candidate_endpoint.kind is one of {', '.join(KINDS)}")
    effort = d.get("reasoning_effort") or ""
    if effort and effort not in EFFORTS:
        raise EndpointError(f"candidate_endpoint.reasoning_effort is one of {', '.join(EFFORTS)}")
    if effort and kind == "bedrock":  # Converse has no common field for it: refused, never dropped
        raise EndpointError("candidate_endpoint.reasoning_effort is not supported on bedrock yet")
    if kind == "openrouter":  # billed cost comes back on every answer, so no price is needed
        host = d.get("provider") or ""
        if host and not (isinstance(host, str) and _HOST.match(host)):
            raise EndpointError("candidate_endpoint.provider is one OpenRouter provider slug, "
                                "such as deepinfra or together")
        return Endpoint(kind, OPENROUTER, _need(d, "model"), -1.0, -1.0,
                        {"Authorization": "Bearer " + _secret(d, "api_key")}, host,
                        reasoning=effort)
    price = d.get("price") or {}
    try:
        pin, pout = float(price["input_per_mtok"]), float(price["output_per_mtok"])
    except (KeyError, TypeError, ValueError):
        raise EndpointError("candidate_endpoint.price needs input_per_mtok and output_per_mtok "
                            "(USD per million tokens, your own rate): an unpriced candidate "
                            "would read as free")
    if not (0 <= pin < 1000 and 0 <= pout < 1000):
        raise EndpointError("candidate_endpoint.price is USD per million tokens, 0 to 1000")
    pcached = _optional_rate(price, "cached_input_per_mtok", "cached input tokens")
    pwrite = _optional_rate(price, "cache_write_per_mtok", "cache-write tokens")
    if kind == "openai_compatible":
        raw = d.get("base_url")
        url = _public_https(raw.strip() if isinstance(raw, str) and len(raw) < 300 else "")
        url, model = url + "/chat/completions", _need(d, "model")
        headers = {"Authorization": "Bearer " + _secret(d, "api_key")}
    elif kind == "azure_openai":
        res = _need(d, "resource", _SLUG)
        model = _need(d, "deployment")
        ver = _need(d, "api_version") if d.get("api_version") else "2024-10-21"
        url = (f"https://{res}.openai.azure.com/openai/deployments/"
               f"{urllib.parse.quote(model, safe='')}/chat/completions?api-version={ver}")
        headers = {"api-key": _secret(d, "api_key")}
    elif kind == "vertex_ai":
        project, region, model = _need(d, "project", _SLUG), _need(d, "region", _SLUG), \
            _need(d, "model")
        url = (f"https://{region}-aiplatform.googleapis.com/v1/projects/{project}/locations/"
               f"{region}/endpoints/openapi/chat/completions")
        headers = {"Authorization": "Bearer " + _secret(d, "access_token")}
    else:  # bedrock: the Converse API with a Bedrock API key (no request signing needed)
        region, model = _need(d, "region", _SLUG), _need(d, "model")
        url = (f"https://bedrock-runtime.{region}.amazonaws.com/model/"
               f"{urllib.parse.quote(model, safe='')}/converse")
        headers = {"Authorization": "Bearer " + _secret(d, "api_key")}
    return Endpoint(kind, url, model, pin, pout, headers, cached_per_mtok=pcached,
                    cache_write_per_mtok=pwrite, reasoning=effort)


def _optional_rate(price: dict, name: str, what: str) -> Optional[float]:
    """An optional per-token rate from ``price``: None when absent, else USD per million tokens
    in [0, 1000). Anything else is refused, never guessed."""
    rate = price.get(name)
    if rate is None:
        return None
    try:  # a bool is not a rate, though Python reads True as 1.0
        rate = -1.0 if isinstance(rate, bool) else float(rate)
    except (TypeError, ValueError):
        rate = -1.0
    if not 0 <= rate < 1000:
        raise EndpointError(f"candidate_endpoint.price.{name} is USD per million {what}, "
                            "0 to 1000")
    return rate


#: The most a reply may carry; a chat completion is far smaller.
MAX_REPLY_BYTES = 8 * 1024 * 1024


def _read_before(r, end: float) -> bytes:
    """Read the reply in chunks and give up at ``end``. The socket timeout only bounds each read,
    so an endpoint sending a byte at a time could otherwise hold the call indefinitely."""
    out = bytearray()
    while chunk := r.read1(65536):  # read1 returns per recv; read(n) waits for n bytes
        out += chunk
        if time.monotonic() > end:
            raise RuntimeError("the endpoint was still sending when the call's time ran out")
        if len(out) > MAX_REPLY_BYTES:
            raise RuntimeError("the endpoint's reply is larger than a chat completion can be")
    return bytes(out)


def _reason(raw: bytes) -> str:
    """The provider's own error message, long enough to name the cause. OpenRouter puts the
    deciding filter at the END ("ZDR violation (account settings)"), past where a 300-byte cut
    stopped, so a refused host read as a missing model."""
    try:
        msg = (json.loads(raw).get("error") or {}).get("message")
    except (ValueError, AttributeError):
        msg = None
    text = msg if isinstance(msg, str) and msg else raw.decode("utf-8", "replace")
    hint = (" (your account's data policy excludes this host: pick a zero-retention one)"
            if "ZDR violation" in text else "")
    return text[:900] + hint


#: A Claude model id in any seller's spelling (``claude-opus-4-7``, ``anthropic/claude-opus-4.7``,
#: ``us.anthropic.claude-sonnet-5-5-v1:0``, ``claude-3-7-sonnet``): the major and minor version.
#: A minor of three or more digits is a date (``claude-sonnet-4-20250514``), never a version.
_CLAUDE = re.compile(r"claude-(?:[a-z]+-)?(\d{1,2})(?:[-.](\d{1,2})(?!\d))?")


def takes_temperature(model: str) -> bool:
    """False for Claude 4.7 and later, and for Claude Mythos, which refuse a temperature.

    Anthropic's model deprecations page (API parameter deprecations, read 2026-12-20): for
    ``temperature``, ``top_p`` and ``top_k``, "Returns a 400 error. Earlier API versions return it
    when set to a non-default value on Claude 4.7 and later models and Claude Mythos Preview."
    The replay asks for temperature 0, which is not the default, so every case on those models
    came back an HTTP 400 and the replay had no pairs. OpenRouter lists no ``temperature`` for
    them either. Those models run at their own default sampling, which is all production can
    send them, and ``describe`` says so. Any other model keeps temperature 0."""
    m = (model or "").lower()
    if "claude" not in m:
        return True
    if "mythos" in m or "fable" in m:
        return False
    v = _CLAUDE.search(m)
    if not v:
        return True
    return (int(v.group(1)), int(v.group(2) or 0)) < (4, 7)


def _post(url: str, headers: dict, body: dict, timeout: float = TIMEOUT_S) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"content-type": "application/json", **headers})
    budget = min(TIMEOUT_S, timeout)
    end = time.monotonic() + budget
    try:
        with _OPENER.open(req, timeout=budget) as r:
            return json.loads(_read_before(r, end))
    except urllib.error.HTTPError as e:  # the endpoint's answer, never our request headers
        raise RuntimeError(f"HTTP {e.code} from the endpoint: {_reason(e.read(65536))}") from None


def _bedrock_body(messages: list, max_tokens: int, temperature: Optional[float]) -> dict:
    system = [{"text": m["content"]} for m in messages if m.get("role") == "system"]
    msgs = [{"role": m["role"], "content": [{"text": str(m.get("content") or "")}]}
            for m in messages if m.get("role") in ("user", "assistant")]
    config = {"maxTokens": max_tokens}
    if temperature is not None:
        config["temperature"] = temperature
    body = {"messages": msgs, "inferenceConfig": config}
    return {**body, "system": system} if system else body


def _named(model: str) -> str:
    """A model name for comparing: no provider prefix, no routing suffix (``:free``), dots and
    dashes alike. Any other ``:`` part stays: it tells two fine-tunes or two sizes apart."""
    name = re.sub(r":(free|nitro|floor|online|exacto|extended|thinking)$", "", model)
    return name.split("/")[-1].replace(".", "-").lower()


def same_model(asked: str, answered: str) -> bool:
    """Whether two names are one model. A date or build number on ONE of them is the same
    model spelled out (``gpt-6`` answers as ``gpt-6-2026-05-01``); two different ones are two."""
    a, b = _named(asked), _named(answered)
    date = r"(-\d{8}|-\d{4}-\d{2}-\d{2}|-\d{4}|-\d{3}|(-v\d+)?@\d{8})$"
    return a == b or re.sub(date, "", a) == b or a == re.sub(date, "", b)


def others(asked: str, names) -> dict:
    """``{model: answers}`` for the names that are not the model asked for."""
    return dict(Counter(m for m in names if not same_model(asked, m)))


def answered_by_others(ep: Endpoint, chat) -> dict:
    """``{model: calls}`` for the calls another model answered. A provider or router can hand a
    refused or failed call to an older model, and the grade is then not about the model asked for.
    Azure answers with the model behind a deployment's own name, and ``~`` or ``openrouter/``
    asks for whichever model is picked, so none of these is compared; Bedrock names no model."""
    names = list(getattr(chat, "answered", ()))   # a caller's own chat function keeps none
    if not names or ep.kind == "azure_openai" or (
            ep.kind == "openrouter" and ep.model.startswith(("~", "openrouter/"))):
        return {}
    return others(ep.model, names)


#: OpenAI's newer models refuse settings the older ones took, and an Azure deployment has any name
#: its owner chose, so the change is made when the endpoint refuses, never guessed from a name.
#: Each matches the START of the refusal, so a case's own text echoed in an error changes nothing.
TOKENS, NO_TEMP, TOOLS_OFF = ("max_completion_tokens instead of max_tokens", "no temperature",
                              "reasoning off for tool calls")
#: Not a change: an effort nobody could confirm the model takes. It belongs beside them, because
#: it is what a reader of the result has to know about the request.
UNSURE = "reasoning effort asked for, not confirmed"
UNSURE_TEMP = "temperature 0 asked for, not confirmed"
_ADJUST = {
    TOKENS: r"Unsupported parameter: 'max_tokens' .*max_completion_tokens",
    NO_TEMP: r"Unsupported (?:parameter|value): 'temperature' ",
    TOOLS_OFF: r"Function tools with reasoning_effort .*set reasoning_effort to 'none'",
}


@functools.lru_cache(maxsize=1)
def _listing() -> dict:
    return {m["id"]: m for m in _get("https://openrouter.ai/api/v1/models", {})}


@functools.lru_cache(maxsize=256)
def _hosts(model: str) -> list:
    return _get(f"https://openrouter.ai/api/v1/models/{model}/endpoints", {})["endpoints"]


def _each_host(ep: Endpoint, listed: str) -> list:
    """What each host that could answer this endpoint's calls takes: the pinned one (a slug such as
    ``google-vertex`` covers its regions), or every host of the model. Empty for a host that lists
    nothing: it cannot say, so it confirms nothing."""
    return [set(h.get("supported_parameters") or []) for h in _hosts(listed)
            if not ep.host or f"{h.get('tag')}/".lower().startswith(ep.host.lower() + "/")]


def _check_listed(ep: Endpoint) -> None:
    """Hold the settings against OpenRouter's own list, once, before the first call. OpenRouter
    drops a setting a model lacks without saying so, and the verdict would then name one that was
    never used. So a missing temperature is left out and said, and an effort the model does not
    take is refused. A list that cannot be read, or cannot say, refuses nothing: the setting is then
    reported as asked for only. So is one that only some of the hosts take: on 2026-12-24 nine
    models listed a temperature that a host of theirs did not (Gemini 3.6 to 3.8 Flash on Vertex,
    Kimi K3 on Bedrock)."""
    if "listed" in ep.confirmed:
        return
    m, hosts = None, []
    router = urllib.parse.urlparse(ep.url).hostname == "openrouter.ai"  # by either kind
    if router:
        try:
            m = _listing().get(ep.model) or _listing().get(ep.model.split(":")[0])
            hosts = _each_host(ep, m["id"]) if m else []
        except Exception:  # noqa: BLE001, S110 - an unreadable list confirms nothing
            pass
    takes = (m or {}).get("supported_parameters") or []
    if takes and "temperature" not in takes or hosts and all(
            h and "temperature" not in h for h in hosts):
        ep.adjusted.add(NO_TEMP)
    elif router and takes_temperature(ep.model) and not (
            hosts and all("temperature" in h for h in hosts)):
        ep.adjusted.add(UNSURE_TEMP)
    if ep.reasoning:
        can = ((m or {}).get("reasoning") or {}).get("supported_efforts")
        if takes and "reasoning" not in takes and not can:
            raise RuntimeError(f"{ep.model} takes no reasoning effort on OpenRouter: leave it out")
        if can and ep.reasoning not in can:
            raise RuntimeError(f"{ep.model} does not take reasoning effort {ep.reasoning} on "
                               f"OpenRouter; it takes {', '.join(can)}")
        if not can or not (hosts and all("reasoning" in h for h in hosts)):
            ep.adjusted.add(UNSURE)
    ep.confirmed["listed"] = True


def _adjust(body: dict, how: set) -> dict:
    body, off = dict(body), TOOLS_OFF in how and bool(body.get("tools"))
    if TOKENS in how:
        body["max_completion_tokens"] = body.pop("max_tokens")
    if off:  # with reasoning off these models take temperature 0, so a tool call keeps it
        body["reasoning_effort"] = "none"
    elif NO_TEMP in how:
        body.pop("temperature", None)
    return body


def _send(ep: Endpoint, body: dict, timeout_s: float) -> dict:
    """POST, changing a setting the endpoint refuses with a 400 and asking again, all inside
    ``timeout_s``. A change is kept on ``ep`` for the calls after it, named by :func:`describe`."""
    end, left = time.monotonic() + timeout_s, timeout_s
    while True:
        how = set(ep.adjusted)
        try:
            return _post(ep.url, ep.headers, _adjust(body, how), left)
        except RuntimeError as e:
            new = {k for k, said in _ADJUST.items() if re.match(
                "HTTP 400 from the endpoint: " + said, str(e))} - how
            if not new or (TOOLS_OFF in new and ep.reasoning):  # never overrides what was asked
                raise
            ep.adjusted.update(new)
            left = max(1.0, end - time.monotonic())


def cache_split(kind: str, u: dict) -> tuple:
    """``(fresh input, cached reads, cache writes, recorded)`` from one reply's ``usage``.

    Two shapes, both read from the providers' own usage objects:
    * OpenAI-shaped (OpenRouter, OpenAI-compatible, Azure, Vertex): ``prompt_tokens`` INCLUDES
      the cached part, reported as ``prompt_tokens_details.cached_tokens`` (DeepSeek's own API
      names it ``prompt_cache_hit_tokens``). Fresh is the difference.
    * Bedrock Converse: ``inputTokens`` excludes the cache; ``cacheReadInputTokens`` and
      ``cacheWriteInputTokens`` are separate counts.
    ``recorded`` is False when the reply names no cached count at all: the split is unknown and
    the cached part reads 0, which callers must report as "not recorded", not as no caching."""
    def num(v):
        return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0 \
            else None
    if kind == "bedrock":
        fresh = num(u.get("inputTokens")) or 0
        read, write = num(u.get("cacheReadInputTokens")), num(u.get("cacheWriteInputTokens"))
        return fresh, read or 0, write or 0, read is not None
    total = num(u.get("prompt_tokens")) or 0
    details = u.get("prompt_tokens_details")
    read = num(details.get("cached_tokens")) if isinstance(details, dict) else None
    if read is None:
        read = num(u.get("prompt_cache_hit_tokens"))
    if read is None:
        return total, 0, 0, False
    read = min(read, total)  # cached is part of the input, so it can never exceed it
    return total - read, read, 0, True


def chat_for(ep: Endpoint):
    """A ``chat`` callable shaped like ``providers.openrouter.chat`` for the replay. The OpenRouter
    routing policy kwargs are accepted and ignored: the call goes to the customer's own account."""
    def chat(messages, *, model=None, temperature=0.0, max_tokens=1024, response_format=None,
             timeout_s=TIMEOUT_S, tools=None, tool_choice=None, **_policy):
        if ep.kind == "bedrock":
            if tools:
                # ponytail: Converse takes tools in its own shape (toolConfig / toolUse), not
                # mapped here; the case is left unanswered and named, never run without them.
                raise RuntimeError("tool definitions are not supported on a bedrock endpoint "
                                   "yet; use an OpenAI-compatible endpoint for a tool case")
            calls = None
            d = _post(ep.url, ep.headers, _bedrock_body(
                messages, max_tokens, temperature if takes_temperature(ep.model) else None),
                timeout_s)
            text = "".join(c.get("text", "") for c in
                           ((d.get("output") or {}).get("message") or {}).get("content") or [])
            u = d.get("usage") or {}
            tout = int(u.get("outputTokens") or 0)
            finish = "length" if d.get("stopReason") == "max_tokens" else "stop"
        else:
            body = {"model": ep.model, "messages": messages, "max_tokens": max_tokens}
            if takes_temperature(ep.model):
                body["temperature"] = temperature
            if response_format:
                body["response_format"] = response_format
            _check_listed(ep)
            if ep.reasoning:
                body.update({"reasoning": {"effort": ep.reasoning}} if ep.kind == "openrouter"
                            else {"reasoning_effort": ep.reasoning})
            if tools:
                body["tools"] = tools
                if tool_choice is not None:
                    body["tool_choice"] = tool_choice
            if ep.kind == "openrouter":
                body["usage"] = {"include": True}
                if ep.host:  # pin the host: no silent fallback to another seller of the model
                    body["provider"] = {"order": [ep.host], "allow_fallbacks": False}
            d = _send(ep, body, timeout_s)
            if isinstance(d.get("model"), str) and _NAME.fullmatch(d["model"]):
                chat.answered.append(d["model"])
            choice = (d.get("choices") or [{}])[0]
            text = ((choice.get("message") or {}).get("content")) or ""
            calls = (choice.get("message") or {}).get("tool_calls") or []
            u = d.get("usage") or {}
            tout = int(u.get("completion_tokens") or 0)
            finish = choice.get("finish_reason") or "stop"
        fresh, read, write, recorded = cache_split(ep.kind, u if isinstance(u, dict) else {})
        if not (fresh or read or write or tout):
            raise RuntimeError("the endpoint reported no token usage, so the call cannot be "
                               "priced")
        if ep.kind == "openrouter":
            if u.get("cost") is None:
                raise RuntimeError("OpenRouter returned no billed cost for this call")
            cost = float(u["cost"])
        else:
            # each part at its own rate; an unsupplied cache rate falls back to fresh input
            cached = ep.input_per_mtok if ep.cached_per_mtok is None else ep.cached_per_mtok
            wrate = ep.input_per_mtok if ep.cache_write_per_mtok is None \
                else ep.cache_write_per_mtok
            cost = (fresh * ep.input_per_mtok + read * cached + write * wrate
                    + tout * ep.output_per_mtok) / 1e6
        # the product's shape (``providers.openrouter``): fresh input and cache reads DISJOINT
        return SimpleNamespace(text=text, cost_usd=cost, finish_reason=finish,
                               input_tokens=fresh + write, output_tokens=tout,
                               cache_read_tokens=read, cache_creation_tokens=write,
                               cache_recorded=recorded, model=ep.label, tool_calls=calls)
    chat.answered = []   # the model each reply names; append is safe across threads
    return chat


def _get(url: str, headers: dict) -> dict:
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=10) as r:  # noqa: S310 (fixed https URL)
        return json.load(r).get("data") or {}


def credit_left(*eps: Optional["Endpoint"], margin_key: str = "") -> Optional[float]:
    """What the OpenRouter key(s) behind this replay can still spend, in USD: the lower of the
    key's own ``limit_remaining`` (GET /api/v1/key) and the account's credit (GET
    /api/v1/credits, when the key may read it). ``margin_key`` is Margin's own key, for a side
    with no endpoint. None when there is nothing to read: no OpenRouter key in play, or a key
    with no limit on an account whose credit it cannot see. Raises when OpenRouter cannot be
    asked; the caller reports "balance not checked" and never blocks on it."""
    auths = {e.headers.get("Authorization") for e in eps
             if e and urllib.parse.urlparse(e.url).hostname == "openrouter.ai"}
    left = []
    for auth in (auths | ({"Bearer " + margin_key} if margin_key else set())) - {None}:
        key = _get("https://openrouter.ai/api/v1/key", {"Authorization": auth})
        if key.get("limit_remaining") is not None:
            left.append(float(key["limit_remaining"]))
        try:
            c = _get("https://openrouter.ai/api/v1/credits", {"Authorization": auth})
            left.append(float(c["total_credits"]) - float(c["total_usage"]))
        except Exception:  # noqa: BLE001, S110 - not every key may read the account's credit
            pass
    return min(left) if left else None


def describe(ep: Optional[Endpoint]) -> Optional[dict]:
    """What a verdict may say about the endpoint (never the credential)."""
    if ep is None:
        return None
    sampling = "temperature 0" if takes_temperature(ep.model) else \
        "the model's default (Claude 4.7 and later refuse a temperature)"
    if NO_TEMP in ep.adjusted:
        sampling = "the model's default (it takes no temperature 0 there)" + (
            "; temperature 0 for tool calls" if TOOLS_OFF in ep.adjusted else "")
    elif UNSURE_TEMP in ep.adjusted:
        sampling = "temperature 0 asked for; OpenRouter does not confirm every host used it"
    adjusted = {"adjusted": sorted(ep.adjusted)} if ep.adjusted else {}
    if ep.reasoning:
        adjusted["reasoning_effort"] = ep.reasoning
    if ep.kind == "openrouter":
        return {"kind": ep.kind, "model": ep.model, "sampling": sampling, **adjusted,
                "price_source": "OpenRouter's billed cost"}
    return {"kind": ep.kind, "model": ep.model, "sampling": sampling, **adjusted,
            "host": urllib.parse.urlparse(ep.url).hostname,
            "price_per_mtok": {"input": ep.input_per_mtok, "output": ep.output_per_mtok,
                               "cached_input": ep.cached_per_mtok,
                               "cache_write": ep.cache_write_per_mtok},
            "price_source": "the rate you supplied for your own account"}


#: Whose plain API key works at an address that takes OpenAI's format.
_OWN_KEY = (("gemini", "Google", "https://generativelanguage.googleapis.com/v1beta/openai"),
            ("gpt-", "OpenAI", "https://api.openai.com/v1"))
_OPEN = re.compile(r"gpt-oss")   # open weights: other hosts serve them, OpenAI does not


def no_key(model: str) -> str:
    """What to do without an OpenRouter key. The example does not run as it stands: a price has to be given."""
    name = model.rpartition("/")[2] or "MODEL"
    said = ("set OPENROUTER_API_KEY, or use a key you already have, for each side: --baseline-endpoint and "
            "--candidate-endpoint")
    who = next((x for x in _OWN_KEY if name.startswith(x[0]) and not _OPEN.match(name) and re.fullmatch(r"[\w.:-]+", name)), None)
    if not who:
        return said + ", for a model in your account"
    example = json.dumps({"kind": "openai_compatible", "base_url": who[2], "model": name, "api_key": "YOUR KEY",
                          "price": {"input_per_mtok": "PRICE", "output_per_mtok": "PRICE"}})
    return (f"{said} with your own price per million tokens, such as\n  '{example}'\nThat is {who[1]}'s own address, "
            "documented for a plain API key.")
