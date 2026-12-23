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
⛔ A CUSTOM URL IS HTTPS AND PUBLIC, and the call goes to the address that was checked. When
Margin's servers make the call, a URL that resolves to a private, loopback or link-local address
would reach into Margin's own network, so it is refused, the connection is pinned to the checked
address (no DNS rebinding), and redirects and proxies are not followed.
"""
from __future__ import annotations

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

    @property
    def label(self) -> str:
        """What the verdict and the best-of-N count call this candidate."""
        return f"{self.kind}:{self.model}" + (f"@{self.host}" if self.host else "")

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


def parse(d: object) -> Endpoint:
    """An ``Endpoint`` from the tool's ``candidate_endpoint`` object, or ``EndpointError``."""
    if not isinstance(d, dict):
        raise EndpointError("candidate_endpoint is an object")
    kind = d.get("kind")
    if kind not in KINDS:
        raise EndpointError(f"candidate_endpoint.kind is one of {', '.join(KINDS)}")
    if kind == "openrouter":  # billed cost comes back on every answer, so no price is needed
        host = d.get("provider") or ""
        if host and not (isinstance(host, str) and _HOST.match(host)):
            raise EndpointError("candidate_endpoint.provider is one OpenRouter provider slug, "
                                "such as deepinfra or together")
        return Endpoint(kind, OPENROUTER, _need(d, "model"), -1.0, -1.0,
                        {"Authorization": "Bearer " + _secret(d, "api_key")}, host)
    price = d.get("price") or {}
    try:
        pin, pout = float(price["input_per_mtok"]), float(price["output_per_mtok"])
    except (KeyError, TypeError, ValueError):
        raise EndpointError("candidate_endpoint.price needs input_per_mtok and output_per_mtok "
                            "(USD per million tokens, your own rate): an unpriced candidate "
                            "would read as free")
    if not (0 <= pin < 1000 and 0 <= pout < 1000):
        raise EndpointError("candidate_endpoint.price is USD per million tokens, 0 to 1000")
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
    return Endpoint(kind, url, model, pin, pout, headers)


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


def _bedrock_body(messages: list, max_tokens: int, temperature: float) -> dict:
    system = [{"text": m["content"]} for m in messages if m.get("role") == "system"]
    msgs = [{"role": m["role"], "content": [{"text": str(m.get("content") or "")}]}
            for m in messages if m.get("role") in ("user", "assistant")]
    config = {"maxTokens": max_tokens, "temperature": temperature}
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


def answered_by_others(ep: Endpoint, chat) -> dict:
    """``{model: calls}`` for the calls another model answered. A provider or router can hand a
    refused or failed call to an older model, and the grade is then not about the model asked for.
    Azure answers with the model behind a deployment's own name, and ``~`` or ``openrouter/``
    asks for whichever model is picked, so none of these is compared; Bedrock names no model."""
    names = list(getattr(chat, "answered", ()))   # a caller's own chat function keeps none
    if not names or ep.kind == "azure_openai" or (
            ep.kind == "openrouter" and ep.model.startswith(("~", "openrouter/"))):
        return {}
    return dict(Counter(m for m in names if not same_model(ep.model, m)))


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
            d = _post(ep.url, ep.headers, _bedrock_body(messages, max_tokens, temperature),
                      timeout_s)
            text = "".join(c.get("text", "") for c in
                           ((d.get("output") or {}).get("message") or {}).get("content") or [])
            u = d.get("usage") or {}
            tin, tout = int(u.get("inputTokens") or 0), int(u.get("outputTokens") or 0)
            finish = "length" if d.get("stopReason") == "max_tokens" else "stop"
        else:
            body = {"model": ep.model, "messages": messages, "temperature": temperature,
                    "max_tokens": max_tokens}
            if response_format:
                body["response_format"] = response_format
            if tools:
                body["tools"] = tools
                if tool_choice is not None:
                    body["tool_choice"] = tool_choice
            if ep.kind == "openrouter":
                body["usage"] = {"include": True}
                if ep.host:  # pin the host: no silent fallback to another seller of the model
                    body["provider"] = {"order": [ep.host], "allow_fallbacks": False}
            d = _post(ep.url, ep.headers, body, timeout_s)
            if isinstance(d.get("model"), str) and _NAME.fullmatch(d["model"]):
                chat.answered.append(d["model"])
            choice = (d.get("choices") or [{}])[0]
            text = ((choice.get("message") or {}).get("content")) or ""
            calls = (choice.get("message") or {}).get("tool_calls") or []
            u = d.get("usage") or {}
            tin, tout = int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)
            finish = choice.get("finish_reason") or "stop"
        if not (tin or tout):
            raise RuntimeError("the endpoint reported no token usage, so the call cannot be "
                               "priced")
        if ep.kind == "openrouter":
            if u.get("cost") is None:
                raise RuntimeError("OpenRouter returned no billed cost for this call")
            cost = float(u["cost"])
        else:
            cost = (tin * ep.input_per_mtok + tout * ep.output_per_mtok) / 1e6
        return SimpleNamespace(text=text, cost_usd=cost, finish_reason=finish, input_tokens=tin,
                               output_tokens=tout, cache_read_tokens=0, model=ep.label,
                               tool_calls=calls)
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
    if ep.kind == "openrouter":
        return {"kind": ep.kind, "model": ep.model, "price_source": "OpenRouter's billed cost"}
    return {"kind": ep.kind, "model": ep.model, "host": urllib.parse.urlparse(ep.url).hostname,
            "price_per_mtok": {"input": ep.input_per_mtok, "output": ep.output_per_mtok},
            "price_source": "the rate you supplied for your own account"}
