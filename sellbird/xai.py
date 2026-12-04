"""Grok brain — xAI's API (https://api.x.ai), OpenAI-compatible Responses API.

Sellbird's other brains are subscriptions (Claude Code, Codex). Grok is
opt-in and billed per token on an xAI account. Each call is one text prompt
and one text answer:

- no tools, web search, X search or code execution (prompts contain
  untrusted text from websites and replies);
- ``store: false``, so xAI does not keep the conversation for 30 days;
- reasoning effort defaults to ``low`` (cheaper and faster than the model's
  own ``high`` default). ``brain.reasoning_effort`` overrides it.

The key is ``XAI_API_KEY`` in the environment or ``.env``. It is never
written into sellbird.yaml and never logged.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx
from dotenv import load_dotenv

DEFAULT_BASE_URL = "https://api.x.ai/v1"
DEFAULT_MODEL = "grok-4.7"
# Email drafts don't need the model's default "high" reasoning. "low" is the
# cheapest effort grok-4.7 accepts (reasoning can't be turned off).
DEFAULT_REASONING_EFFORT = "low"
# Codex's "minimal" has no xAI equivalent; "low" is the nearest.
_EFFORT_ALIASES = {"minimal": "low"}
_EFFORTS = frozenset({"low", "medium", "high", "xhigh"})


class XaiError(Exception):
    """A Grok call didn't happen or didn't return text. ``kind`` is setup,
    auth, payment or transient. ``retryable`` is safe to try again."""

    def __init__(self, message: str, *, kind: str, retryable: bool = False):
        super().__init__(message)
        self.kind = kind
        self.retryable = retryable


@dataclass
class XaiResult:
    text: str
    model: str
    response_id: str
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    duration_ms: int


class XaiQuota:
    """No subscription gauge. xAI bills per token on its own console, which
    Sellbird does not read. The budget gate then counts Sellbird's own calls."""

    async def get_utilization(self):
        return None


def _redact(text: str, key: str) -> str:
    if key and text and key in text:
        text = text.replace(key, "***")
    return text


def resolve_base_url(raw: str | None = None) -> str:
    """https URL with no userinfo. The default is xAI's public API."""
    url = (raw if raw is not None else os.getenv("XAI_BASE_URL", "")).strip()
    url = (url or DEFAULT_BASE_URL).rstrip("/")
    parsed = urlparse(url)
    if (parsed.scheme != "https" or not parsed.hostname
            or parsed.username or parsed.password or parsed.query):
        raise XaiError(
            "XAI_BASE_URL must be an https URL with no password or query string "
            f"(default {DEFAULT_BASE_URL}).",
            kind="setup",
        )
    return url


def resolve_effort(raw: str) -> str:
    effort = _EFFORT_ALIASES.get((raw or "").strip().lower(), (raw or "").strip().lower())
    if not effort:
        return DEFAULT_REASONING_EFFORT
    if effort not in _EFFORTS:
        raise XaiError(
            f"'{raw}' is not a Grok reasoning effort. Use low, medium, high or xhigh.",
            kind="setup",
        )
    return effort


class XaiClient:
    """One stateless Responses API call. ``api_key=None`` reads XAI_API_KEY
    at call time (after ``.env``). Pass ``""`` in tests to simulate a missing key."""

    def __init__(
        self,
        model: str = "",
        reasoning_effort: str = "",
        api_key: str | None = None,
        base_url: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.model = (model or "").strip() or DEFAULT_MODEL
        self.reasoning_effort = resolve_effort(reasoning_effort)
        self._api_key = api_key
        self._base_url = base_url
        self._transport = transport

    def _key(self) -> str:
        if self._api_key is not None:
            return self._api_key.strip()
        load_dotenv()
        return os.getenv("XAI_API_KEY", "").strip()

    def fingerprint(self) -> str:
        """Changes when the key, model or endpoint changes. The key itself
        is not in the value."""
        key = self._key()
        digest = hashlib.sha256(key.encode()).hexdigest()[:16] if key else "missing"
        base = self._base_url if self._base_url is not None else os.getenv("XAI_BASE_URL", "")
        return f"{base}|{self.model}|{self.reasoning_effort}|{digest}"

    def check_configured(self) -> None:
        """Key and endpoint only. Does not call the API (a call is billed)."""
        resolve_base_url(self._base_url)
        if not self._key():
            raise XaiError(
                "Set XAI_API_KEY in .env. Create a key at https://console.x.ai "
                "(API Keys). No prompt was sent.",
                kind="setup",
            )

    async def complete(self, prompt: str, *, timeout: float) -> XaiResult:
        self.check_configured()
        started = time.monotonic()
        payload = await self._post(prompt, timeout=timeout, with_reasoning=True)
        text = _text_from_payload(payload)
        usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
        details = usage.get("input_tokens_details")
        cached = 0
        if isinstance(details, dict):
            cached = int(details.get("cached_tokens") or 0)
        return XaiResult(
            text=text,
            model=str(payload.get("model") or self.model),
            response_id=str(payload.get("id") or ""),
            input_tokens=int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("output_tokens") or usage.get("completion_tokens") or 0),
            cache_read_tokens=cached,
            duration_ms=int((time.monotonic() - started) * 1000),
        )

    async def _post(self, prompt: str, *, timeout: float, with_reasoning: bool) -> dict:
        key = self._key()
        url = resolve_base_url(self._base_url) + "/responses"
        body: dict = {
            "model": self.model,
            "input": [{"role": "user", "content": prompt}],
            # Prospect and reply text must not be kept as a stored conversation.
            "store": False,
        }
        if with_reasoning:
            body["reasoning"] = {"effort": self.reasoning_effort}
        try:
            async with httpx.AsyncClient(timeout=timeout, transport=self._transport,
                                         follow_redirects=False) as client:
                response = await client.post(
                    url,
                    headers={
                        "Authorization": f"Bearer {key}",
                        "Content-Type": "application/json",
                    },
                    json=body,
                )
        except httpx.TimeoutException as e:
            raise XaiError(f"xAI API timed out ({type(e).__name__}).", kind="transient",
                           retryable=True) from None
        except httpx.HTTPError as e:
            raise XaiError(f"xAI API could not be reached ({type(e).__name__}).",
                           kind="transient", retryable=True) from None

        if response.status_code in (301, 302, 303, 307, 308):
            raise XaiError(
                f"xAI API returned a redirect (HTTP {response.status_code}); not followed.",
                kind="setup",
            )
        payload = _json_body(response)
        if response.status_code == 400 and with_reasoning and _rejects_reasoning(payload):
            return await self._post(prompt, timeout=timeout, with_reasoning=False)
        if response.status_code >= 400:
            raise _http_error(response.status_code, payload, key)
        if not isinstance(payload, dict):
            raise XaiError("xAI API returned a response Sellbird couldn't read.", kind="transient",
                           retryable=True)
        return payload


def _json_body(response: httpx.Response):
    try:
        return response.json()
    except (json.JSONDecodeError, ValueError):
        return {}


def _rejects_reasoning(payload) -> bool:
    message = ""
    if isinstance(payload, dict):
        err = payload.get("error")
        if isinstance(err, dict):
            message = str(err.get("message") or "")
        elif isinstance(err, str):
            message = err
    return "reasoning" in message.lower()


def _http_error(status: int, payload, key: str) -> XaiError:
    message = ""
    if isinstance(payload, dict):
        err = payload.get("error")
        if isinstance(err, dict):
            message = str(err.get("message") or "")
        elif isinstance(err, str):
            message = err
    message = _redact(message, key).strip()[:200]
    detail = f"xAI API returned HTTP {status}" + (f": {message}" if message else "")
    if status in (401, 403):
        return XaiError(detail + ". Check XAI_API_KEY.", kind="auth")
    if status == 402:
        return XaiError(detail + ". Add credit at https://console.x.ai.", kind="payment")
    if status == 429 or status >= 500:
        return XaiError(detail, kind="transient", retryable=True)
    return XaiError(detail, kind="setup")


def _text_from_payload(payload: dict) -> str:
    """Assistant text only. A tool call is a failure: Sellbird never runs one."""
    output = payload.get("output")
    if isinstance(output, list):
        for item in output:
            if isinstance(item, dict) and item.get("type") == "function_call":
                raise XaiError(
                    "Grok tried to call a tool. Sellbird does not allow tools on this provider.",
                    kind="setup",
                )
    if isinstance(payload.get("output_text"), str) and payload["output_text"].strip():
        return payload["output_text"].strip()
    parts: list[str] = []
    if isinstance(output, list):
        for item in output:
            if not isinstance(item, dict) or item.get("type") not in ("message", None):
                continue
            if item.get("type") is None and item.get("role") != "assistant":
                continue
            content = item.get("content")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") in ("output_text", "text"):
                        parts.append(str(block.get("text") or ""))
    return "\n".join(p for p in parts if p).strip()
