"""Grok (xAI) brain: opt-in, text only, no tools, no stored conversation,
and no Claude quota. No real key and no network."""

import json
import os
import tempfile

import httpx
import pytest
import pytest_asyncio
from fastapi.testclient import TestClient

import sellbird.dashboard as dash
from sellbird.brain import Brain
from sellbird.config import BRAIN_PROVIDERS as CONFIG_PROVIDERS
from sellbird.config import BrainConfig
from sellbird.state import BRAIN_PROVIDERS as STATE_PROVIDERS
from sellbird.state import StateManager
from sellbird.xai import (
    DEFAULT_MODEL, XaiClient, XaiError, resolve_base_url, resolve_effort,
)


@pytest_asyncio.fixture
async def state():
    with tempfile.TemporaryDirectory() as tmpdir:
        sm = StateManager(os.path.join(tmpdir, "test.db"))
        await sm.init_db()
        yield sm


def _ok(text="Hello there", tokens=(11, 4, 2)):
    return {
        "id": "resp_test",
        "status": "completed",
        "model": "grok-4.7",
        "output": [
            {"type": "reasoning", "summary": []},
            {"type": "message", "role": "assistant",
             "content": [{"type": "output_text", "text": text}]},
        ],
        "usage": {
            "input_tokens": tokens[0],
            "output_tokens": tokens[1],
            "input_tokens_details": {"cached_tokens": tokens[2]},
        },
    }


def _client(handler, **kw):
    return XaiClient(api_key="test-key", transport=httpx.MockTransport(handler), **kw)


def test_provider_lists_stay_in_sync():
    assert CONFIG_PROVIDERS == STATE_PROVIDERS == ("claude", "codex", "grok")


def test_base_url_stays_https():
    assert resolve_base_url("") == "https://api.x.ai/v1"
    assert resolve_base_url("https://api.x.ai/v1/") == "https://api.x.ai/v1"
    for bad in ("http://api.x.ai/v1", "https://user:pw@api.x.ai/v1",
                "https://api.x.ai/v1?x=1", "file:///tmp/x"):
        with pytest.raises(XaiError) as err:
            resolve_base_url(bad)
        assert err.value.kind == "setup"


def test_effort_defaults_to_low():
    assert resolve_effort("") == "low"
    assert resolve_effort("minimal") == "low"
    assert resolve_effort("HIGH") == "high"


def test_missing_key_is_setup_not_a_call():
    client = XaiClient(api_key="")
    with pytest.raises(XaiError) as err:
        client.check_configured()
    assert "XAI_API_KEY" in str(err.value)
    assert err.value.kind == "setup"


@pytest.mark.asyncio
async def test_request_is_text_only_and_not_stored():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=_ok())

    result = await _client(handler, reasoning_effort="minimal").complete("Write one line", timeout=5)
    assert result.text == "Hello there"
    assert result.input_tokens == 11 and result.cache_read_tokens == 2
    assert seen["url"] == "https://api.x.ai/v1/responses"
    assert seen["auth"] == "Bearer test-key"
    body = seen["body"]
    assert body["store"] is False
    assert body["model"] == DEFAULT_MODEL
    assert body["reasoning"] == {"effort": "low"}
    assert "tools" not in body
    assert body["input"] == [{"role": "user", "content": "Write one line"}]


@pytest.mark.asyncio
async def test_tool_call_is_rejected():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "output": [
                {"type": "function_call", "name": "send_email", "arguments": "{}"},
                {"type": "message", "content": [{"type": "output_text", "text": "sent"}]},
            ],
        })

    with pytest.raises(XaiError) as err:
        await _client(handler).complete("hi", timeout=5)
    assert "tool" in str(err.value).lower()


@pytest.mark.asyncio
async def test_auth_error_redacts_the_key():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "rejected test-key"}})

    with pytest.raises(XaiError) as err:
        await _client(handler).complete("hi", timeout=5)
    assert err.value.kind == "auth"
    assert "test-key" not in str(err.value)
    assert not err.value.retryable


@pytest.mark.asyncio
async def test_reasoning_field_is_dropped_when_the_model_rejects_it():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append("reasoning" in body)
        if "reasoning" in body:
            return httpx.Response(400, json={"error": {"message": "unknown parameter reasoning"}})
        return httpx.Response(200, json=_ok("ok"))

    result = await _client(handler).complete("hi", timeout=5)
    assert result.text == "ok"
    assert calls == [True, False]


@pytest.mark.asyncio
async def test_redirect_is_not_followed():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": "https://example.test/steal"})

    with pytest.raises(XaiError) as err:
        await _client(handler).complete("hi", timeout=5)
    assert "redirect" in str(err.value).lower()


@pytest.mark.asyncio
async def test_brain_records_grok_usage_and_not_claude(state, monkeypatch):
    monkeypatch.setattr("sellbird.brain.asyncio.sleep", _asleep)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_ok('{"subject": "Hi"}'))

    brain = Brain(state, BrainConfig(provider="grok"))
    assert brain.model == DEFAULT_MODEL
    assert type(brain.quota).__name__ == "XaiQuota"
    brain.xai = _client(handler)
    parsed = await brain.think_json("draft", session_id="sellbird-writer", agent="writer", task="draft")
    assert parsed == {"subject": "Hi"}
    assert await state.get_usage_today("grok") == 1
    assert await state.get_usage_today("claude") == 0
    assert await state.get_usage_today("codex") == 0
    rows = await state.usage_by_provider(days=1)
    assert rows[0]["provider"] == "grok"
    assert rows[0]["input_tokens"] == 11
    assert rows[0]["cost_usd"] == 0
    # The call cap, not a Claude subscription gauge.
    assert await brain.is_within_budget(1, max_percent=80) is False


@pytest.mark.asyncio
async def test_missing_key_pauses_without_a_request(state):
    brain = Brain(state, BrainConfig(provider="grok", model="grok-4.7"))
    brain.xai = XaiClient(model="grok-4.7", api_key="")
    problem = await brain.preflight()
    assert "XAI_API_KEY" in problem
    assert await brain.think("hi") == ""
    assert await state.get_usage_today("grok") == 0


@pytest.mark.asyncio
async def test_unauthorized_pauses_and_is_not_retried(state, monkeypatch):
    monkeypatch.setattr("sellbird.brain.asyncio.sleep", _asleep)
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(401, json={"error": {"message": "no"}})

    brain = Brain(state, BrainConfig(provider="grok"))
    brain.xai = _client(handler)
    assert await brain.think("hi") == ""
    assert calls["n"] == 1
    assert "HTTP 401" in brain.paused_reason
    assert await brain.think("hi again") == ""
    assert calls["n"] == 1
    assert await state.get_usage_today("grok") == 0


@pytest.mark.asyncio
async def test_rate_limit_is_retried(state, monkeypatch):
    monkeypatch.setattr("sellbird.brain.asyncio.sleep", _asleep)
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, json={"error": {"message": "slow down"}})
        return httpx.Response(200, json=_ok("done"))

    brain = Brain(state, BrainConfig(provider="grok"))
    brain.xai = _client(handler)
    assert await brain.think("hi") == "done"
    assert calls["n"] == 2
    assert await state.get_usage_today("grok") == 1


async def _asleep(*_a, **_k):
    return None


def test_setup_offers_grok(monkeypatch):
    import sellbird.setup as setup_mod
    prompts = []
    answers = iter(["grok", ""])

    def ask(prompt, default="", required=True, secret=False):
        prompts.append((prompt, default))
        return next(answers) or default

    monkeypatch.setattr(setup_mod, "_ask", ask)
    cfg = setup_mod._ask_brain_config()
    assert cfg == BrainConfig(provider="grok", model=DEFAULT_MODEL)
    assert prompts[0][0] == "Which one? (claude/codex/grok)"
    assert prompts[1] == ("Model", DEFAULT_MODEL)


@pytest.mark.asyncio
async def test_grok_setup_does_not_require_claude(monkeypatch, tmp_path):
    import sellbird.setup as setup_mod

    monkeypatch.setattr(setup_mod, "_check_claude_cli", lambda: False)
    monkeypatch.setattr(setup_mod, "_ask_yes_no", lambda *a, **k: False)
    monkeypatch.setattr(setup_mod, "StateManager", lambda: StateManager(str(tmp_path / "s.db")))

    async def ready(brain):
        assert brain.provider == "grok"
        return True

    monkeypatch.setattr(setup_mod, "_test_claude", ready)
    answers = iter(["grok", ""])
    monkeypatch.setattr(setup_mod, "_ask", lambda *a, **k: next(answers) or "grok-4.7")
    # A key is present for the check, but the live call is stubbed.
    monkeypatch.setattr(XaiClient, "check_configured", lambda self: None)
    wizard = setup_mod.SetupWizard()
    await wizard._check_prerequisites()
    assert wizard.brain_config.provider == "grok"


@pytest.fixture
def client(monkeypatch, tmp_path):
    db = tmp_path / "sellbird.db"
    import asyncio
    asyncio.run(StateManager(str(db)).init_db())
    monkeypatch.setattr(dash, "DB_PATH", db)
    monkeypatch.setattr(dash, "_quota_clients", {})
    dash.token_store.configure(tmp_path / "data" / "dashboard-token")
    token = dash.token_store.get()
    with TestClient(dash.app, base_url="http://127.0.0.1:5555",
                    headers={"Authorization": f"Bearer {token}"}) as c:
        yield c


def test_dashboard_labels_grok_as_api_billing(client, monkeypatch):
    class Boom:
        async def get_utilization(self):
            raise AssertionError("Claude quota must not be read for Grok")

    monkeypatch.setattr(dash, "_active_brain", lambda: BrainConfig(provider="grok"))
    monkeypatch.setattr(dash, "_quota_client_for", lambda *a, **k: Boom())
    data = client.get("/api/usage").json()
    assert data["provider"] == "grok"
    assert data["quota"] is None
    assert data["quota_status"] == "api"
    assert data["billing"] == "api"
    stats = client.get("/api/stats").json()
    assert stats["brain_provider"] == "grok"
    assert stats["grok_calls_today"] == 0
