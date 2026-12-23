"""Tests for the cloud providers (Anthropic, OpenAI, Gemini).

The real SDKs run against mocked HTTP. That checks what matters about these
modules: the request that would leave the machine, field by field, and what
becomes of the provider's answer. With the SDK itself mocked, the Gemini
provider passed its tests while every real call failed on a missing `await`.

No request may leave the machine. respx refuses unmocked ones, but it only sees
httpx, and the Gemini SDK prefers aiohttp where that is installed. So that SDK
is told to use httpx, and name resolution is blocked underneath all of them.
"""
from __future__ import annotations

import json
import socket
import sys

import httpx
import pytest
import respx

from app.services import MAX_OUTPUT_TOKENS
from app.services.anthropic_svc import AnthropicService
from app.services.exceptions import ProviderAuthError, ProviderModelError, ProviderUnavailableError
from app.services.gemini import GeminiService
from app.services.openai_svc import OpenAIService
from app.summary import schema_for

SCHEMA = schema_for("meeting")

ANTHROPIC = "https://api.anthropic.com/v1"
OPENAI = "https://api.openai.com/v1"
GEMINI = "https://generativelanguage.googleapis.com/v1beta"


async def _collect(svc, **kwargs) -> str:
    return "".join([t async for t in svc.stream_chat("PROMPT", **kwargs)])


def _sent(route) -> dict:
    return json.loads(route.calls.last.request.content)


def _sse(*events, named=False) -> httpx.Response:
    body = "".join(
        (f"event: {e['type']}\n" if named else "") + f"data: {json.dumps(e)}\n\n" for e in events)
    return httpx.Response(200, content=body.encode(), headers={"content-type": "text/event-stream"})


@pytest.fixture(autouse=True)
def _mocked_http(monkeypatch):
    # The SDKs also look at these; a developer's own key must stay out of it.
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL",
                 "OPENAI_API_KEY", "OPENAI_BASE_URL", "GOOGLE_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    def no_network(host, *args, **kwargs):
        raise OSError(f"a test tried to reach {host}")
    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    monkeypatch.setattr("google.genai._api_client.has_aiohttp", False)
    with respx.mock:
        yield


# ── Anthropic ────────────────────────────────────────────────────────────────

def _claude(*texts, stop_reason="end_turn") -> httpx.Response:
    return _sse(
        {"type": "message_start", "message": {
            "id": "m", "type": "message", "role": "assistant", "model": "x", "content": [],
            "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        *({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": t}} for t in texts),
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None},
         "usage": {"output_tokens": 5}},
        {"type": "message_stop"},
        named=True)


class TestAnthropic:
    def test_requires_api_key(self):
        with pytest.raises(ProviderAuthError):
            AnthropicService(api_key="")

    def test_provider_name_includes_model(self):
        assert AnthropicService("k", "claude-opus-4-7").provider_name() == "anthropic/claude-opus-4-7"

    async def test_streams_the_answer(self):
        respx.post(f"{ANTHROPIC}/messages").mock(return_value=_claude("He", "llo"))
        svc = AnthropicService("k")
        assert [t async for t in svc.stream_chat("PROMPT")] == ["He", "llo"]
        assert svc.cut_off is False

    @pytest.mark.parametrize("model, expected", [
        ("claude-haiku-5-5",          {"thinking": {"type": "disabled"}}),
        ("claude-haiku-4-5-20251001", {"thinking": {"type": "disabled"}}),
        ("claude-opus-5",             {"thinking": {"type": "disabled"}}),
        ("claude-sonnet-5-5",         {"thinking": {"type": "between_tools"}}),
        ("claude-opus-5-6",           {"output_config": {"effort": "low"}}),   # reject "disabled"
        ("claude-opus-5-5",           {"output_config": {"effort": "low"}}),
        ("claude-fable-5-2",          {"output_config": {"effort": "low"}}),
        ("claude-of-the-future",      {"output_config": {"effort": "low"}}),
    ])
    async def test_thinking_is_off_or_minimal(self, model, expected):
        route = respx.post(f"{ANTHROPIC}/messages").mock(return_value=_claude("ok"))
        await _collect(AnthropicService("k", model))
        sent = _sent(route)
        assert {k: sent[k] for k in ("thinking", "output_config") if k in sent} == expected
        assert sent["max_tokens"] == MAX_OUTPUT_TOKENS
        assert "temperature" not in sent           # current models reject it

    async def test_schema_is_sent_next_to_the_effort(self):
        route = respx.post(f"{ANTHROPIC}/messages").mock(return_value=_claude("{}"))
        await _collect(AnthropicService("k", "claude-opus-5-6"), schema=SCHEMA)
        assert _sent(route)["output_config"] == {
            "effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}}

    async def test_cut_off_answer_is_reported(self):
        respx.post(f"{ANTHROPIC}/messages").mock(return_value=_claude("half", stop_reason="max_tokens"))
        svc = AnthropicService("k")
        assert await _collect(svc) == "half"
        assert svc.cut_off is True

    @pytest.mark.parametrize("stop_reason, message", [
        ("end_turn", "empty response"), ("max_tokens", "thinking"), ("refusal", "declined")])
    async def test_empty_answer_is_explained(self, stop_reason, message):
        respx.post(f"{ANTHROPIC}/messages").mock(return_value=_claude(stop_reason=stop_reason))
        with pytest.raises(ProviderModelError, match=message):
            await _collect(AnthropicService("k"))

    @pytest.mark.parametrize("status, error", [
        (401, ProviderAuthError), (404, ProviderModelError), (400, ProviderModelError)])
    async def test_http_errors(self, status, error):
        respx.post(f"{ANTHROPIC}/messages").mock(return_value=httpx.Response(
            status, json={"type": "error", "error": {"type": "x", "message": "nope"}}))
        with pytest.raises(error):
            await _collect(AnthropicService("k"))

    async def test_list_models_leaves_out_retired_ones(self):
        def model(name, **kw):
            return {"type": "model", "id": name, "display_name": name, "created_at": "2026-01-01T00:00:00Z", **kw}
        respx.get(f"{ANTHROPIC}/models").mock(return_value=httpx.Response(200, json={
            "data": [model("claude-new", lifecycle="active"), model("claude-old", lifecycle="retired"),
                     model("claude-plain")],
            "has_more": False, "first_id": "a", "last_id": "b"}))
        assert await AnthropicService("k").list_models() == ["claude-new", "claude-plain"]

    async def test_health_check_asks_for_the_model_and_generates_nothing(self):
        respx.get(f"{ANTHROPIC}/models/claude-opus-5-6").mock(return_value=httpx.Response(200, json={
            "type": "model", "id": "claude-opus-5-6", "display_name": "x", "created_at": "2026-01-01T00:00:00Z"}))
        respx.get(f"{ANTHROPIC}/models/claude-nope").mock(return_value=httpx.Response(404, json={}))
        assert await AnthropicService("k", "claude-opus-5-6").check_health() is True
        assert await AnthropicService("k", "claude-nope").check_health() is False


# ── OpenAI ───────────────────────────────────────────────────────────────────

def _gpt(*deltas, finish_reason="stop") -> httpx.Response:
    def chunk(delta, finish=None):
        return {"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "x",
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    return _sse(*(chunk(d) for d in deltas), chunk({}, finish_reason))


class TestOpenAI:
    def test_requires_api_key(self):
        with pytest.raises(ProviderAuthError):
            OpenAIService(api_key="")

    def test_provider_name_includes_model(self):
        assert OpenAIService("k", "gpt-6-luna").provider_name() == "openai/gpt-6-luna"

    async def test_streams_the_answer(self):
        respx.post(f"{OPENAI}/chat/completions").mock(
            return_value=_gpt({"content": "A"}, {"content": None}, {"content": "B"}))
        svc = OpenAIService("k")
        assert [t async for t in svc.stream_chat("PROMPT")] == ["A", "B"]
        assert svc.cut_off is False

    @pytest.mark.parametrize("model, effort", [
        ("gpt-6.1-terra", "none"), ("gpt-6-luna", "none"), ("gpt-5.4-mini", "none"), ("gpt-5.5", "none"),
        ("gpt-6.3-astra", "low"), ("gpt-6.2-sol", "low"), ("gpt-6.1-sol", "low"),   # reject "none"
        ("gpt-7-unknown", "low"),
    ])
    async def test_reasoning_is_off_or_minimal(self, model, effort):
        route = respx.post(f"{OPENAI}/chat/completions").mock(return_value=_gpt({"content": "ok"}))
        await _collect(OpenAIService("k", model))
        sent = _sent(route)
        assert sent["reasoning_effort"] == effort
        assert sent["max_completion_tokens"] == MAX_OUTPUT_TOKENS
        assert "temperature" not in sent and "max_tokens" not in sent

    async def test_model_from_before_reasoning(self):
        route = respx.post(f"{OPENAI}/chat/completions").mock(return_value=_gpt({"content": "ok"}))
        await _collect(OpenAIService("k", "gpt-4o-mini"))
        sent = _sent(route)
        assert "reasoning_effort" not in sent
        assert sent["temperature"] == 0.3
        assert sent["max_completion_tokens"] == 16_384    # its maximum; more is a 400

    async def test_schema_is_sent(self):
        route = respx.post(f"{OPENAI}/chat/completions").mock(return_value=_gpt({"content": "{}"}))
        await _collect(OpenAIService("k"), schema=SCHEMA)
        assert _sent(route)["response_format"] == {
            "type": "json_schema", "json_schema": {"name": "summary", "strict": True, "schema": SCHEMA}}

    async def test_cut_off_answer_is_reported(self):
        respx.post(f"{OPENAI}/chat/completions").mock(
            return_value=_gpt({"content": "half"}, finish_reason="length"))
        svc = OpenAIService("k")
        assert await _collect(svc) == "half"
        assert svc.cut_off is True

    @pytest.mark.parametrize("deltas, finish_reason, message", [
        ([], "stop", "empty response"),
        ([], "length", "thinking"),
        ([{"refusal": "I can't."}], "stop", "declined.*I can't"),
        ([], "content_filter", "declined"),
    ])
    async def test_empty_answer_is_explained(self, deltas, finish_reason, message):
        respx.post(f"{OPENAI}/chat/completions").mock(return_value=_gpt(*deltas, finish_reason=finish_reason))
        with pytest.raises(ProviderModelError, match=message):
            await _collect(OpenAIService("k"))

    @pytest.mark.parametrize("status, error", [
        (401, ProviderAuthError), (404, ProviderModelError), (400, ProviderModelError)])
    async def test_http_errors(self, status, error):
        respx.post(f"{OPENAI}/chat/completions").mock(
            return_value=httpx.Response(status, json={"error": {"message": "nope"}}))
        with pytest.raises(error):
            await _collect(OpenAIService("k"))

    async def test_list_models_keeps_chat_models_newest_first(self):
        names = ["gpt-6-luna", "gpt-6.3-astra", "gpt-6-luna-2026-09-01", "text-embedding-3-large", "gpt-image-3",
                 "gpt-realtime-2", "gpt-5.5-pro", "gpt-4o-mini-tts", "gpt-4o-transcribe", "gpt-5.3-codex",
                 "gpt-3.5-turbo-instruct", "whisper-1", "gpt-4-0613"]
        respx.get(f"{OPENAI}/models").mock(return_value=httpx.Response(200, json={
            "object": "list",
            "data": [{"id": n, "object": "model", "created": i, "owned_by": "x"} for i, n in enumerate(names)]}))
        assert await OpenAIService("k").list_models() == ["gpt-6.3-astra", "gpt-6-luna"]


# ── Gemini ───────────────────────────────────────────────────────────────────

def _gemini(*texts, finish_reason="STOP") -> httpx.Response:
    return _sse(
        *({"candidates": [{"content": {"role": "model", "parts": [{"text": t}]}}]} for t in texts),
        {"candidates": [{"finishReason": finish_reason}]})


def _gemini_route(model):
    return respx.post(url__startswith=f"{GEMINI}/models/{model}:streamGenerateContent")


class TestGemini:
    def test_requires_api_key(self):
        with pytest.raises(ProviderAuthError):
            GeminiService(api_key="")

    def test_provider_name_includes_model(self):
        assert GeminiService("k", "gemini-4-neon").provider_name() == "gemini/gemini-4-neon"

    async def test_streams_the_answer(self):
        _gemini_route("gemini-3.6-flash").mock(return_value=_gemini("Hello", " world"))
        svc = GeminiService("k")
        assert [t async for t in svc.stream_chat("PROMPT")] == ["Hello", " world"]
        assert svc.cut_off is False

    @pytest.mark.parametrize("model, thinking, temperature", [
        ("gemini-3.6-flash",      {"thinking_level": "MINIMAL"}, None),
        ("gemini-3.5-flash-lite", {"thinking_level": "MINIMAL"}, None),
        ("gemini-3.8-flash",      {"thinking_level": "LOW"}, None),     # has no "minimal"
        ("gemini-4-carbon",       {"thinking_level": "LOW"}, None),
        ("gemini-of-the-future",  {"thinking_level": "LOW"}, None),
        ("gemini-2.5-flash-lite", {"thinking_budget": 0}, 0.3),         # does not know levels
    ])
    async def test_thinking_is_off_or_minimal(self, model, thinking, temperature):
        route = _gemini_route(model).mock(return_value=_gemini("ok"))
        await _collect(GeminiService("k", model))
        config = _sent(route)["generationConfig"]
        # The SDK writes the inner names like this; the API takes both spellings.
        assert config["thinkingConfig"] == thinking
        assert config["maxOutputTokens"] == MAX_OUTPUT_TOKENS
        assert config.get("temperature") == temperature

    async def test_schema_is_sent(self):
        route = _gemini_route("gemini-4-neon").mock(return_value=_gemini("{}"))
        await _collect(GeminiService("k", "gemini-4-neon"), schema=SCHEMA)
        config = _sent(route)["generationConfig"]
        assert config["responseMimeType"] == "application/json"
        assert config["responseJsonSchema"] == SCHEMA

    async def test_cut_off_answer_is_reported(self):
        _gemini_route("gemini-3.6-flash").mock(return_value=_gemini("half", finish_reason="MAX_TOKENS"))
        svc = GeminiService("k")
        assert await _collect(svc) == "half"
        assert svc.cut_off is True

    @pytest.mark.parametrize("finish_reason, message", [
        ("STOP", "empty response"), ("MAX_TOKENS", "thinking"), ("SAFETY", "declined.*SAFETY")])
    async def test_empty_answer_is_explained(self, finish_reason, message):
        _gemini_route("gemini-3.6-flash").mock(return_value=_gemini(finish_reason=finish_reason))
        with pytest.raises(ProviderModelError, match=message):
            await _collect(GeminiService("k"))

    async def test_bad_key(self):
        _gemini_route("gemini-3.6-flash").mock(return_value=httpx.Response(
            400, json={"error": {"code": 400, "message": "bad", "status": "INVALID_ARGUMENT",
                                 "details": [{"reason": "API_KEY_INVALID"}]}}))
        with pytest.raises(ProviderAuthError):
            await _collect(GeminiService("k"))

    async def test_list_models_keeps_text_models(self):
        def model(name, methods=("generateContent",)):
            return {"name": f"models/{name}", "supportedGenerationMethods": list(methods)}
        respx.get(url__startswith=f"{GEMINI}/models").mock(return_value=httpx.Response(200, json={"models": [
            model("gemini-3.6-flash"), model("gemini-4-neon"), model("gemini-4-live"),
            model("gemini-embedding-2", ["embedContent"]), model("gemini-nano-banana-3"),
            model("gemini-3.8-flash-tts"), model("gemma-4-31b-it")]}))
        assert await GeminiService("k").list_models() == ["gemini-4-neon", "gemini-3.6-flash"]


# ── SDK not installed ────────────────────────────────────────────────────────

def test_anthropic_missing_sdk_raises_unavailable(monkeypatch):
    monkeypatch.setitem(sys.modules, "anthropic", None)  # forces ImportError on `import anthropic`
    with pytest.raises(ProviderUnavailableError, match="anthropic not installed"):
        AnthropicService(api_key="sk-test")
