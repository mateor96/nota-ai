"""Tests for app.services.ollama — NDJSON streaming, error mapping, health check."""
from __future__ import annotations

import json

import httpx
import pytest
import respx

from app.services.exceptions import ProviderModelError, ProviderUnavailableError
from app.services import LOCAL_MAX_OUTPUT_TOKENS
from app.services.ollama import OllamaService

URL = "http://localhost:11434"


# ── basic properties ─────────────────────────────────────────────────────────

def test_provider_name_includes_model():
    assert OllamaService(model="llama3:8b").provider_name() == "ollama/llama3:8b"


def test_default_base_url():
    assert OllamaService().base_url == "http://localhost:11434"


def test_default_model():
    assert OllamaService().model == "llama3.2:3b"


def test_base_url_strips_trailing_slash():
    assert OllamaService(base_url="http://host:11434/").base_url == "http://host:11434"


# ── stream_chat: happy path ─────────────────────────────────────────────

@respx.mock
async def test_stream_chat_yields_ndjson_tokens():
    ndjson = (
        json.dumps({"message": {"content": "Hello"}, "done": False}).encode() + b"\n"
        + json.dumps({"message": {"content": " world"}, "done": False}).encode() + b"\n"
        + json.dumps({"message": {"content": ""}, "done": True}).encode() + b"\n"
    )
    respx.post(f"{URL}/api/chat").mock(return_value=httpx.Response(200, content=ndjson))
    svc = OllamaService(base_url=URL)
    tokens = [t async for t in svc.stream_chat("hello")]
    assert tokens == ["Hello", " world"]


@respx.mock
async def test_stream_chat_stops_on_done_flag():
    ndjson = (
        json.dumps({"message": {"content": "x"}, "done": True}).encode() + b"\n"
        + json.dumps({"message": {"content": "AFTER"}, "done": False}).encode() + b"\n"
    )
    respx.post(f"{URL}/api/chat").mock(return_value=httpx.Response(200, content=ndjson))
    svc = OllamaService(base_url=URL)
    tokens = [t async for t in svc.stream_chat("hello")]
    assert tokens == ["x"]


@respx.mock
async def test_stream_chat_skips_invalid_json_lines():
    ndjson = (
        b"this is not json\n"
        + json.dumps({"message": {"content": "valid"}, "done": False}).encode() + b"\n"
        + json.dumps({"done": True}).encode() + b"\n"
    )
    respx.post(f"{URL}/api/chat").mock(return_value=httpx.Response(200, content=ndjson))
    svc = OllamaService(base_url=URL)
    tokens = [t async for t in svc.stream_chat("hello")]
    assert tokens == ["valid"]


@respx.mock
async def test_stream_chat_skips_blank_lines():
    ndjson = (
        b"\n"
        + json.dumps({"message": {"content": "x"}, "done": False}).encode() + b"\n"
        + b"\n"
        + json.dumps({"done": True}).encode() + b"\n"
    )
    respx.post(f"{URL}/api/chat").mock(return_value=httpx.Response(200, content=ndjson))
    svc = OllamaService(base_url=URL)
    tokens = [t async for t in svc.stream_chat("hello")]
    assert tokens == ["x"]


# ── stream_chat: request payload ─────────────────────────────────────────

@respx.mock
async def test_stream_chat_sends_model_in_payload():
    route = respx.post(f"{URL}/api/chat").mock(
        return_value=httpx.Response(
            200,
            content=json.dumps({"message": {"content": "ok"}, "done": False}).encode() + b"\n"
            + json.dumps({"done": True}).encode() + b"\n",
        )
    )
    svc = OllamaService(base_url=URL, model="llama3:8b")
    [_ async for _ in svc.stream_chat("hello")]
    body = json.loads(route.calls.last.request.read())
    assert body["model"] == "llama3:8b"
    assert body["stream"] is True


@respx.mock
async def test_stream_chat_includes_transcript():
    route = respx.post(f"{URL}/api/chat").mock(
        return_value=httpx.Response(
            200,
            content=json.dumps({"message": {"content": "ok"}, "done": False}).encode() + b"\n"
            + json.dumps({"done": True}).encode() + b"\n",
        )
    )
    svc = OllamaService(base_url=URL)
    [_ async for _ in svc.stream_chat("UNIQUE_MARKER")]
    body = route.calls.last.request.read().decode()
    assert "UNIQUE_MARKER" in body


# ── stream_chat: error paths ─────────────────────────────────────────────

@respx.mock
async def test_stream_chat_404_with_pull_hint():
    respx.post(f"{URL}/api/chat").mock(return_value=httpx.Response(404, content=b"not found"))
    svc = OllamaService(base_url=URL, model="missing")
    with pytest.raises(ProviderModelError, match="ollama pull missing"):
        [_ async for _ in svc.stream_chat("hello")]


@respx.mock
async def test_stream_chat_400_surfaces_body():
    respx.post(f"{URL}/api/chat").mock(return_value=httpx.Response(400, content=b'{"error":"bad params"}'))
    svc = OllamaService(base_url=URL)
    with pytest.raises(ProviderModelError, match="bad params"):
        [_ async for _ in svc.stream_chat("hello")]


@respx.mock
async def test_stream_chat_connect_error_raises_unavailable():
    respx.post(f"{URL}/api/chat").mock(side_effect=httpx.ConnectError("no route"))
    svc = OllamaService(base_url=URL)
    with pytest.raises(ProviderUnavailableError, match="ollama serve"):
        [_ async for _ in svc.stream_chat("hello")]


@respx.mock
async def test_stream_chat_timeout_raises_unavailable():
    respx.post(f"{URL}/api/chat").mock(side_effect=httpx.ReadTimeout("slow"))
    svc = OllamaService(base_url=URL)
    with pytest.raises(ProviderUnavailableError, match="timed out"):
        [_ async for _ in svc.stream_chat("hello")]


# ── check_health ─────────────────────────────────────────────────────────────

@respx.mock
async def test_check_health_returns_true_on_200():
    respx.get(f"{URL}/api/tags").mock(return_value=httpx.Response(200, json={"models": []}))
    assert await OllamaService(base_url=URL).check_health() is True


@respx.mock
async def test_check_health_returns_false_on_connect_error():
    respx.get(f"{URL}/api/tags").mock(side_effect=httpx.ConnectError("no route"))
    assert await OllamaService(base_url=URL).check_health() is False


@respx.mock
async def test_check_health_returns_false_on_500():
    respx.get(f"{URL}/api/tags").mock(return_value=httpx.Response(500))
    assert await OllamaService(base_url=URL).check_health() is False


# ── thinking off, context, structured answers ────────────────────────────────

def _answer(*messages, **final) -> httpx.Response:
    lines = [{"message": m, "done": False} for m in messages] + [{"message": {}, "done": True, **final}]
    return httpx.Response(200, content="".join(json.dumps(x) + "\n" for x in lines).encode())


@respx.mock
async def test_thinking_is_off_and_schema_is_sent():
    route = respx.post(f"{URL}/api/chat").mock(return_value=_answer({"content": "{}"}))
    schema = {"type": "object"}
    [_ async for _ in OllamaService(base_url=URL).stream_chat("hello", schema=schema)]
    body = json.loads(route.calls.last.request.read())
    assert body["think"] is False
    assert body["format"] == schema
    assert body["options"]["num_predict"] == LOCAL_MAX_OUTPUT_TOKENS


@respx.mock
async def test_context_is_made_large_enough_for_the_prompt():
    """Ollama's own default would silently drop most of a long transcript."""
    respx.post(f"{URL}/api/show").mock(return_value=httpx.Response(200, json={
        "model_info": {"general.architecture": "llama", "llama.context_length": 20_000}}))
    route = respx.post(f"{URL}/api/chat").mock(return_value=_answer({"content": "x"}))
    svc = OllamaService(base_url=URL)

    prompt = "word " * 6_000            # some 6,000 tokens
    [_ async for _ in svc.stream_chat(prompt)]
    assert json.loads(route.calls.last.request.read())["options"]["num_ctx"] > 6_000 + LOCAL_MAX_OUTPUT_TOKENS

    assert await svc.context_window() == 20_000
    [_ async for _ in svc.stream_chat(prompt * 3)]     # never more than the model has
    assert json.loads(route.calls.last.request.read())["options"]["num_ctx"] == 20_000


@respx.mock
async def test_context_window_unknown():
    respx.post(f"{URL}/api/show").mock(return_value=httpx.Response(404))
    assert await OllamaService(base_url=URL).context_window() is None


@respx.mock
async def test_only_thinking_is_explained():
    respx.post(f"{URL}/api/chat").mock(return_value=_answer({"thinking": "hm"}))
    with pytest.raises(ProviderModelError, match="output budget thinking"):
        [_ async for _ in OllamaService(base_url=URL).stream_chat("hello")]


@respx.mock
async def test_cut_off_answer_is_reported():
    respx.post(f"{URL}/api/chat").mock(return_value=_answer({"content": "half"}, done_reason="length"))
    svc = OllamaService(base_url=URL)
    assert [t async for t in svc.stream_chat("hello")] == ["half"]
    assert svc.cut_off is True


@respx.mock
async def test_error_in_the_stream_is_reported():
    respx.post(f"{URL}/api/chat").mock(return_value=httpx.Response(200, content=b'{"error": "out of memory"}\n'))
    with pytest.raises(ProviderModelError, match="out of memory"):
        [_ async for _ in OllamaService(base_url=URL).stream_chat("hello")]


@respx.mock
async def test_model_that_does_not_know_the_think_option_is_asked_without_it():
    """Ollama 0.12.4 rejects even think=false for a model it does not list as thinking."""
    route = respx.post(f"{URL}/api/chat").mock(side_effect=[
        httpx.Response(400, json={"error": "library/m does not support thinking"}),
        _answer({"content": "fine"}), _answer({"content": "again"})])
    svc = OllamaService(base_url=URL)
    assert [t async for t in svc.stream_chat("hello")] == ["fine"]
    assert [t async for t in svc.stream_chat("hello")] == ["again"]
    assert ["think" in json.loads(c.request.read()) for c in route.calls] == [True, False, False]
