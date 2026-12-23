"""Tests for app.services.lmstudio — SSE streaming, error mapping, health check."""
from __future__ import annotations

import json

import httpx
import pytest
import respx

from app.services.exceptions import ProviderModelError, ProviderUnavailableError
from app.services import LOCAL_MAX_OUTPUT_TOKENS
from app.services.lmstudio import LMStudioService, _extract_error_message

URL = "http://localhost:1234"


# ── _extract_error_message ───────────────────────────────────────────────────

def test_extract_error_dict_with_message():
    body = '{"error": {"message": "something broke", "code": 400}}'
    assert _extract_error_message(body) == "something broke"


def test_extract_error_string_value():
    body = '{"error": "context window exceeded"}'
    assert _extract_error_message(body) == "context window exceeded"


def test_extract_error_dict_without_message_key():
    body = '{"error": {"type": "x"}}'
    out = _extract_error_message(body)
    assert "type" in out  # falls back to str() of dict


def test_extract_error_invalid_json_returns_raw():
    body = "not json — just bad request text"
    assert _extract_error_message(body) == "not json — just bad request text"


def test_extract_error_empty_string():
    assert _extract_error_message("") == "no detail"


def test_extract_error_truncates_long_body():
    body = "x" * 1000
    assert len(_extract_error_message(body)) <= 300


# ── provider_name ────────────────────────────────────────────────────────────

def test_provider_name_no_model():
    assert LMStudioService(model="").provider_name() == "lmstudio"


def test_provider_name_with_model():
    assert LMStudioService(model="qwen/qwen3-vl-30b").provider_name() == "lmstudio/qwen/qwen3-vl-30b"


def test_default_base_url():
    assert LMStudioService().base_url == "http://localhost:1234"


def test_base_url_strips_trailing_slash():
    assert LMStudioService(base_url="http://host:1234/").base_url == "http://host:1234"


# ── stream_chat: happy path ─────────────────────────────────────────────

@respx.mock
async def test_stream_chat_yields_tokens():
    sse = (
        b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n'
        b'data: {"choices":[{"delta":{"content":" world"}}]}\n'
        b'data: [DONE]\n'
    )
    respx.post(f"{URL}/v1/chat/completions").mock(return_value=httpx.Response(200, content=sse))
    svc = LMStudioService(base_url=URL)
    tokens = [t async for t in svc.stream_chat("hello")]
    assert tokens == ["Hello", " world"]


@respx.mock
async def test_stream_chat_skips_done_marker():
    sse = (
        b'data: {"choices":[{"delta":{"content":"x"}}]}\n'
        b'data: [DONE]\n'
        b'data: {"choices":[{"delta":{"content":"AFTER"}}]}\n'  # should never be yielded
    )
    respx.post(f"{URL}/v1/chat/completions").mock(return_value=httpx.Response(200, content=sse))
    svc = LMStudioService(base_url=URL)
    tokens = [t async for t in svc.stream_chat("hello")]
    assert tokens == ["x"]
    assert "AFTER" not in tokens


@respx.mock
async def test_stream_chat_ignores_malformed_chunks():
    sse = (
        b'data: not json\n'
        b'data: {"choices":[{"delta":{"content":"valid"}}]}\n'
        b'data: {"choices":[{}]}\n'  # delta missing
        b'data: {}\n'  # no choices
    )
    respx.post(f"{URL}/v1/chat/completions").mock(return_value=httpx.Response(200, content=sse))
    svc = LMStudioService(base_url=URL)
    tokens = [t async for t in svc.stream_chat("hello")]
    assert tokens == ["valid"]


@respx.mock
async def test_stream_chat_ignores_keepalive_and_blank_lines():
    sse = (
        b'\n'
        b': keepalive\n'
        b'data: {"choices":[{"delta":{"content":"ok"}}]}\n'
        b'\n'
    )
    respx.post(f"{URL}/v1/chat/completions").mock(return_value=httpx.Response(200, content=sse))
    svc = LMStudioService(base_url=URL)
    tokens = [t async for t in svc.stream_chat("hello")]
    assert tokens == ["ok"]


# ── stream_chat: request payload ─────────────────────────────────────────

@respx.mock
async def test_stream_chat_omits_model_field_when_unset():
    route = respx.post(f"{URL}/v1/chat/completions").mock(
        return_value=httpx.Response(200, content=b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n')
    )
    svc = LMStudioService(base_url=URL, model="")
    [_ async for _ in svc.stream_chat("hello")]
    body = route.calls.last.request.read()
    payload = json.loads(body)
    assert "model" not in payload
    assert payload["stream"] is True


@respx.mock
async def test_stream_chat_passes_model_field_when_set():
    route = respx.post(f"{URL}/v1/chat/completions").mock(
        return_value=httpx.Response(200, content=b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n')
    )
    svc = LMStudioService(base_url=URL, model="some-model")
    [_ async for _ in svc.stream_chat("hello")]
    body = route.calls.last.request.read()
    payload = json.loads(body)
    assert payload["model"] == "some-model"


@respx.mock
async def test_stream_chat_includes_transcript_in_prompt():
    route = respx.post(f"{URL}/v1/chat/completions").mock(
        return_value=httpx.Response(200, content=b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n')
    )
    svc = LMStudioService(base_url=URL)
    [_ async for _ in svc.stream_chat("UNIQUE_TRANSCRIPT_MARKER")]
    body = route.calls.last.request.read().decode()
    assert "UNIQUE_TRANSCRIPT_MARKER" in body


# ── stream_chat: error paths ─────────────────────────────────────────────

@respx.mock
async def test_stream_chat_400_surfaces_lmstudio_message():
    respx.post(f"{URL}/v1/chat/completions").mock(
        return_value=httpx.Response(
            400,
            content=b'{"error": {"message": "Multiple models loaded"}}',
        )
    )
    svc = LMStudioService(base_url=URL)
    with pytest.raises(ProviderModelError, match="Multiple models loaded"):
        [_ async for _ in svc.stream_chat("hello")]


@respx.mock
async def test_stream_chat_404_raises_model_error():
    respx.post(f"{URL}/v1/chat/completions").mock(
        return_value=httpx.Response(404, content=b'{"error": "model not found"}')
    )
    svc = LMStudioService(base_url=URL, model="missing")
    with pytest.raises(ProviderModelError, match="Model not found"):
        [_ async for _ in svc.stream_chat("hello")]


@respx.mock
async def test_stream_chat_500_raises_model_error():
    respx.post(f"{URL}/v1/chat/completions").mock(
        return_value=httpx.Response(500, content=b'{"error": "server crashed"}')
    )
    svc = LMStudioService(base_url=URL)
    with pytest.raises(ProviderModelError):
        [_ async for _ in svc.stream_chat("hello")]


@respx.mock
async def test_stream_chat_connect_error_raises_unavailable():
    respx.post(f"{URL}/v1/chat/completions").mock(side_effect=httpx.ConnectError("no route"))
    svc = LMStudioService(base_url=URL)
    with pytest.raises(ProviderUnavailableError, match="Cannot connect"):
        [_ async for _ in svc.stream_chat("hello")]


@respx.mock
async def test_stream_chat_timeout_raises_unavailable():
    respx.post(f"{URL}/v1/chat/completions").mock(side_effect=httpx.ReadTimeout("slow"))
    svc = LMStudioService(base_url=URL)
    with pytest.raises(ProviderUnavailableError, match="timed out"):
        [_ async for _ in svc.stream_chat("hello")]


# ── check_health ─────────────────────────────────────────────────────────────

@respx.mock
async def test_check_health_returns_true_when_models_endpoint_ok():
    respx.get(f"{URL}/v1/models").mock(return_value=httpx.Response(200, json={"data": []}))
    assert await LMStudioService(base_url=URL).check_health() is True


@respx.mock
async def test_check_health_returns_false_on_500():
    respx.get(f"{URL}/v1/models").mock(return_value=httpx.Response(500))
    assert await LMStudioService(base_url=URL).check_health() is False


@respx.mock
async def test_check_health_returns_false_on_connect_error():
    respx.get(f"{URL}/v1/models").mock(side_effect=httpx.ConnectError("no route"))
    assert await LMStudioService(base_url=URL).check_health() is False


# ── thinking off, structured answers, cut-off answers ────────────────────────

SCHEMA = {"type": "object", "properties": {}, "required": [], "additionalProperties": False}


def _stream(*deltas, finish="stop") -> httpx.Response:
    events = [{"choices": [{"delta": d}]} for d in deltas] + [{"choices": [{"delta": {}, "finish_reason": finish}]}]
    return httpx.Response(200, content="".join(f"data: {json.dumps(e)}\n\n" for e in events).encode())


@respx.mock
async def test_thinking_is_off_and_schema_is_sent():
    route = respx.post(f"{URL}/v1/chat/completions").mock(return_value=_stream({"content": "{}"}))
    [_ async for _ in LMStudioService(base_url=URL).stream_chat("hello", schema=SCHEMA)]
    payload = json.loads(route.calls.last.request.read())
    assert payload["reasoning_effort"] == "none"
    assert payload["response_format"] == {
        "type": "json_schema", "json_schema": {"name": "summary", "strict": True, "schema": SCHEMA}}
    assert payload["max_tokens"] == LOCAL_MAX_OUTPUT_TOKENS

    [_ async for _ in LMStudioService(base_url=URL).stream_chat("hello")]
    assert "response_format" not in json.loads(route.calls.last.request.read())


@respx.mock
async def test_only_thinking_is_explained():
    respx.post(f"{URL}/v1/chat/completions").mock(
        return_value=_stream({"reasoning_content": "Let me see"}, finish="length"))
    with pytest.raises(ProviderModelError, match="output budget thinking"):
        [_ async for _ in LMStudioService(base_url=URL).stream_chat("hello", schema=SCHEMA)]


@respx.mock
async def test_json_answer_filed_under_reasoning_is_used():
    respx.post(f"{URL}/v1/chat/completions").mock(
        return_value=_stream({"reasoning_content": '{"overview":'}, {"reasoning_content": ' "x"}'}))
    svc = LMStudioService(base_url=URL)
    assert "".join([t async for t in svc.stream_chat("hello", schema=SCHEMA)]) == '{"overview": "x"}'


@respx.mock
@pytest.mark.parametrize("finish, cut_off", [("stop", False), ("length", True)])
async def test_cut_off_answer_is_reported(finish, cut_off):
    respx.post(f"{URL}/v1/chat/completions").mock(return_value=_stream({"content": "half"}, finish=finish))
    svc = LMStudioService(base_url=URL)
    assert [t async for t in svc.stream_chat("hello")] == ["half"]
    assert svc.cut_off is cut_off


@respx.mock
async def test_error_event_in_the_stream_is_reported():
    """What LM Studio sends for a prompt that is too long: status 200, then this."""
    body = b'event: error\ndata: {"error":{"message":"greater than the context length"},"message":"x"}\n\n'
    respx.post(f"{URL}/v1/chat/completions").mock(return_value=httpx.Response(200, content=body))
    with pytest.raises(ProviderModelError, match="greater than the context length"):
        [_ async for _ in LMStudioService(base_url=URL).stream_chat("hello")]


# ── context_window ───────────────────────────────────────────────────────────

def _models(loaded: int | None) -> httpx.Response:
    instances = [] if loaded is None else [{"id": "m", "config": {"context_length": loaded}}]
    return httpx.Response(200, json={"models": [
        {"key": "other", "type": "llm", "max_context_length": 9,
         "loaded_instances": [{"id": "other", "config": {"context_length": 9}}]},
        {"key": "m", "type": "llm", "max_context_length": 262144, "loaded_instances": instances}]})


@respx.mock
async def test_context_window_is_what_the_model_is_loaded_with():
    respx.get(f"{URL}/api/v1/models").mock(return_value=_models(8192))
    svc = LMStudioService(base_url=URL, model="m")
    assert await svc.context_window() == 8192
    assert svc.max_context == 262144


@respx.mock
async def test_context_window_loads_a_model_that_is_not_loaded():
    respx.get(f"{URL}/api/v1/models").mock(side_effect=[_models(None), _models(4096)])
    load = respx.post(f"{URL}/v1/chat/completions").mock(return_value=httpx.Response(200, json={}))
    assert await LMStudioService(base_url=URL, model="m").context_window() == 4096
    sent = json.loads(load.calls.last.request.read())
    assert sent["model"] == "m" and sent["max_tokens"] == 1


@respx.mock
@pytest.mark.parametrize("answer", [
    httpx.Response(404), httpx.Response(200, content=b"not json"), httpx.ConnectError("down")])
async def test_context_window_unknown(answer):
    respx.get(f"{URL}/api/v1/models").mock(
        **({"side_effect": answer} if isinstance(answer, Exception) else {"return_value": answer}))
    assert await LMStudioService(base_url=URL, model="m").context_window() is None
