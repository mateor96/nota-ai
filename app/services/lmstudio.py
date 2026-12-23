import json
import logging
from typing import AsyncGenerator

import httpx

from . import LOCAL_MAX_OUTPUT_TOKENS, ONLY_THINKING
from .exceptions import ProviderModelError, ProviderUnavailableError

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "http://localhost:1234"
DEFAULT_MODEL = ""  # empty = use whatever LM Studio has loaded

# Generous read timeout: nothing arrives while the model is being loaded and
# then reads the transcript. For an hour of talk the first word of the answer
# took two minutes to come (35B model, cold start).
_TIMEOUT = httpx.Timeout(connect=10.0, read=600.0, write=30.0, pool=5.0)


def _error_message(err) -> str | None:
    if isinstance(err, dict):
        return err.get("message") or str(err)
    return err if isinstance(err, str) else None


def _extract_error_message(body: str) -> str:
    try:
        data = json.loads(body)
        message = _error_message(data.get("error")) if isinstance(data, dict) else None
        if message:
            return message
    except json.JSONDecodeError:
        pass
    return (body or "no detail").strip()[:300]


class LMStudioService:
    def __init__(self, base_url: str = DEFAULT_BASE_URL, model: str = DEFAULT_MODEL):
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self.model = model or DEFAULT_MODEL
        self.cut_off = False           # the last answer hit a length limit
        self.max_context: int | None = None   # what the model could be loaded with

    def provider_name(self) -> str:
        return f"lmstudio/{self.model}" if self.model else "lmstudio"

    def _payload(self, prompt: str, **extra) -> dict:
        payload = {
            "messages": [{"role": "user", "content": prompt}],
            # No thinking: measured, it was 85-95 % of the output, and it could
            # use up the whole budget before the answer began.
            # Models without a thinking mode accept the value too.
            "reasoning_effort": "none",
            **extra,
        }
        if self.model:
            payload["model"] = self.model
        return payload

    async def _loaded_context(self, client: httpx.AsyncClient) -> int | None:
        """Context length the model is loaded with; None if it is not loaded,
        or if this version of LM Studio does not say."""
        resp = await client.get(f"{self.base_url}/api/v1/models")
        resp.raise_for_status()
        for m in resp.json().get("models", []):
            if m.get("type") != "llm" or (self.model and m.get("key") != self.model):
                continue
            for instance in m.get("loaded_instances") or []:
                length = (instance.get("config") or {}).get("context_length")
                if isinstance(length, int) and length > 0:
                    self.max_context = m.get("max_context_length")
                    return length
        return None

    async def context_window(self) -> int | None:
        """Tokens the loaded model has room for, or None if unknown.

        How much that is depends on how the model is loaded, not on the
        model: the same one was seen with 262,144 and with 8,192 tokens. For a
        model that is not loaded yet nobody can tell, so it is loaded first,
        by the smallest request there is - the summary would do that anyway.
        """
        try:
            async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
                length = await self._loaded_context(client)
                if length is None:
                    resp = await client.post(
                        f"{self.base_url}/v1/chat/completions",
                        json=self._payload("Hi", max_tokens=1),
                    )
                    resp.raise_for_status()
                    length = await self._loaded_context(client)
                return length
        except (httpx.HTTPError, ValueError, AttributeError):
            # Including "cannot connect": the request itself reports that.
            logger.info("LM Studio did not report a context length", exc_info=True)
            return None

    async def stream_chat(self, prompt: str, schema: dict | None = None) -> AsyncGenerator[str, None]:
        """The answer as it is written; with `schema`, JSON that follows it."""
        self.cut_off = False
        payload = self._payload(
            prompt, stream=True, max_tokens=LOCAL_MAX_OUTPUT_TOKENS, temperature=0.3)
        if schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "summary", "strict": True, "schema": schema},
            }

        try:
            async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
                async with client.stream(
                    "POST", f"{self.base_url}/v1/chat/completions", json=payload
                ) as response:
                    if response.status_code >= 400:
                        await response.aread()
                        msg = _extract_error_message(response.text)
                        if response.status_code == 404:
                            raise ProviderModelError(
                                f"Model not found in LM Studio: {msg}",
                                provider=self.provider_name(),
                            )
                        raise ProviderModelError(
                            f"LM Studio rejected the request: {msg}",
                            provider=self.provider_name(),
                        )
                    yielded_content = False
                    reasoning: list[str] = []
                    finish_reason = None
                    async for line in response.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        data = line[6:]
                        if data == "[DONE]":
                            break
                        try:
                            event = json.loads(data)
                        except json.JSONDecodeError:
                            continue
                        # Once streaming, errors arrive as an event under a
                        # 200 status - a prompt that is too long, for one.
                        error = _error_message(event.get("error")) if isinstance(event, dict) else None
                        if error:
                            raise ProviderModelError(
                                f"LM Studio reported an error: {error}",
                                provider=self.provider_name(),
                            )
                        try:
                            choice = event["choices"][0]
                            delta = choice.get("delta", {})
                        except (KeyError, IndexError, TypeError):
                            continue
                        # Thinking streams in a separate field. It isn't the
                        # answer, so don't surface it — but keep it: see below.
                        thought = delta.get("reasoning_content") or delta.get("reasoning")
                        if thought:
                            reasoning.append(thought)
                        content = delta.get("content") or ""
                        if content:
                            yielded_content = True
                            yield content
                        if choice.get("finish_reason"):
                            finish_reason = choice["finish_reason"]

                    self.cut_off = finish_reason == "length"
                    if not yielded_content and schema:
                        # With some models LM Studio files a JSON answer under
                        # reasoning although there was none.
                        text = "".join(reasoning)
                        if text.lstrip().startswith("{"):
                            yielded_content = True
                            yield text

                    # No answer text came back. Don't return an empty summary
                    # silently — explain why so the user can act.
                    if not yielded_content:
                        raise ProviderModelError(
                            ONLY_THINKING if reasoning or self.cut_off
                            else "The model returned an empty response.",
                            provider=self.provider_name(),
                        )
        except httpx.ConnectError:
            raise ProviderUnavailableError(
                f"Cannot connect to LM Studio at {self.base_url}. Is it running?",
                provider=self.provider_name(),
            )
        except httpx.ReadTimeout:
            raise ProviderUnavailableError(
                "LM Studio timed out. The model may still be loading.",
                provider=self.provider_name(),
            )

    async def check_health(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{self.base_url}/v1/models")
                return resp.status_code == 200
        except Exception:
            return False
