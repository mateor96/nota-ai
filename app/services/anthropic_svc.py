import logging
import re
from typing import AsyncGenerator

from . import MAX_OUTPUT_TOKENS, ONLY_THINKING
from .exceptions import ProviderAuthError, ProviderModelError, ProviderUnavailableError

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-haiku-5-5"

# How to keep a model from thinking differs by model
# (platform.claude.com/docs, "Thinking configuration", 2026-12-23). These take
# {"type": "disabled"}; Sonnet 5.5 has a value of its own; every other current
# model rejects both with a 400 and is asked for low effort instead.
_THINKING_CAN_BE_DISABLED = {
    "claude-haiku-5-5", "claude-haiku-4-5",
    "claude-sonnet-5", "claude-sonnet-4-6",
    "claude-opus-5", "claude-opus-4-8", "claude-opus-4-7", "claude-opus-4-6", "claude-opus-4-5",
}


def _thinking_params(model: str) -> dict:
    name = re.sub(r"-\d{8}$", "", model)   # claude-haiku-4-5-20251001
    if name in _THINKING_CAN_BE_DISABLED:
        return {"thinking": {"type": "disabled"}}
    if name == "claude-sonnet-5-5":
        return {"thinking": {"type": "between_tools"}}
    return {"output_config": {"effort": "low"}}


class AnthropicService:
    def __init__(self, api_key: str, model: str = DEFAULT_MODEL):
        if not api_key:
            raise ProviderAuthError("Anthropic API key is required.", provider="anthropic")
        try:
            import anthropic
            self._client = anthropic.AsyncAnthropic(api_key=api_key)
        except ImportError:
            raise ProviderUnavailableError(
                "anthropic not installed. Run: uv add anthropic",
                provider="anthropic",
            )
        self._model = model or DEFAULT_MODEL
        self.cut_off = False           # the last answer hit a length limit
        self.max_context = None

    def provider_name(self) -> str:
        return f"anthropic/{self._model}"

    async def context_window(self) -> int | None:
        # The smallest among the current models (Haiku 4.5; most have 1M).
        # The longest recording the app takes is some 30,000 tokens.
        return 200_000

    async def stream_chat(self, prompt: str, schema: dict | None = None) -> AsyncGenerator[str, None]:
        """The answer as it is written; with `schema`, JSON that follows it."""
        import anthropic
        self.cut_off = False
        params = _thinking_params(self._model)
        if schema:
            params["output_config"] = {
                **params.get("output_config", {}),
                "format": {"type": "json_schema", "schema": schema},
            }
        # No temperature: current models reject any value but the default.
        try:
            yielded_content = False
            async with self._client.messages.stream(
                model=self._model,
                max_tokens=MAX_OUTPUT_TOKENS,
                messages=[{"role": "user", "content": prompt}],
                **params,
            ) as stream:
                async for token in stream.text_stream:
                    yielded_content = True
                    yield token
                stop_reason = (await stream.get_final_message()).stop_reason
            if stop_reason == "refusal":
                raise ProviderModelError(
                    "The model declined to summarize this transcript. Try a different model.",
                    provider=self.provider_name(),
                )
            # schema_enforcement_failed: the JSON may be broken off anywhere.
            self.cut_off = stop_reason in ("max_tokens", "model_context_window_exceeded",
                                           "schema_enforcement_failed")
            # Don't return a blank summary silently — explain why.
            if not yielded_content:
                raise ProviderModelError(
                    ONLY_THINKING if stop_reason == "max_tokens"
                    else "The model returned an empty response.",
                    provider=self.provider_name(),
                )
        except anthropic.AuthenticationError as e:
            raise ProviderAuthError(f"Invalid Anthropic API key: {e}", provider=self.provider_name())
        except anthropic.NotFoundError as e:
            raise ProviderModelError(f"Model not found: {e}", provider=self.provider_name())
        except anthropic.APIConnectionError as e:
            raise ProviderUnavailableError(f"Cannot reach Anthropic API: {e}", provider=self.provider_name())
        except anthropic.APIStatusError as e:
            raise ProviderModelError(f"Anthropic rejected the request: {e}", provider=self.provider_name())

    async def list_models(self) -> list[str]:
        """The models this key can use, newest first."""
        return [m.id async for m in self._client.models.list(limit=1000)
                if getattr(m, "lifecycle", "active") != "retired"]

    async def check_health(self) -> bool:
        # Looks the model up instead of asking it something: a model that
        # always thinks has nothing to say within a few tokens.
        try:
            return bool(await self._client.models.retrieve(self._model))
        except Exception:
            return False
