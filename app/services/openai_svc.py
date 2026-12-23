import logging
import re
from typing import AsyncGenerator

from . import MAX_OUTPUT_TOKENS, ONLY_THINKING
from .exceptions import ProviderAuthError, ProviderModelError, ProviderUnavailableError

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gpt-6.1-terra"

# Models from before reasoning: they reject reasoning_effort and take a
# temperature. For all later ones it is the other way round.
_NON_REASONING_PREFIXES = ("gpt-4", "gpt-3", "chatgpt-4")
# Models whose page on developers.openai.com lists the effort "none"
# (2026-12-23). The other current ones answer it with a 400; "low" is the
# least that every reasoning model accepts, so it is also the choice for a
# model not known here.
_NO_REASONING_PREFIXES = ("gpt-5.1", "gpt-5.2", "gpt-5.4", "gpt-5.5", "gpt-5.6",
                          "gpt-6.1-terra", "gpt-6-luna")

# GET /v1/models lists everything the key can use. What is left after this is
# what answers a text prompt on /v1/chat/completions ("-pro" models do not).
_NOT_FOR_CHAT = re.compile(
    r"audio|realtime|image|tts|transcribe|search|codex|instruct|embed|moderation|live|cyber|-pro\b"
    r"|-\d{4}-\d{2}-\d{2}$|-\d{4}(-preview)?$")   # dated snapshots of a model also listed by name


def _is_reasoning_model(model: str) -> bool:
    return not model.startswith(_NON_REASONING_PREFIXES)


def _model_params(model: str) -> dict:
    if not _is_reasoning_model(model):
        # gpt-4o writes at most 16,384 tokens and rejects a higher cap.
        return {"temperature": 0.3, "max_completion_tokens": min(MAX_OUTPUT_TOKENS, 16_384)}
    return {
        "reasoning_effort": "none" if model.startswith(_NO_REASONING_PREFIXES) else "low",
        "max_completion_tokens": MAX_OUTPUT_TOKENS,
    }


class OpenAIService:
    def __init__(self, api_key: str, model: str = DEFAULT_MODEL):
        if not api_key:
            raise ProviderAuthError("OpenAI API key is required.", provider="openai")
        try:
            from openai import AsyncOpenAI
            self._client = AsyncOpenAI(api_key=api_key)
        except ImportError:
            raise ProviderUnavailableError(
                "openai not installed. Run: uv add openai",
                provider="openai",
            )
        self._model = model or DEFAULT_MODEL
        self.cut_off = False           # the last answer hit a length limit
        self.max_context = None

    def provider_name(self) -> str:
        return f"openai/{self._model}"

    async def context_window(self) -> int | None:
        # The smallest among the models that can be chosen (gpt-4o; current
        # ones have 400K to 1M). The longest recording the app takes is some
        # 30,000 tokens.
        return 128_000

    async def stream_chat(self, prompt: str, schema: dict | None = None) -> AsyncGenerator[str, None]:
        """The answer as it is written; with `schema`, JSON that follows it."""
        import openai
        self.cut_off = False
        params: dict = {
            "model": self._model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
            **_model_params(self._model),
        }
        if schema:
            params["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "summary", "strict": True, "schema": schema},
            }
        try:
            yielded_content = False
            refusal = ""
            finish_reason = None
            stream = await self._client.chat.completions.create(**params)
            async for chunk in stream:
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                if choice.delta.content:
                    yielded_content = True
                    yield choice.delta.content
                refusal += choice.delta.refusal or ""
                finish_reason = choice.finish_reason or finish_reason
            if refusal or finish_reason == "content_filter":
                raise ProviderModelError(
                    f"The model declined to summarize this transcript. {refusal}".strip(),
                    provider=self.provider_name(),
                )
            self.cut_off = finish_reason == "length"
            # Don't return a blank summary silently — explain why.
            if not yielded_content:
                raise ProviderModelError(
                    ONLY_THINKING if self.cut_off else "The model returned an empty response.",
                    provider=self.provider_name(),
                )
        except openai.AuthenticationError as e:
            raise ProviderAuthError(f"Invalid OpenAI API key: {e}", provider=self.provider_name())
        except openai.NotFoundError as e:
            raise ProviderModelError(f"Model not found: {e}", provider=self.provider_name())
        except openai.APIConnectionError as e:
            raise ProviderUnavailableError(f"Cannot reach OpenAI API: {e}", provider=self.provider_name())
        except openai.APIStatusError as e:
            raise ProviderModelError(f"OpenAI rejected the request: {e}", provider=self.provider_name())

    async def list_models(self) -> list[str]:
        """The chat models this key can use, newest first."""
        models = [m async for m in self._client.models.list()
                  if m.id.startswith(("gpt-", "chatgpt-")) and not _NOT_FOR_CHAT.search(m.id)]
        return [m.id for m in sorted(models, key=lambda m: m.created or 0, reverse=True)]

    async def check_health(self) -> bool:
        import openai
        try:
            resp = await self._client.chat.completions.create(
                model=self._model,
                messages=[{"role": "user", "content": "say ok"}],
                max_completion_tokens=16,
            )
            return bool(resp.choices)
        except (openai.AuthenticationError, openai.NotFoundError):
            return False
        except Exception:
            return False
