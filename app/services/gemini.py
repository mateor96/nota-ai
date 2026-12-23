import logging
import re
from typing import AsyncGenerator

from . import MAX_OUTPUT_TOKENS, ONLY_THINKING
from .exceptions import ProviderAuthError, ProviderError, ProviderModelError, ProviderUnavailableError

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gemini-3.6-flash"

# The models that know the thinking level "minimal" (aistudio.google.com/docs,
# "Thinking", 2026-12-23). The others start at "low"; none from version 3 on
# can be told not to think at all.
_MINIMAL_THINKING_PREFIXES = ("gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite",
                              "gemini-3-flash", "gemini-helium")

# models.list also has the ones for pictures, speech, robots and so on.
_NOT_FOR_TEXT = re.compile(
    r"image|tts|embed|live|audio|speech|robotics|banana|computer-use|transcribe|translate|voice|music")


def _model_config(model: str) -> dict:
    if model.startswith(("gemini-2", "gemini-1")):
        # Version 2.5 counts thinking in tokens and 0 is off. The older ones
        # don't think, and reject being asked about it.
        config: dict = {"temperature": 0.3}
        if model.startswith("gemini-2.5"):
            config["thinking_config"] = {"thinking_budget": 0}
        return config
    # Later models ignore the temperature.
    level = "minimal" if model.startswith(_MINIMAL_THINKING_PREFIXES) else "low"
    return {"thinking_config": {"thinking_level": level}}


class GeminiService:
    def __init__(self, api_key: str, model: str = DEFAULT_MODEL):
        if not api_key:
            raise ProviderAuthError("Gemini API key is required.", provider="gemini")
        try:
            import google.genai as genai
            self._client = genai.Client(api_key=api_key)
        except ImportError:
            raise ProviderUnavailableError(
                "google-genai not installed. Run: uv add google-genai",
                provider="gemini",
            )
        self._model = model or DEFAULT_MODEL
        self.cut_off = False           # the last answer hit a length limit
        self.max_context = None

    def provider_name(self) -> str:
        return f"gemini/{self._model}"

    async def context_window(self) -> int | None:
        return 1_000_000   # every text model on offer

    async def stream_chat(self, prompt: str, schema: dict | None = None) -> AsyncGenerator[str, None]:
        """The answer as it is written; with `schema`, JSON that follows it."""
        self.cut_off = False
        config = {"max_output_tokens": MAX_OUTPUT_TOKENS, **_model_config(self._model)}
        if schema:
            config["response_mime_type"] = "application/json"
            config["response_json_schema"] = schema
        try:
            yielded_content = False
            finish_reason = ""
            stream = await self._client.aio.models.generate_content_stream(
                model=self._model, contents=prompt, config=config,
            )
            async for chunk in stream:
                if chunk.text:
                    yielded_content = True
                    yield chunk.text
                for candidate in chunk.candidates or []:
                    if candidate.finish_reason:
                        finish_reason = getattr(candidate.finish_reason, "value", str(candidate.finish_reason))
            self.cut_off = finish_reason == "MAX_TOKENS"
            # Don't return a blank summary silently — explain why.
            if not yielded_content:
                if self.cut_off:
                    message = ONLY_THINKING
                elif finish_reason in ("", "STOP"):
                    message = "The model returned an empty response."
                else:   # SAFETY, PROHIBITED_CONTENT, ...
                    message = f"The model declined to summarize this transcript ({finish_reason})."
                raise ProviderModelError(message, provider=self.provider_name())
        except ProviderError:
            raise
        except Exception as e:
            msg = str(e)
            if "API_KEY" in msg.upper() or "401" in msg or "403" in msg:
                raise ProviderAuthError(f"Invalid Gemini API key: {e}", provider=self.provider_name())
            raise ProviderUnavailableError(f"Gemini error: {e}", provider=self.provider_name())

    async def list_models(self) -> list[str]:
        """The text models this key can use."""
        names = []
        async for m in await self._client.aio.models.list(config={"page_size": 1000}):
            name = (m.name or "").removeprefix("models/")
            if name.startswith("gemini-") and "generateContent" in (m.supported_actions or []) \
                    and not _NOT_FOR_TEXT.search(name):
                names.append(name)
        # Highest version first.
        return sorted(names, reverse=True)

    async def check_health(self) -> bool:
        try:
            resp = await self._client.aio.models.generate_content(
                model=self._model, contents="say ok"
            )
            return bool(resp.text)
        except Exception:
            return False
