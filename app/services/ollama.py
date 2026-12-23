import json
import logging
from typing import AsyncGenerator

import httpx

from . import LOCAL_MAX_OUTPUT_TOKENS, ONLY_THINKING
from .exceptions import ProviderModelError, ProviderUnavailableError
from .tokens import estimate_tokens

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL = "llama3.2:3b"

# See lmstudio.py: nothing arrives until the model has read the transcript.
_TIMEOUT = httpx.Timeout(connect=10.0, read=600.0, write=30.0, pool=5.0)


class OllamaService:
    def __init__(self, base_url: str = DEFAULT_BASE_URL, model: str = DEFAULT_MODEL):
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self.model = model or DEFAULT_MODEL
        self.cut_off = False           # the last answer hit a length limit
        self.max_context: int | None = None
        self._knows_think = True       # the model takes the "think" option

    def provider_name(self) -> str:
        return f"ollama/{self.model}"

    async def context_window(self) -> int | None:
        """The model's own maximum, or None if unknown. Unlike LM Studio,
        Ollama loads the model with the context a request asks for."""
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.post(f"{self.base_url}/api/show", json={"model": self.model})
                resp.raise_for_status()
                info = resp.json().get("model_info") or {}
            # The key starts with the architecture: "llama.context_length".
            self.max_context = next(
                (v for k, v in info.items()
                 if k.endswith(".context_length") and isinstance(v, int) and v > 0), None)
        except (httpx.HTTPError, ValueError, AttributeError):
            logger.info("Ollama did not report a context length", exc_info=True)
        return self.max_context

    async def stream_chat(self, prompt: str, schema: dict | None = None) -> AsyncGenerator[str, None]:
        """The answer as it is written; with `schema`, JSON that follows it."""
        self.cut_off = False
        # Without num_ctx Ollama uses its default, on many machines 4,096
        # tokens - ten minutes of talk.
        num_ctx = estimate_tokens(prompt) + LOCAL_MAX_OUTPUT_TOKENS
        if self.max_context:
            num_ctx = min(num_ctx, self.max_context)
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
            "options": {
                "temperature": 0.3,
                "num_predict": LOCAL_MAX_OUTPUT_TOKENS,
                "num_ctx": num_ctx,
            },
        }
        if self._knows_think:
            payload["think"] = False
        if schema:
            payload["format"] = schema

        try:
            async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
                async with client.stream(
                    "POST", f"{self.base_url}/api/chat", json=payload
                ) as response:
                    if response.status_code >= 400:
                        await response.aread()
                        body = (response.text or "").strip()
                        if self._knows_think and "does not support thinking" in body:
                            # Seen with Ollama 0.12.4: for a model it does not
                            # list as a thinking one, even "off" is an error.
                            self._knows_think = False
                            async for token in self.stream_chat(prompt, schema):
                                yield token
                            return
                        if response.status_code == 404:
                            raise ProviderModelError(
                                f"Model '{self.model}' not found. Run: ollama pull {self.model}",
                                provider=self.provider_name(),
                            )
                        raise ProviderModelError(
                            f"Ollama rejected the request: {body[:300] or 'no detail'}",
                            provider=self.provider_name(),
                        )
                    yielded_content = False
                    saw_reasoning = False
                    async for line in response.aiter_lines():
                        if not line:
                            continue
                        try:
                            chunk = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if chunk.get("error"):
                            raise ProviderModelError(
                                f"Ollama reported an error: {chunk['error']}",
                                provider=self.provider_name(),
                            )
                        message = chunk.get("message", {})
                        # Thinking streams in a field of its own; it's not the
                        # answer, so don't surface it.
                        if message.get("thinking"):
                            saw_reasoning = True
                        content = message.get("content", "")
                        if content:
                            yielded_content = True
                            yield content
                        if chunk.get("done", False):
                            self.cut_off = chunk.get("done_reason") == "length"
                            break

                    # Don't return a blank summary silently — explain why.
                    if not yielded_content:
                        raise ProviderModelError(
                            ONLY_THINKING if saw_reasoning or self.cut_off
                            else "The model returned an empty response.",
                            provider=self.provider_name(),
                        )
        except httpx.ConnectError:
            raise ProviderUnavailableError(
                f"Cannot connect to Ollama at {self.base_url}. Run: ollama serve",
                provider=self.provider_name(),
            )
        except httpx.ReadTimeout:
            raise ProviderUnavailableError(
                "Ollama timed out. The model may still be loading — try again.",
                provider=self.provider_name(),
            )

    async def check_health(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{self.base_url}/api/tags")
                return resp.status_code == 200
        except Exception:
            return False
