import asyncio
import logging

from . import anthropic_svc, gemini, openai_svc
from .anthropic_svc import AnthropicService
from .exceptions import ProviderUnavailableError
from .gemini import GeminiService
from .lmstudio import LMStudioService
from .ollama import OllamaService
from .openai_svc import OpenAIService

logger = logging.getLogger(__name__)

# What the model picker offers when the provider cannot be asked: no key yet, or
# no connection. With a key, list_cloud_models() asks the provider. Checked
# against the model and deprecation pages of all three on 2026-12-23; models
# with an announced shutdown date and previews are left out.
CLOUD_MODELS = {
    "anthropic": [
        "claude-fable-5-2",
        "claude-opus-5-6",
        "claude-sonnet-5-6",
        "claude-haiku-5-5",
        "claude-opus-5-5",
        "claude-sonnet-5-5",
        "claude-opus-5",
        "claude-sonnet-5",
        "claude-opus-4-8",
        "claude-opus-4-7",
        "claude-sonnet-4-6",
        "claude-haiku-4-5",
    ],
    "openai": [
        "gpt-6.3-astra",
        "gpt-6.2-sol",
        "gpt-6.1-terra",
        "gpt-6-luna",
        "gpt-5.6-terra",
        "gpt-5.5",
        "gpt-5.4-mini",
    ],
    "gemini": [
        "gemini-4-neon",
        "gemini-4-carbon",
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
        "gemini-2.5-flash-lite",
    ],
}

_DEFAULT_MODELS = {
    "anthropic": anthropic_svc.DEFAULT_MODEL,
    "openai": openai_svc.DEFAULT_MODEL,
    "gemini": gemini.DEFAULT_MODEL,
}

# The picker waits for this; better a built-in list than a frozen dialog.
_LIST_TIMEOUT_S = 8.0


async def list_cloud_models(provider: str, api_key: str) -> dict:
    """{"models": [...], "default": ...} from the provider itself if `api_key`
    is given and works, else the built-in list. "note" says why it is the
    built-in one, "default" is the model to suggest."""
    fallback = {"models": CLOUD_MODELS[provider], "default": _DEFAULT_MODELS[provider]}
    if not api_key:
        return {**fallback, "note": "Built-in list. Enter an API key to see the models it can use."}
    try:
        svc = get_summarizer({"provider": provider, "api_key": api_key})
        models = await asyncio.wait_for(svc.list_models(), _LIST_TIMEOUT_S)
    except Exception as e:
        # Not only ProviderError: each SDK has its own exceptions, and none of
        # them is a reason to leave the user without a list.
        logger.warning("Could not load the model list of %s: %s", provider, type(e).__name__)
        reason = str(e) if isinstance(e, ProviderUnavailableError) else \
            "The provider's model list could not be loaded (check the key and the connection)."
        return {**fallback, "note": f"{reason} Showing the built-in list."}
    return {**fallback, "models": models} if models else fallback


def get_summarizer(cfg: dict):
    provider = cfg.get("provider") or "lmstudio"
    base_url = cfg.get("base_url") or ""
    model    = cfg.get("model") or ""
    api_key  = cfg.get("api_key") or ""

    if provider == "lmstudio":
        return LMStudioService(base_url=base_url or "http://localhost:1234", model=model)
    if provider == "ollama":
        return OllamaService(base_url=base_url or "http://localhost:11434", model=model)
    if provider == "gemini":
        return GeminiService(api_key=api_key, model=model)
    if provider == "anthropic":
        return AnthropicService(api_key=api_key, model=model)
    if provider == "openai":
        return OpenAIService(api_key=api_key, model=model)
    raise ValueError(f"Unknown provider: {provider!r}")
