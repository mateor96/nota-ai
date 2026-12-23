"""Tests for app.services.factory — provider dispatch and the cloud model lists."""
from __future__ import annotations

import asyncio

import pytest

from app.services.anthropic_svc import AnthropicService
from app.services.exceptions import ProviderAuthError
from app.services import factory
from app.services.factory import CLOUD_MODELS, get_summarizer, list_cloud_models
from app.services.gemini import GeminiService
from app.services.lmstudio import LMStudioService
from app.services.ollama import OllamaService
from app.services.openai_svc import OpenAIService


# ── get_summarizer ───────────────────────────────────────────────────────────

def test_get_summarizer_lmstudio():
    svc = get_summarizer({"provider": "lmstudio"})
    assert isinstance(svc, LMStudioService)


def test_get_summarizer_ollama():
    svc = get_summarizer({"provider": "ollama"})
    assert isinstance(svc, OllamaService)


def test_get_summarizer_uses_provided_base_url():
    svc = get_summarizer({"provider": "lmstudio", "base_url": "http://custom:9999"})
    assert svc.base_url == "http://custom:9999"


def test_get_summarizer_lmstudio_default_base_url():
    svc = get_summarizer({"provider": "lmstudio", "base_url": ""})
    assert svc.base_url == "http://localhost:1234"


def test_get_summarizer_ollama_default_base_url():
    svc = get_summarizer({"provider": "ollama", "base_url": ""})
    assert svc.base_url == "http://localhost:11434"


def test_get_summarizer_defaults_to_lmstudio_when_no_provider():
    svc = get_summarizer({})
    assert isinstance(svc, LMStudioService)


def test_get_summarizer_unknown_provider_raises():
    with pytest.raises(ValueError, match="Unknown provider"):
        get_summarizer({"provider": "made-up-provider"})


def test_get_summarizer_gemini_requires_key():
    with pytest.raises(ProviderAuthError):
        get_summarizer({"provider": "gemini", "api_key": ""})


def test_get_summarizer_anthropic_requires_key():
    with pytest.raises(ProviderAuthError):
        get_summarizer({"provider": "anthropic", "api_key": ""})


def test_get_summarizer_openai_requires_key():
    with pytest.raises(ProviderAuthError):
        get_summarizer({"provider": "openai", "api_key": ""})


def test_get_summarizer_anthropic_with_key():
    svc = get_summarizer({"provider": "anthropic", "api_key": "sk-test"})
    assert isinstance(svc, AnthropicService)


def test_get_summarizer_openai_with_key():
    svc = get_summarizer({"provider": "openai", "api_key": "sk-test"})
    assert isinstance(svc, OpenAIService)


def test_get_summarizer_gemini_with_key():
    svc = get_summarizer({"provider": "gemini", "api_key": "abc"})
    assert isinstance(svc, GeminiService)


# ── list_cloud_models ────────────────────────────────────────────────────────

# Shut down, or with an announced shutdown date, on 2026-12-23.
GONE = {
    "gpt-5", "gpt-5-mini", "gpt-4.1", "gpt-4.1-mini", "gpt-4o", "gpt-4o-mini",
    "gemini-2.5-pro", "gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-pro",
    "claude-sonnet-4-5", "claude-opus-4-5",
}


@pytest.mark.parametrize("provider", ["anthropic", "openai", "gemini"])
def test_built_in_lists_offer_no_retired_model_and_contain_the_default(provider):
    assert not GONE & set(CLOUD_MODELS[provider])
    svc = get_summarizer({"provider": provider, "api_key": "k"})
    assert svc._model in CLOUD_MODELS[provider]


async def test_model_list_without_a_key_is_the_built_in_one(monkeypatch):
    monkeypatch.setattr(factory, "get_summarizer", lambda cfg: pytest.fail("no key, nobody to ask"))
    out = await list_cloud_models("openai", "")
    assert out["models"] == CLOUD_MODELS["openai"]
    assert "API key" in out["note"]
    assert "error" not in out          # the page takes that as "no list"


class _Lists:
    def __init__(self, result):
        self.result = result

    async def list_models(self):
        if isinstance(self.result, Exception):
            raise self.result
        if self.result == "slow":
            await asyncio.sleep(5)
        return self.result


async def test_model_list_with_a_key_comes_from_the_provider(monkeypatch):
    seen = []
    monkeypatch.setattr(factory, "get_summarizer", lambda cfg: seen.append(cfg) or _Lists(["new-1"]))
    out = await list_cloud_models("gemini", "key-1")
    assert out["models"] == ["new-1"] and "note" not in out
    assert seen == [{"provider": "gemini", "api_key": "key-1"}]


@pytest.mark.parametrize("result", [RuntimeError("401 key-1 is bad"), "slow", []])
async def test_model_list_falls_back_when_the_provider_does_not_answer(monkeypatch, result):
    monkeypatch.setattr(factory, "_LIST_TIMEOUT_S", 0.05)
    monkeypatch.setattr(factory, "get_summarizer", lambda cfg: _Lists(result))
    out = await list_cloud_models("anthropic", "key-1")
    assert out["models"] == CLOUD_MODELS["anthropic"]
    assert "key-1" not in str(out)
