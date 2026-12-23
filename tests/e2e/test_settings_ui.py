"""Settings dialog: the stored API key only changes on purpose.

The server rule (POST /settings): a non-empty "api_key" replaces the key,
"clear_api_key": true removes it, anything else leaves it alone. The dialog
must never send an empty key as a side effect, and must offer the removal.
"""
from __future__ import annotations

import json

import keyring
import pytest

pytest.importorskip("playwright.sync_api")

from app import keychain  # noqa: E402

KEY = "sk-synthetic-0000"


@pytest.fixture
def settings(page):
    """Open the dialog on a page whose model list never leaves the test."""
    page.route("**/models", lambda route: route.fulfill(json={"models": ["stub-model-a", "stub-model-b"]}))
    posted: list[dict] = []
    page.on(
        "request",
        lambda r: posted.append(json.loads(r.post_data))
        if r.method == "POST" and r.url.endswith("/settings") else None,
    )

    def open_dialog() -> None:
        page.click(".settings-btn")
        page.wait_for_selector("#sf-model:not([disabled])")

    page.open_settings = open_dialog
    page.posted = posted
    return page


def _stored() -> str | None:
    return keyring.get_password(keychain.SERVICE, keychain.USERNAME)


def _save(page) -> None:
    with page.expect_response(lambda r: r.request.method == "POST" and r.url.endswith("/settings")):
        page.click("#settings-save-btn")


def test_saving_a_local_provider_sends_no_key_and_keeps_the_stored_one(settings):
    keyring.set_password(keychain.SERVICE, keychain.USERNAME, KEY)
    settings.open_settings()
    settings.click(".provider-tile:has-text('LM Studio')")
    settings.wait_for_selector("#sf-model:not([disabled])")
    _save(settings)

    assert len(settings.posted) == 1
    assert "api_key" not in settings.posted[0]
    assert "clear_api_key" not in settings.posted[0]
    assert _stored() == KEY


def test_saving_a_cloud_provider_with_an_untouched_key_field_sends_no_key(settings):
    keyring.set_password(keychain.SERVICE, keychain.USERNAME, KEY)
    settings.open_settings()
    settings.click(".provider-tile:has-text('OpenAI')")
    settings.wait_for_selector("#sf-key")
    settings.wait_for_selector("#sf-model:not([disabled])")
    _save(settings)

    assert "api_key" not in settings.posted[0]
    assert settings.posted[0]["provider"] == "openai"
    assert _stored() == KEY


def test_switching_between_providers_and_saving_never_sends_an_empty_key(settings):
    keyring.set_password(keychain.SERVICE, keychain.USERNAME, KEY)
    settings.open_settings()
    for tile in ("Anthropic", "Ollama", "Gemini", "LM Studio"):
        settings.click(f".provider-tile:has-text('{tile}')")
        settings.wait_for_selector("#sf-model:not([disabled])")
        _save(settings)
    assert len(settings.posted) == 4
    assert all("api_key" not in body for body in settings.posted)
    assert _stored() == KEY


def test_typed_key_is_saved_and_then_shown_as_stored(settings):
    settings.open_settings()
    settings.click(".provider-tile:has-text('OpenAI')")
    settings.wait_for_selector("#sf-model:not([disabled])")
    assert settings.locator("#sf-key-remove").count() == 0      # nothing stored yet
    settings.fill("#sf-key", f"  {KEY}  ")
    _save(settings)

    assert settings.posted[0]["api_key"] == KEY
    assert _stored() == KEY
    settings.wait_for_selector("#sf-key-remove")
    assert settings.input_value("#sf-key") == ""                # the key does not linger in the field


def test_stored_key_can_be_removed_explicitly(settings):
    keyring.set_password(keychain.SERVICE, keychain.USERNAME, KEY)
    settings.open_settings()
    settings.click(".provider-tile:has-text('OpenAI')")
    settings.wait_for_selector("#sf-model:not([disabled])")
    _save(settings)
    settings.posted.clear()

    with settings.expect_response(lambda r: r.request.method == "POST" and r.url.endswith("/settings")):
        settings.click("#sf-key-remove")
    assert settings.dialogs and settings.dialogs[-1][0] == "confirm"
    assert settings.posted == [{"clear_api_key": True}]         # the key, and nothing but the key
    assert _stored() is None
    settings.wait_for_function("!document.getElementById('sf-key-remove')")
    assert "removed" in settings.inner_text("#sf-key-status")

    # The other settings were left as saved.
    cfg = settings.evaluate("fetch('/settings').then(r => r.json())")
    assert cfg["provider"] == "openai" and cfg["api_key_set"] is False


def test_removal_is_offered_while_a_local_provider_is_selected(settings):
    keyring.set_password(keychain.SERVICE, keychain.USERNAME, KEY)
    settings.open_settings()                                    # LM Studio is the default provider
    assert settings.locator("#sf-key").count() == 0
    with settings.expect_response(lambda r: r.request.method == "POST" and r.url.endswith("/settings")):
        settings.click("#sf-key-remove")
    assert _stored() is None


def test_declining_the_confirmation_keeps_the_key(page, server):
    keyring.set_password(keychain.SERVICE, keychain.USERNAME, KEY)
    page.route("**/models", lambda route: route.fulfill(json={"models": ["stub-model-a"]}))
    page.evaluate("window.confirm = () => false")   # the user says no
    page.click(".settings-btn")
    page.wait_for_selector("#sf-key-remove")
    page.click("#sf-key-remove")
    page.wait_for_timeout(300)
    assert _stored() == KEY
    assert page.locator("#sf-key-remove").count() == 1
