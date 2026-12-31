"""What the page contributes to the macOS call recorder: the way in and the way back."""
from __future__ import annotations

import pytest

pytest.importorskip("playwright.sync_api")

from .conftest import open_archive, result_visible, upload  # noqa: E402


def _entry(page, server, tone, name: str) -> str:
    """Transcribe a file and leave the page; returns the entry's id."""
    upload(page, tone(name))
    page.wait_for_function("name => document.getElementById('result-title').textContent === name", arg=name)
    entry_id = page.evaluate("currentEntryId")
    page.goto("about:blank")
    return entry_id


def _wait_shown(page, name: str) -> None:
    page.wait_for_function(
        "name => document.getElementById('result-title').textContent === name"
        " && getComputedStyle(document.getElementById('result-section')).display !== 'none'", arg=name)


class TestLinkToATranscript:
    def test_opens_the_entry_once(self, page, server, tone):
        entry_id = _entry(page, server, tone, "call.wav")
        page.goto(f"{server.url}/#entry={entry_id}")
        _wait_shown(page, "call.wav")
        assert page.evaluate("location.hash") == ""
        page.reload()
        page.wait_for_load_state("networkidle")
        assert not result_visible(page)

    def test_works_in_a_page_that_is_already_open(self, page, server, tone):
        entry_id = _entry(page, server, tone, "call.wav")
        page.goto(server.url)
        open_archive(page)
        page.evaluate("id => { location.hash = `entry=${id}`; }", entry_id)
        _wait_shown(page, "call.wav")

    @pytest.mark.parametrize("value", ["../settings", "a/b", "%22%3E%3Cimg%3E", ""])
    def test_ignores_what_is_not_an_id(self, page, server, value):
        requests = []
        page.on("request", lambda r: requests.append(r.url))
        page.goto(f"{server.url}/#entry={value}")
        page.wait_for_load_state("networkidle")
        assert not any("/archive/" in url or url.endswith("/settings") for url in requests)
        assert not result_visible(page)

    def test_says_so_when_the_entry_is_gone(self, page, server):
        page.goto(f"{server.url}/#entry=no-such-entry")
        page.wait_for_selector("text=That transcript is no longer in the archive.")


def test_record_tab_leads_to_the_recorder(page, server):
    page.goto(server.url)
    assert not page.is_visible("#call-recorder-link")
    page.click("#mode-record-btn")
    assert page.get_attribute("#call-recorder-link", "href") == "nota-recorder://show"
    assert page.is_visible("#call-recorder-link")
