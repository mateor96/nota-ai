"""Reading an entry and managing the archive:
playback, click-to-seek, karaoke highlight, keyboard shortcuts, the archive
list with search, rename and delete, and the export buttons.
"""
from __future__ import annotations

import pytest

pytest.importorskip("playwright.sync_api")

from .conftest import open_archive, open_entry, shown_title  # noqa: E402

A = "aaaaaaaa-0000-4000-8000-000000000001"
B = "bbbbbbbb-0000-4000-8000-000000000002"


@pytest.fixture
def entry(page, server, tone):
    """alpha.wav in the archive, with three seconds of audio, opened."""
    server.seed(A, "alpha.wav", audio=tone("alpha.wav"))
    open_entry(page, "alpha.wav")
    page.wait_for_function("audioPlayer.readyState >= 1")
    return page


def _time(page) -> float:
    return page.evaluate("audioPlayer.currentTime")


class TestPlayback:
    def test_clicking_a_word_seeks_and_plays(self, entry):
        entry.click(".w >> nth=5")                   # second turn, starts at 1.55 s
        entry.wait_for_function("!audioPlayer.paused && audioPlayer.currentTime >= 1.5")
        entry.evaluate("audioPlayer.pause()")

    def test_clicking_a_turn_seeks_to_its_start(self, entry):
        entry.click(".turn >> nth=1 >> .turn-meta")
        entry.wait_for_function("!audioPlayer.paused && audioPlayer.currentTime >= 1.25")
        entry.evaluate("audioPlayer.pause()")

    def test_karaoke_highlight_follows_playback(self, entry):
        entry.click(".w >> nth=4")                   # "Reply", 1.30-1.50 s
        entry.wait_for_selector(".w.is-active")
        entry.evaluate("audioPlayer.pause()")
        entry.wait_for_function("document.querySelectorAll('.w.is-spoken').length >= 4")
        assert entry.locator(".w.is-active").count() == 1
        # Seeking back takes the trail back with it.
        entry.evaluate("audioPlayer.currentTime = 0")
        entry.wait_for_function("document.querySelectorAll('.w.is-spoken').length === 0")

    def test_keyboard_shortcuts(self, entry):
        entry.evaluate("document.activeElement.blur()")
        entry.keyboard.press("Space")
        entry.wait_for_function("!audioPlayer.paused")
        entry.keyboard.press("k")
        entry.wait_for_function("audioPlayer.paused")

        entry.evaluate("audioPlayer.currentTime = 0")
        entry.keyboard.press("ArrowRight")
        entry.wait_for_function("Math.abs(audioPlayer.currentTime - 2) < 0.05")
        entry.keyboard.press("ArrowLeft")
        entry.wait_for_function("audioPlayer.currentTime < 0.05")
        entry.keyboard.press("l")
        entry.wait_for_function("audioPlayer.currentTime > 2.5")   # 5 s forward, capped at the end
        entry.keyboard.press("j")
        entry.wait_for_function("audioPlayer.currentTime < 0.05")

        # Paragraph hops seek AND play; wait until playback has really moved on
        # from the seek target before pausing again.
        entry.keyboard.press("ArrowDown")            # next paragraph starts at 1.3 s
        entry.wait_for_function("!audioPlayer.paused && audioPlayer.currentTime > 1.4")
        entry.keyboard.press("ArrowUp")              # back to the first, at 0.1 s
        entry.wait_for_function("!audioPlayer.paused && audioPlayer.currentTime > 0.2 && audioPlayer.currentTime < 1.2")
        entry.keyboard.press("k")
        entry.wait_for_function("audioPlayer.paused")

        entry.keyboard.press("?")
        assert entry.is_visible("#shortcuts-overlay")
        entry.keyboard.press("Escape")
        assert not entry.is_visible("#shortcuts-overlay")

    def test_leaving_the_entry_stops_playback(self, entry):
        """The player goes away with the entry; nothing would be left to stop it with."""
        entry.click(".w >> nth=0")
        entry.wait_for_function("!audioPlayer.paused")
        open_archive(entry)
        assert entry.evaluate("audioPlayer.paused")

    def test_a_missing_audio_file_is_not_a_script_error(self, page, server, tone):
        audio = tone("alpha.wav")
        server.seed(A, "alpha.wav", audio=audio)
        page.route("**/archive/*/audio", lambda route: route.fulfill(status=404))
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        open_entry(page, "alpha.wav")
        page.click(".w >> nth=2")
        page.wait_for_function("!!audioPlayer.error")
        page.click(".w >> nth=3")
        page.wait_for_timeout(300)
        assert errors == []

    def test_shortcuts_do_not_fire_while_typing_a_name(self, entry):
        entry.click(".chip-input >> nth=0")
        entry.keyboard.type("k j l")
        assert entry.evaluate("audioPlayer.paused")
        assert entry.input_value(".chip-input >> nth=0") == "k j l"


class TestArchive:
    def test_list_search_rename_delete(self, page, server):
        server.seed(A, "alpha.wav")
        server.seed(B, "beta.wav")
        open_archive(page)
        page.wait_for_selector(".archive-entry >> nth=1")
        assert page.locator(".archive-entry").count() == 2

        page.fill("#archive-search", "beta")
        page.wait_for_function("document.querySelectorAll('.archive-entry').length === 1")
        assert page.inner_text(".entry-name") == "beta.wav"
        assert page.locator(".entry-snippet mark").count() >= 1
        page.fill("#archive-search", "nothing-matches-this")
        page.wait_for_selector(".archive-empty")
        page.fill("#archive-search", "")
        page.wait_for_function("document.querySelectorAll('.archive-entry').length === 2")

        row = page.locator(".archive-entry:has(.entry-name:text-is('alpha.wav'))")
        row.locator(".entry-rename-btn").click()
        page.keyboard.type("Alpha renamed")
        page.keyboard.press("Enter")
        page.wait_for_selector(".entry-name:text-is('Alpha renamed')")
        page.wait_for_timeout(300)
        assert server.entry(A)["filename"] == "Alpha renamed"
        assert server.entry(B)["filename"] == "beta.wav"

        page.locator(".archive-entry:has(.entry-name:text-is('beta.wav')) .entry-delete").click()
        page.wait_for_function("document.querySelectorAll('.archive-entry').length === 1")
        assert any(kind == "confirm" and "beta.wav" in text for kind, text in page.dialogs)
        assert server.entry(B) is None and server.entry(A) is not None

    def test_title_rename_in_the_open_entry(self, page, server):
        server.seed(A, "alpha.wav")
        open_entry(page, "alpha.wav")
        page.click(".rename-title-btn")
        page.keyboard.type("Retitled")
        page.keyboard.press("Enter")
        page.wait_for_timeout(300)
        assert shown_title(page) == "Retitled"
        assert server.entry(A)["filename"] == "Retitled"
        # Escape abandons an edit.
        page.click(".rename-title-btn")
        page.keyboard.type("Not this")
        page.keyboard.press("Escape")
        page.wait_for_timeout(300)
        assert shown_title(page) == "Retitled"
        assert server.entry(A)["filename"] == "Retitled"


class TestExports:
    def test_a_name_with_dollar_signs_is_exported_as_typed(self, page, server):
        server.seed(A, "alpha.wav")
        open_entry(page, "alpha.wav")
        page.fill(".chip-input >> nth=0", "Cash $& Co")
        with page.expect_download() as download:
            page.click(".dl-btn:has-text('TXT')")
        assert "Cash $& Co: " in open(download.value.path(), encoding="utf-8").read()

    def test_txt_and_markdown_downloads_carry_the_speaker_names(self, page, server):
        server.seed(A, "alpha.wav")
        open_entry(page, "alpha.wav")
        page.fill(".chip-input >> nth=0", "Alice")
        for label, suffix in (("TXT", ".txt"), ("Markdown", ".md")):
            with page.expect_download() as download:
                page.click(f"button.dl-btn:has-text('{label}')")
            assert download.value.suggested_filename.endswith(suffix)
            text = open(download.value.path(), encoding="utf-8").read()
            assert "Opening of alpha here." in text
            assert "Alice" in text and "SPEAKER_00" not in text

    def test_copy_puts_the_transcript_on_the_clipboard(self, page, server):
        server.seed(A, "alpha.wav")
        open_entry(page, "alpha.wav")
        page.click("#copy-btn")
        page.wait_for_function("document.getElementById('copy-btn').textContent.includes('Copied')")
        copied = page.evaluate("navigator.clipboard.readText()")
        assert "Opening of alpha here." in copied and "[Speaker 00 00:00]" in copied

    def test_pdf_opens_a_print_view(self, page, server):
        server.seed(A, "alpha.wav")
        open_entry(page, "alpha.wav")
        with page.expect_popup() as popup:
            page.click("button.dl-btn:has-text('PDF')")
        popup.value.evaluate("window.print = () => {}")   # no print dialog in the test
        assert "Opening of alpha here." in popup.value.inner_text("body")
        popup.value.close()
