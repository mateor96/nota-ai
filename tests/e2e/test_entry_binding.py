"""Edits, downloads and summaries stay with the transcript they were made on.

The page used to keep one global "current id" that debounced and async
handlers read when they finally ran. Opening another entry - or a job
finishing in the background - in the meantime sent the write to whatever was
current by then.
"""
from __future__ import annotations

import pytest

pytest.importorskip("playwright.sync_api")

from .conftest import (  # noqa: E402
    job_row, open_archive, open_entry, result_visible, shown_text, shown_title, upload,
)

A = "aaaaaaaa-0000-4000-8000-000000000001"
B = "bbbbbbbb-0000-4000-8000-000000000002"


def _name_first_speaker(page, name: str) -> None:
    page.fill(".chip-input >> nth=0", name)


class TestSpeakerNames:
    def test_names_typed_on_a_just_finished_job_are_saved(self, page, server, tone):
        upload(page, tone("fresh.wav"))
        page.wait_for_selector(".chip-input")
        job_id = server.wait_job("fresh.wav")

        _name_first_speaker(page, "Anna Example")
        page.wait_for_timeout(1200)   # past the 600 ms debounce

        assert server.entry(job_id)["speaker_names"] == {"SPEAKER_00": "Anna Example"}
        # ...and they are what a later visit shows.
        page.reload()
        open_entry(page, "fresh.wav")
        assert page.input_value(".chip-input >> nth=0") == "Anna Example"

    def test_name_with_quotes_and_markup_is_shown_as_typed(self, page, server):
        """A name is text. Written into the page unescaped, a double quote cut
        it short in the name field, and markup in it was run as markup."""
        name = 'Dr. "Q" <img src=x onerror="window.__ran = 1"> & Co'
        server.seed(A, "alpha.wav")
        open_entry(page, "alpha.wav")
        _name_first_speaker(page, name)
        page.wait_for_timeout(1200)
        assert server.entry(A)["speaker_names"] == {"SPEAKER_00": name}

        page.reload()
        open_entry(page, "alpha.wav")
        assert page.input_value(".chip-input >> nth=0") == name
        assert page.text_content(".turn.SPEAKER_00 .turn-speaker") == name
        assert page.locator("#transcript img, #speaker-legend img").count() == 0
        # The print view is built from the same text.
        with page.expect_popup() as popup:
            page.click("button.dl-btn:has-text('PDF')")
        popup.value.evaluate("window.print = () => {}")
        assert popup.value.text_content(".spk >> nth=0") == name
        assert popup.value.locator("img").count() == 0
        popup.value.close()
        assert page.evaluate("window.__ran") is None

    def test_pending_save_goes_to_the_entry_it_was_typed_on(self, page, server):
        server.seed(A, "alpha.wav")
        server.seed(B, "beta.wav")
        open_entry(page, "alpha.wav")

        _name_first_speaker(page, "Typed On Alpha")
        open_entry(page, "beta.wav")          # well inside the debounce window
        page.wait_for_timeout(1200)

        assert server.entry(A)["speaker_names"] == {"SPEAKER_00": "Typed On Alpha"}
        assert server.entry(B)["speaker_names"] == {}

    def test_pending_save_is_sent_when_leaving_for_a_tab(self, page, server):
        server.seed(A, "alpha.wav")
        open_entry(page, "alpha.wav")
        _name_first_speaker(page, "Quick Edit")
        # The save must go out as part of leaving, not whenever the debounce
        # timer gets round to it: record PATCHes and look right after the click.
        page.evaluate("""() => {
          window.__patches = [];
          const realFetch = window.fetch;
          window.fetch = (url, opts) => {
            if (opts && opts.method === 'PATCH') window.__patches.push(String(url));
            return realFetch(url, opts);
          };
        }""")
        sent = page.evaluate("() => { document.querySelectorAll('.tab')[1].click(); return window.__patches.slice(); }")
        assert sent == [f"/archive/{A}/names"]
        page.wait_for_timeout(300)
        assert server.entry(A)["speaker_names"] == {"SPEAKER_00": "Quick Edit"}

    def test_pending_save_survives_a_reload(self, page, server):
        server.seed(A, "alpha.wav")
        open_entry(page, "alpha.wav")
        _name_first_speaker(page, "Before Reload")
        page.reload()                         # inside the debounce window
        page.wait_for_timeout(500)
        assert server.entry(A)["speaker_names"] == {"SPEAKER_00": "Before Reload"}


class TestBackgroundJob:
    def test_finished_job_does_not_replace_the_open_transcript(self, page, server, tone):
        server.seed(A, "alpha.wav")
        upload(page, tone("hold-job.wav"))
        job_row(page, "hold-job.wav").wait_for()
        open_entry(page, "alpha.wav")

        server.release("hold-job.wav")
        job_id = server.wait_job("hold-job.wav")
        notice = page.locator("#notices .notice", has_text="hold-job.wav")
        notice.wait_for()

        # Still reading alpha, and edits made now land on alpha.
        assert shown_title(page) == "alpha.wav"
        assert "alpha" in shown_text(page) and "hold-job" not in shown_text(page)
        _name_first_speaker(page, "Alpha Speaker")
        page.click(".rename-title-btn")
        page.keyboard.type("Alpha renamed")
        page.keyboard.press("Enter")
        page.wait_for_timeout(1200)
        assert server.entry(A)["speaker_names"] == {"SPEAKER_00": "Alpha Speaker"}
        assert server.entry(A)["filename"] == "Alpha renamed"
        assert server.entry(job_id)["speaker_names"] == {}
        assert server.entry(job_id)["filename"] == "hold-job.wav"

        # The notice is the way to the finished transcript.
        notice.locator(".notice-action").click()
        page.wait_for_function("document.getElementById('result-title').textContent === 'hold-job.wav'")
        assert "hold-job" in shown_text(page)
        _name_first_speaker(page, "Job Speaker")
        page.wait_for_timeout(1200)
        assert server.entry(job_id)["speaker_names"] == {"SPEAKER_00": "Job Speaker"}
        assert server.entry(A)["speaker_names"] == {"SPEAKER_00": "Alpha Speaker"}

    def test_edit_still_pending_when_the_notice_is_followed_stays_with_its_entry(self, page, server, tone):
        """The notice's Open goes straight from one transcript to the next,
        without passing a tab on the way - the one route on which nothing
        but openEntry() itself can send a save that is still waiting."""
        server.seed(A, "alpha.wav")
        upload(page, tone("hold-job.wav"))
        job_row(page, "hold-job.wav").wait_for()
        open_entry(page, "alpha.wav")
        server.release("hold-job.wav")
        job_id = server.wait_job("hold-job.wav")
        notice = page.locator("#notices .notice", has_text="hold-job.wav")
        notice.wait_for()

        _name_first_speaker(page, "Typed On Alpha")
        notice.locator(".notice-action").click()      # well inside the debounce window
        page.wait_for_function("document.getElementById('result-title').textContent === 'hold-job.wav'")
        page.wait_for_timeout(1200)

        assert server.entry(A)["speaker_names"] == {"SPEAKER_00": "Typed On Alpha"}
        assert server.entry(job_id)["speaker_names"] == {}

    def test_finished_job_opens_by_itself_when_nothing_else_is_open(self, page, server, tone):
        upload(page, tone("hold-job.wav"))
        job_row(page, "hold-job.wav").wait_for()
        assert not result_visible(page)
        server.release("hold-job.wav")
        page.wait_for_function("document.getElementById('result-title').textContent === 'hold-job.wav'")
        assert "hold-job" in shown_text(page)
        # Its row has done its work.
        assert job_row(page, "hold-job.wav").count() == 0

    def test_opening_the_transcript_from_the_archive_list_retires_its_notice(self, page, server, tone):
        upload(page, tone("hold-job.wav"))
        job_row(page, "hold-job.wav").wait_for()
        open_archive(page)
        server.release("hold-job.wav")
        page.locator("#notices .notice", has_text="hold-job.wav").wait_for()
        assert page.text_content("#jobs-badge") == "1"

        page.click(".tab:has-text('Archive')")       # refresh the list, then open it there
        page.click(".archive-entry:has(.entry-name:text-is('hold-job.wav'))")
        page.wait_for_function("document.getElementById('result-title').textContent === 'hold-job.wav'")
        assert page.locator("#notices .notice").count() == 0
        assert page.text_content("#jobs-badge") == ""
        page.click(".tab:has-text('New')")
        assert job_row(page, "hold-job.wav").count() == 0

    def test_job_finishing_on_the_archive_list_announces_itself(self, page, server, tone):
        upload(page, tone("hold-job.wav"))
        job_row(page, "hold-job.wav").wait_for()
        open_archive(page)
        server.release("hold-job.wav")
        page.locator("#notices .notice", has_text="hold-job.wav").wait_for()
        assert not result_visible(page)
        assert page.is_visible("#archive-view")


class TestLateResponses:
    def test_download_uses_the_names_of_the_entry_it_was_clicked_on(self, page, server):
        server.seed(A, "alpha.wav")
        server.seed(B, "beta.wav")
        open_entry(page, "alpha.wav")
        _name_first_speaker(page, "Alice")
        page.wait_for_timeout(900)
        open_entry(page, "beta.wav")
        _name_first_speaker(page, "Bob")
        page.wait_for_timeout(900)
        open_entry(page, "alpha.wav")

        # Hold alpha's download back until beta is on screen.
        held = []
        page.route(f"**/archive/{A}/download/txt", lambda route: held.append(route))
        with page.expect_download() as download:
            page.click("button.dl-btn:has-text('TXT')")
            page.wait_for_function("true")    # let the click's request reach the route
            open_entry(page, "beta.wav")
            assert len(held) == 1
            held[0].continue_()
        text = open(download.value.path(), encoding="utf-8").read()
        assert "alpha" in text and "Alice" in text and "Bob" not in text

    def test_summary_request_is_not_redirected_to_another_entry(self, page, server):
        server.seed(A, "alpha.wav")
        server.seed(B, "beta.wav")
        summarized = []

        def summarize(route):
            summarized.append(route.request.url.rsplit("/", 1)[1])
            route.fulfill(
                content_type="text/event-stream",
                body='data: {"type": "done", "summary": "- synthetic summary"}\n\n',
            )

        page.route("**/summarize/*", summarize)
        held = []
        open_entry(page, "alpha.wav")
        page.route("**/settings", lambda route: held.append(route))
        page.click("#summarize-btn")
        page.wait_for_function("true")
        open_entry(page, "beta.wav")          # while the click is still waiting for /settings
        assert len(held) == 1
        held[0].continue_()
        page.wait_for_timeout(600)

        assert B not in summarized            # beta was never asked for
        assert page.text_content("#summarize-btn").strip() == "✦ Summarize"
        assert not page.is_visible("#summary-section")

    def test_summary_shows_on_the_entry_it_was_requested_for(self, page, server):
        server.seed(A, "alpha.wav")
        page.route("**/summarize/*", lambda route: route.fulfill(
            content_type="text/event-stream",
            body='data: {"type": "done", "summary": "- synthetic summary"}\n\n',
        ))
        open_entry(page, "alpha.wav")
        page.click("#summarize-btn")
        page.wait_for_selector("#summary-content li")
        assert "synthetic summary" in page.inner_text("#summary-content")
        assert "Regenerate" in page.text_content("#summarize-btn")

    def test_slow_entry_does_not_overwrite_the_one_opened_after_it(self, page, server):
        server.seed(A, "alpha.wav")
        server.seed(B, "beta.wav")
        open_archive(page)
        held = []
        page.route(f"**/archive/{A}", lambda route: held.append(route))
        page.click(".archive-entry:has(.entry-name:text-is('alpha.wav'))")
        page.wait_for_function("true")
        page.click(".tab:has-text('Archive')")
        page.click(".archive-entry:has(.entry-name:text-is('beta.wav'))")
        page.wait_for_function("document.getElementById('result-title').textContent === 'beta.wav'")
        held[0].continue_()
        page.wait_for_timeout(400)
        assert shown_title(page) == "beta.wav" and "beta" in shown_text(page)
