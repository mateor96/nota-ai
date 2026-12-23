"""Job rows: several jobs at once, reloads, failed uploads, a lost server."""
from __future__ import annotations

import shutil
import types

import pytest

pytest.importorskip("playwright.sync_api")

from app import db as db_module  # noqa: E402
from app import main as main_module  # noqa: E402
from app import pipeline as pipeline_module  # noqa: E402

from .conftest import (  # noqa: E402
    choose_file, job_row, open_archive, result_visible, shown_text, shown_title, upload,
)


def _state(row) -> str:
    return row.get_attribute("data-state")


def _wait_state(page, filename: str, state: str) -> None:
    page.wait_for_selector(
        f"#jobs-list .job[data-state='{state}']:has(.job-name:text-is('{filename}'))"
    )


def _title_is(page, name: str) -> None:
    page.wait_for_function(
        "name => document.getElementById('result-title').textContent === name"
        " && getComputedStyle(document.getElementById('result-section')).display !== 'none'",
        arg=name,
    )


class TestDecodeProgress:
    def test_bar_follows_the_decode(self, page, server, tone):
        """The decode reports how far it is; the row shows that, not a bar
        parked at 10 %. Half-way through the decode is 45 % of the job."""
        def shows(pct: str) -> None:
            page.wait_for_function(
                "pct => { const row = document.querySelector('#jobs-list .job');"
                " return row && row.querySelector('.stage-pct').textContent === pct + '%'"
                " && row.querySelector('.progress-fill').style.width === pct + '%'; }",
                arg=pct,
            )

        upload(page, tone("hold-half.wav"))
        shows("45")
        page.reload()                                # a fresh page gets it from /jobs
        shows("45")
        server.release("hold-half.wav")
        _title_is(page, "hold-half.wav")


class TestRunningJobStaysVisible:
    def test_after_a_reload(self, page, server, tone):
        upload(page, tone("hold-job.wav"))
        _wait_state(page, "hold-job.wav", "running")
        page.reload()

        _wait_state(page, "hold-job.wav", "running")
        row = job_row(page, "hold-job.wav")
        assert row.is_visible()
        assert row.locator(".stage-spinner").is_visible()
        # The reattached row follows the job to its end.
        server.release("hold-job.wav")
        _title_is(page, "hold-job.wav")
        assert "hold-job" in shown_text(page)

    def test_after_switching_views(self, page, server, tone):
        upload(page, tone("hold-job.wav"))
        _wait_state(page, "hold-job.wav", "running")
        open_archive(page)
        assert not job_row(page, "hold-job.wav").is_visible()
        assert page.text_content("#jobs-badge") == "1"   # still announced on the tab
        page.click(".tab:has-text('New')")
        assert job_row(page, "hold-job.wav").is_visible()
        assert _state(job_row(page, "hold-job.wav")) == "running"
        server.release("hold-job.wav")
        _title_is(page, "hold-job.wav")

    def test_job_started_in_another_tab_shows_up(self, page, context, server, tone):
        other = context.new_page()
        other.goto(server.url)
        upload(other, tone("hold-job.wav"))
        _wait_state(other, "hold-job.wav", "running")

        page.reload()
        _wait_state(page, "hold-job.wav", "running")
        # Both tabs follow the one job; neither starves the other.
        server.release("hold-job.wav")
        _title_is(page, "hold-job.wav")
        _title_is(other, "hold-job.wav")
        other.close()


class TestFinishedWhileAway:
    def test_job_that_finished_while_the_page_was_closed_is_offered(self, page, server, tone):
        upload(page, tone("hold-job.wav"))
        _wait_state(page, "hold-job.wav", "running")
        page.goto("about:blank")
        server.release("hold-job.wav")
        server.wait_job("hold-job.wav")

        page.goto(server.url)
        _wait_state(page, "hold-job.wav", "done")
        assert not result_visible(page)          # found, not forced on the user
        job_row(page, "hold-job.wav").locator(".job-open").click()
        _title_is(page, "hold-job.wav")
        assert "hold-job" in shown_text(page)

        # Once opened it is not offered again.
        page.reload()
        page.wait_for_timeout(500)
        assert job_row(page, "hold-job.wav").count() == 0

    def test_dismissed_job_stays_dismissed(self, page, server, tone):
        upload(page, tone("hold-job.wav"))
        _wait_state(page, "hold-job.wav", "running")
        page.goto("about:blank")
        server.release("hold-job.wav")
        server.wait_job("hold-job.wav")
        page.goto(server.url)
        _wait_state(page, "hold-job.wav", "done")
        job_row(page, "hold-job.wav").locator(".job-dismiss").click()
        assert job_row(page, "hold-job.wav").count() == 0
        page.reload()
        page.wait_for_timeout(500)
        assert job_row(page, "hold-job.wav").count() == 0
        assert len(server.entries()) == 1        # dismissing a row deletes nothing

    def test_finished_job_is_not_announced_to_a_browser_that_never_waited_for_it(self, page, browser, server, tone):
        upload(page, tone("clip.wav"))
        _title_is(page, "clip.wav")
        assert server.wait_job("clip.wav")       # GET /jobs still lists it as done

        fresh = browser.new_context()            # another browser profile: empty storage
        try:
            other = fresh.new_page()
            other.goto(server.url)
            other.wait_for_timeout(500)
            assert other.locator("#jobs-list .job").count() == 0
            assert other.text_content("#jobs-badge") == ""
        finally:
            fresh.close()

    def test_job_finished_before_a_server_restart_is_found_in_the_archive(self, page, server, tone):
        upload(page, tone("hold-job.wav"))
        _wait_state(page, "hold-job.wav", "running")
        page.goto("about:blank")
        server.release("hold-job.wav")
        server.wait_job("hold-job.wav")
        server.restart()                         # GET /jobs is empty now

        page.goto(server.url)
        _wait_state(page, "hold-job.wav", "done")
        job_row(page, "hold-job.wav").locator(".job-open").click()
        _title_is(page, "hold-job.wav")


class TestTwoUploads:
    def test_each_job_has_its_own_row_and_result(self, page, server, tone):
        upload(page, tone("hold-a.wav"))
        _wait_state(page, "hold-a.wav", "running")
        upload(page, tone("hold-b.wav"))
        _wait_state(page, "hold-b.wav", "running")
        assert page.locator("#jobs-list .job").count() == 2
        assert len(server.job_ids()) == 2

        # b finishes first: nothing else is open, so it is shown - as b.
        server.release("hold-b.wav")
        _title_is(page, "hold-b.wav")
        assert "hold-b" in shown_text(page)
        assert _state(job_row(page, "hold-a.wav")) == "running"

        # a finishes while b is being read: b stays, a is offered.
        server.release("hold-a.wav")
        _wait_state(page, "hold-a.wav", "done")
        page.locator("#notices .notice", has_text="hold-a.wav").wait_for()
        assert shown_title(page) == "hold-b.wav" and "hold-b" in shown_text(page)
        job_row(page, "hold-a.wav").locator(".job-open").click()
        _title_is(page, "hold-a.wav")
        assert "hold-a" in shown_text(page)

    def test_drop_zone_is_free_again_once_the_upload_is_accepted(self, page, server, tone):
        upload(page, tone("hold-a.wav"))
        _wait_state(page, "hold-a.wav", "running")
        assert "browse" in page.inner_text("#drop-zone")
        assert page.is_disabled("#transcribe-btn")
        # The same file can be chosen again.
        choose_file(page, tone("hold-a.wav"))
        assert page.is_enabled("#transcribe-btn")
        server.release("hold-a.wav")


class TestUploadErrors:
    def test_refused_upload_is_reported_and_the_button_works_again(self, page, server, tone, monkeypatch):
        monkeypatch.setattr(main_module, "MAX_UPLOAD_BYTES", 10)
        upload(page, tone("big.wav"))
        _wait_state(page, "big.wav", "error")
        row = job_row(page, "big.wav")
        assert "Upload failed" in row.inner_text()
        assert "too large" in row.inner_text() and "413" in row.inner_text()
        assert not row.locator(".stage-spinner").is_visible()
        assert page.is_enabled("#transcribe-btn")
        assert "big.wav" in page.inner_text("#drop-zone")    # still selected, ready to retry

        monkeypatch.setattr(main_module, "MAX_UPLOAD_BYTES", 2 * 1024**3)
        page.click("#transcribe-btn")
        _title_is(page, "big.wav")
        row.locator(".job-dismiss").click()
        assert job_row(page, "big.wav").count() == 0

    def test_unreachable_server_is_reported(self, page, server, tone):
        choose_file(page, tone("clip.wav"))
        page.route("**/transcribe*", lambda route: route.abort())
        page.click("#transcribe-btn")
        _wait_state(page, "clip.wav", "error")
        assert "could not be reached" in job_row(page, "clip.wav").inner_text()
        assert page.is_enabled("#transcribe-btn")

    def test_failed_job_shows_the_server_message(self, page, server, tone):
        upload(page, tone("fail-clip.wav"))
        _wait_state(page, "fail-clip.wav", "error")
        text = job_row(page, "fail-clip.wav").inner_text()
        assert "synthetic decode failure" in text
        assert "kept at" in text                 # where the audio went
        assert not result_visible(page)
        # Still there after a reload, until dismissed.
        page.reload()
        _wait_state(page, "fail-clip.wav", "error")
        assert "synthetic decode failure" in job_row(page, "fail-clip.wav").inner_text()


class TestJobsThatEndBadly:
    def test_transcript_that_missed_the_archive_can_be_downloaded_from_its_row(self, page, server, tone, monkeypatch):
        async def refuse(*args, **kwargs):
            raise RuntimeError("synthetic archive failure")

        monkeypatch.setattr(pipeline_module, "save_transcription", refuse)
        upload(page, tone("clip.wav"))
        _wait_state(page, "clip.wav", "error")
        row = job_row(page, "clip.wav")
        assert "could not be saved to the archive" in row.inner_text()
        link = row.locator(".job-detail a", has_text="TXT")
        link.wait_for()                              # offered once the job's snapshot says there is a result
        with page.expect_download() as download:
            link.click()
        assert "Opening of clip here." in open(download.value.path(), encoding="utf-8").read()

    def test_warning_of_a_finished_job_stays_readable(self, page, server, tone, monkeypatch):
        def refuse(src, dst):
            raise OSError("synthetic: disk full")

        # Only the pipeline's own move into the archive fails; putting the
        # upload aside afterwards (app.db) still works, and so does the copy
        # audio preparation makes.
        monkeypatch.setattr(pipeline_module, "shutil",
                            types.SimpleNamespace(move=refuse, copyfile=shutil.copyfile))
        upload(page, tone("clip.wav"))
        _title_is(page, "clip.wav")                  # the transcript is there and opens...
        row = job_row(page, "clip.wav")
        assert _state(row) == "done"                 # ...and its row stays, because it has something to say
        assert "audio could not be stored" in row.inner_text()
        row.locator(".job-dismiss").click()
        assert job_row(page, "clip.wav").count() == 0


class TestBrokenProgressStream:
    def test_job_gone_after_a_server_restart_is_reported(self, page, server, tone):
        clip = tone("hold-job.wav")
        upload_bytes = clip.read_bytes()
        upload(page, clip)
        _wait_state(page, "hold-job.wav", "running")
        server.restart()

        _wait_state(page, "hold-job.wav", "lost")
        row = job_row(page, "hold-job.wav")
        assert "no longer knows this job" in row.inner_text()
        assert not row.locator(".stage-spinner").is_visible()
        # The job is gone, the upload is not: the restarted server found it
        # and put it where the row says it is.
        assert "~/.transcribe/failed/" in row.inner_text()
        kept = list(db_module.FAILED_DIR.iterdir())
        assert len(kept) == 1 and kept[0].read_bytes() == upload_bytes
        assert [p.name for p in db_module.UPLOAD_DIR.iterdir()] == [".lock"]
        # Reported again after a reload, until the user dismisses it.
        page.reload()
        _wait_state(page, "hold-job.wav", "lost")
        job_row(page, "hold-job.wav").locator(".job-dismiss").click()
        page.reload()
        page.wait_for_timeout(500)
        assert job_row(page, "hold-job.wav").count() == 0

    def test_lost_job_that_reaches_the_archive_after_all_is_picked_up(self, page, server, tone):
        # A server stopped politely finishes its running jobs before exiting,
        # even after its successor has taken over the port.
        upload(page, tone("hold-job.wav"))
        _wait_state(page, "hold-job.wav", "running")
        job_id = server.job_ids()[0]
        server.restart()
        _wait_state(page, "hold-job.wav", "lost")

        server.seed(job_id, "hold-job.wav")      # the old process's parting gift
        open_archive(page)
        page.click(".tab:has-text('New')")       # any return to the New tab re-checks
        _title_is(page, "hold-job.wav")
        assert job_row(page, "hold-job.wav").count() == 0

    def test_dropped_connection_is_resumed(self, page, context, server, tone):
        upload(page, tone("hold-job.wav"))
        _wait_state(page, "hold-job.wav", "running")
        row = job_row(page, "hold-job.wav")

        context.set_offline(True)                # the server cannot be reached...
        server.drop_connections()                # ...and the stream breaks; the job runs on
        page.wait_for_function(
            "document.querySelector('#jobs-list .job .stage-label').textContent.includes('reconnecting')"
        )
        assert _state(row) == "running"          # not declared lost while the server is merely unreachable
        page.wait_for_timeout(1500)
        assert _state(row) == "running"

        context.set_offline(False)
        page.wait_for_function(
            "!document.querySelector('#jobs-list .job .stage-label').textContent.includes('reconnecting')"
        )
        server.release("hold-job.wav")
        _title_is(page, "hold-job.wav")

    def test_job_that_finished_while_disconnected_is_picked_up(self, page, context, server, tone):
        upload(page, tone("hold-job.wav"))
        _wait_state(page, "hold-job.wav", "running")
        context.set_offline(True)
        server.drop_connections()
        page.wait_for_function(
            "document.querySelector('#jobs-list .job .stage-label').textContent.includes('reconnecting')"
        )
        server.release("hold-job.wav")
        server.wait_job("hold-job.wav")
        context.set_offline(False)
        _title_is(page, "hold-job.wav")
