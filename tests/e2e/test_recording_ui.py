"""The Record tab: a recording survives the tab, and plays with a real duration.

The microphone is Chromium's fake capture device (a synthetic beep).
"""
from __future__ import annotations

import pytest

pytest.importorskip("playwright.sync_api")

from app import db as db_module  # noqa: E402
from app import main as main_module  # noqa: E402

from .conftest import job_row, open_entry, result_visible, shown_title  # noqa: E402

# What is in the browser's recording store: [number of recordings, number of chunks].
STORED = """async () => {
  const db = await new Promise((resolve, reject) => {
    const req = indexedDB.open('nota-recordings');
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
  if (!db.objectStoreNames.contains('recordings')) { db.close(); return [0, 0]; }
  const count = name => new Promise(resolve => {
    const req = db.transaction(name).objectStore(name).count();
    req.onsuccess = () => resolve(req.result);
  });
  const out = [await count('recordings'), await count('chunks')];
  db.close();
  return out;
}"""


def _start_recording(page, seconds: float = 3.2) -> None:
    page.click("#mode-record-btn")
    page.click("#record-btn")
    page.wait_for_function("document.getElementById('record-btn').classList.contains('recording')")
    page.wait_for_timeout(int(seconds * 1000))


def _stop_recording(page) -> None:
    page.click("#record-btn")


def _wait_result(page) -> str:
    page.wait_for_function(
        "getComputedStyle(document.getElementById('result-section')).display !== 'none'"
        " && document.getElementById('result-title').textContent.startsWith('Recording_')"
    )
    return shown_title(page)


class TestRecordingIsPersisted:
    def test_chunks_reach_browser_storage_while_recording(self, page, server):
        _start_recording(page, 3.2)
        recordings, chunks = page.evaluate(STORED)
        assert recordings == 1 and chunks >= 2
        _stop_recording(page)
        _wait_result(page)

    def test_recording_survives_a_reload_and_can_be_transcribed(self, page, server):
        _start_recording(page, 3.2)
        page.reload()
        assert page.dialogs and page.dialogs[0][0] == "beforeunload"

        # Nothing was uploaded, but the recording is offered again.
        assert server.job_ids() == []
        item = page.locator("#recovery-box .recovery-item")
        item.wait_for()
        assert page.locator("#recovery-box .recovery-item").count() == 1
        recordings, chunks = page.evaluate(STORED)
        assert recordings == 1 and chunks >= 2

        item.locator(".rec-transcribe").click()
        name = _wait_result(page)
        assert name.endswith(".webm")
        # Accepted by the server: the browser's copy is gone, the box with it.
        page.wait_for_function("getComputedStyle(document.getElementById('recovery-box')).display === 'none'")
        assert page.evaluate(STORED) == [0, 0]

        entries = server.entries()
        assert len(entries) == 1
        audio = db_module.AUDIO_DIR / f"{entries[0]['id']}.webm"
        data = audio.read_bytes()
        assert data[:4] == b"\x1a\x45\xdf\xa3"       # a WebM (EBML) header: the first chunk made it
        assert len(data) > 2000

    def test_recovered_recording_plays(self, page, server):
        _start_recording(page, 3.2)
        page.reload()
        page.locator("#recovery-box .rec-transcribe").click()
        _wait_result(page)
        page.wait_for_function("Number.isFinite(audioPlayer.duration) && audioPlayer.duration > 1.5")

    def test_recording_survives_a_closed_tab(self, page, context, server):
        _start_recording(page, 3.2)
        page.close()                                 # no unload handlers run: as good as a crash

        later = context.new_page()
        later.on("dialog", lambda d: d.accept())
        later.goto(server.url)
        later.locator("#recovery-box .recovery-item").wait_for()
        assert later.evaluate(STORED)[0] == 1
        later.close()

    def test_recording_in_progress_is_not_offered_to_another_tab(self, page, context, server):
        _start_recording(page, 2.2)
        other = context.new_page()
        other.goto(server.url)
        other.wait_for_timeout(800)
        assert other.evaluate(STORED)[0] == 1        # it is in the shared store...
        assert not other.is_visible("#recovery-box")  # ...but not up for "recovery"
        other.close()
        _stop_recording(page)
        _wait_result(page)

    def test_stored_copy_is_cleared_once_the_upload_is_accepted(self, page, server):
        _start_recording(page, 2.2)
        _stop_recording(page)
        _wait_result(page)
        page.wait_for_function(f"({STORED})().then(s => s[0] === 0 && s[1] === 0)")
        assert not page.is_visible("#recovery-box")
        assert page.inner_text("#record-status-text") == "Ready to record"
        page.reload()
        page.wait_for_timeout(500)
        assert not page.is_visible("#recovery-box")

    def test_recording_is_kept_when_the_upload_fails(self, page, server, monkeypatch):
        monkeypatch.setattr(main_module, "MAX_UPLOAD_BYTES", 10)
        _start_recording(page, 2.2)
        _stop_recording(page)
        row = page.locator("#jobs-list .job[data-state='error']")
        row.wait_for()
        assert "Upload failed" in row.inner_text()
        assert "still saved in this browser" in row.inner_text()
        page.locator("#recovery-box .recovery-item").wait_for()
        assert page.evaluate(STORED)[0] == 1

        # Still there after a reload, and it goes through once the server takes it.
        page.reload()
        page.locator("#recovery-box .recovery-item").wait_for()
        monkeypatch.setattr(main_module, "MAX_UPLOAD_BYTES", 2 * 1024**3)
        page.locator("#recovery-box .rec-transcribe").click()
        _wait_result(page)
        page.wait_for_function(f"({STORED})().then(s => s[0] === 0 && s[1] === 0)")

    def test_recovered_recording_can_be_saved_as_a_file_or_discarded(self, page, server):
        _start_recording(page, 2.2)
        page.reload()
        item = page.locator("#recovery-box .recovery-item")
        item.wait_for()

        with page.expect_download() as download:
            item.locator(".rec-save").click()
        assert download.value.suggested_filename.endswith(".webm")
        assert open(download.value.path(), "rb").read(4) == b"\x1a\x45\xdf\xa3"
        assert page.evaluate(STORED)[0] == 1         # saving a copy keeps the original

        item.locator(".rec-discard").click()         # confirm() is accepted by the fixture
        page.wait_for_function("getComputedStyle(document.getElementById('recovery-box')).display === 'none'")
        assert page.evaluate(STORED) == [0, 0]
        assert any(kind == "confirm" for kind, _ in page.dialogs)
        assert server.job_ids() == []


class TestStartingARecording:
    def test_second_click_while_the_microphone_is_being_opened_starts_nothing(self, page, server):
        """A double-click used to start two recorders. Only the second could
        be stopped; the first kept the microphone open and kept writing."""
        page.click("#mode-record-btn")
        page.evaluate("""() => {
          window.__recorders = [];
          const Real = window.MediaRecorder;
          window.MediaRecorder = class extends Real {
            constructor(...args) { super(...args); window.__recorders.push(this); }
          };
        }""")
        # Two clicks with no time between them, which a real double-click only
        # approximates: the second arrives while getUserMedia is pending.
        page.evaluate("() => { toggleRecording(); toggleRecording(); }")
        page.wait_for_function("document.getElementById('record-btn').classList.contains('recording')")
        page.wait_for_timeout(2200)
        assert page.evaluate("window.__recorders.map(r => r.state)") == ["recording"]

        _stop_recording(page)
        _wait_result(page)
        assert page.evaluate("window.__recorders.map(r => r.state)") == ["inactive"]
        assert len(server.job_ids()) == 1
        page.wait_for_function(f"async () => (await ({STORED})()).join() === '0,0'")


class TestWithoutBrowserStorage:
    """IndexedDB can be unavailable (some private windows, a full disk).
    Recording must then work as it did before there was a stored copy."""

    @pytest.fixture
    def no_storage(self, page):
        page.add_init_script("indexedDB.open = () => { throw new Error('synthetic: no IndexedDB'); };")
        page.reload()
        return page

    def test_recording_is_still_uploaded_and_the_user_is_told(self, no_storage, server):
        page = no_storage
        _start_recording(page, 2.2)
        notice = page.locator("#notices .notice.error", has_text="not being saved")
        notice.wait_for()
        _stop_recording(page)
        assert _wait_result(page).endswith(".webm")
        assert len(server.entries()) == 1

    def test_recording_is_handed_over_as_a_file_when_the_upload_fails_too(self, no_storage, server, monkeypatch):
        page = no_storage
        monkeypatch.setattr(main_module, "MAX_UPLOAD_BYTES", 10)
        _start_recording(page, 2.2)
        with page.expect_download() as download:
            _stop_recording(page)
        assert download.value.suggested_filename.endswith(".webm")
        assert open(download.value.path(), "rb").read(4) == b"\x1a\x45\xdf\xa3"
        row = page.locator("#jobs-list .job[data-state='error']")
        row.wait_for()
        assert "still saved in this browser" not in row.inner_text()   # it is not, and the row must not claim so


class TestRecordingAndJobs:
    def test_job_finishing_during_a_recording_does_not_take_over_the_page(self, page, server, tone):
        with page.expect_file_chooser() as chooser:
            page.click("#drop-zone")
        chooser.value.set_files(str(tone("hold-job.wav")))
        page.click("#transcribe-btn")
        job_row(page, "hold-job.wav").wait_for()

        _start_recording(page, 1.2)
        server.release("hold-job.wav")
        page.locator("#notices .notice", has_text="hold-job.wav").wait_for()
        assert not result_visible(page)
        assert page.evaluate("isRecording")          # still recording, undisturbed
        _stop_recording(page)
        _wait_result(page)                           # the recording's own transcript

    def test_upload_form_selection_is_untouched_by_a_recording(self, page, server, tone):
        with page.expect_file_chooser() as chooser:
            page.click("#drop-zone")
        chooser.value.set_files(str(tone("chosen.wav")))
        _start_recording(page, 1.5)
        _stop_recording(page)
        _wait_result(page)
        # The file picked for upload is still waiting, and was not sent.
        page.click("#mode-upload-btn")
        assert "chosen.wav" in page.inner_text("#drop-zone")
        assert page.is_enabled("#transcribe-btn")
        assert [e["filename"] for e in server.entries() if e["filename"] == "chosen.wav"] == []


class TestUnloadWarning:
    def test_leaving_while_recording_asks_first(self, page, server):
        _start_recording(page, 1.2)
        page.dialogs.clear()
        page.reload()
        assert [kind for kind, _ in page.dialogs] == ["beforeunload"]

    def test_leaving_while_idle_does_not_ask(self, page, server):
        page.click("#mode-record-btn")
        page.reload()
        assert page.dialogs == []

    def test_leaving_after_the_recording_was_stopped_does_not_ask(self, page, server):
        _start_recording(page, 1.5)
        _stop_recording(page)
        _wait_result(page)
        page.dialogs.clear()
        page.reload()
        assert page.dialogs == []


class TestRecordingDuration:
    def test_recorded_webm_reports_a_real_duration(self, page, server):
        _start_recording(page, 4.2)
        _stop_recording(page)
        name = _wait_result(page)
        assert name.endswith(".webm")

        # Straight after the recording...
        page.wait_for_function("Number.isFinite(audioPlayer.duration)")
        duration = page.evaluate("audioPlayer.duration")
        assert 3.0 < duration < 7.0
        page.wait_for_function("audioPlayer.currentTime === 0 && audioPlayer.paused")

        # ...and when the entry is opened from the archive later.
        page.reload()
        open_entry(page, name)
        page.wait_for_function("Number.isFinite(audioPlayer.duration)")
        assert 3.0 < page.evaluate("audioPlayer.duration") < 7.0
        page.wait_for_function("audioPlayer.currentTime === 0 && audioPlayer.paused")
        assert page.locator(".w.is-spoken, .w.is-active").count() == 0   # the probe left no highlight behind

        # Seeking works against the now-known length.
        page.click(".w >> nth=5")
        page.wait_for_function("!audioPlayer.paused && audioPlayer.currentTime >= 1.5")
        page.evaluate("audioPlayer.pause()")
