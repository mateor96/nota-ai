"""Browser tests for the frontend in app/static.

The frontend is plain JavaScript with no build step and no JS test runner, so
its behaviour is tested the way a user meets it: a real server, a real
(headless) Chromium, clicks and keystrokes.

Opt-in. Playwright and a browser are not project dependencies:

    uv run --with playwright pytest tests/e2e

Under a plain `uv run pytest` every module in this directory is skipped.

What is real and what is not:

* The server is the real FastAPI app, run by uvicorn in a thread on a loopback
  port. Storage and the keyring are the isolated ones from tests/conftest.py.
* run_pipeline is the real one. Only its heavy collaborators are replaced
  (ffmpeg, VAD, Whisper, pyannote, merge), so job events, the archive write
  and the audio move behave as in production. The transcript is synthetic and
  derived from the uploaded file's name.
* The upload's file name steers the fake decode: a name starting with "hold"
  blocks until the test calls server.release(name); one starting with "fail"
  raises.
* The microphone is Chromium's fake capture device.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import math
import socket
import struct
import threading
import time
import wave
from pathlib import Path

import pytest

from app import db as db_module
from app import main as main_module
from app import pipeline as pipeline_module
from app.diarize import Diarization

CHROMIUM_ARGS = [
    # A synthetic microphone, and no permission prompt for it.
    "--use-fake-device-for-media-stream",
    "--use-fake-ui-for-media-stream",
    "--autoplay-policy=no-user-gesture-required",
]


def segments_for(filename: str) -> list[dict]:
    """A two-speaker transcript that names the file it belongs to."""
    stem = Path(filename).stem

    def turn(speaker: str, start: float, words: list[str]) -> dict:
        timed, t = [], start
        for w in words:
            timed.append({"word": " " + w, "start": round(t, 2), "end": round(t + 0.2, 2)})
            t += 0.25
        return {
            "speaker": speaker,
            "start":   timed[0]["start"],
            "end":     timed[-1]["end"],
            "text":    " ".join(words),
            "words":   timed,
        }

    return [
        turn("SPEAKER_00", 0.1, ["Opening", "of", stem, "here."]),
        turn("SPEAKER_01", 1.3, ["Reply", "inside", stem, "now."]),
    ]


def write_tone(path: Path, seconds: float = 3.0, freq: float = 440.0) -> Path:
    """A short sine tone as 16 kHz mono WAV: real, playable, and nobody's voice."""
    rate = 16000
    frames = b"".join(
        struct.pack("<h", int(8000 * math.sin(2 * math.pi * freq * i / rate)))
        for i in range(int(seconds * rate))
    )
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(frames)
    return path


def _run(coro):
    """Run a coroutine to completion from test code.

    Playwright's sync API keeps an event loop running in the test thread, so
    asyncio.run() is not allowed there; a short-lived thread has no loop.
    """
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _free_port() -> int:
    for port in range(8801, 8900):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError("no free port in 8801-8899")


class _FakeFfmpeg:
    """Stands in for the ffmpeg-python module: 'converting' writes a stub file."""

    class _Chain:
        def __init__(self, dst: str | None = None) -> None:
            self.dst = dst

        def output(self, dst: str, **kwargs) -> "_FakeFfmpeg._Chain":
            return _FakeFfmpeg._Chain(dst)

        def run(self, quiet: bool = True, overwrite_output: bool = True) -> None:
            Path(self.dst).write_bytes(b"wav")

    def input(self, src: str) -> "_FakeFfmpeg._Chain":
        return self._Chain()


class AppServer:
    """The app on a real socket, with a decode the test can hold and release."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.port = _free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self._gates: dict[str, threading.Event] = {}
        self._names: dict[str, str] = {}   # Whisper WAV path -> uploaded file name
        self.decode_glossaries: list = []  # the glossary each decode was given (None: none)
        self._lock = threading.Lock()
        self._server = None
        self._thread: threading.Thread | None = None

        real_pipeline = pipeline_module.run_pipeline

        async def pipeline(job_id, audio_path, jobs, min_speakers, max_speakers, filename="audio"):
            self._names[audio_path + ".wav"] = filename
            await real_pipeline(job_id, audio_path, jobs, min_speakers, max_speakers, filename)

        def transcribe(wav_path, speech_regions=None, progress=None, glossary=None):
            filename = self._names.get(wav_path, "audio")
            self.decode_glossaries.append(glossary)
            if filename.startswith("hold"):
                if progress:
                    progress(0.5)   # half-way through the decode when it gets stuck
                self._gate(filename).wait(timeout=120)
            if filename.startswith("fail"):
                raise RuntimeError("synthetic decode failure")
            return {"segments": [], "filename": filename}

        monkeypatch.setattr(main_module, "run_pipeline", pipeline)
        monkeypatch.setattr(pipeline_module, "ffmpeg", _FakeFfmpeg())
        monkeypatch.setattr(pipeline_module, "detect_speech", lambda wav: [(0.0, 1.0)])
        monkeypatch.setattr(pipeline_module, "transcribe", transcribe)
        monkeypatch.setattr(pipeline_module, "diarize", lambda wav, mn, mx: Diarization([], []))
        monkeypatch.setattr(pipeline_module, "merge",
                            lambda result, turns, overlap_turns: segments_for(result["filename"]))

    def _gate(self, filename: str) -> threading.Event:
        with self._lock:
            return self._gates.setdefault(filename, threading.Event())

    def release(self, filename: str) -> None:
        """Let the held decode of the upload named `filename` finish."""
        self._gate(filename).set()

    def start(self) -> None:
        import uvicorn
        from sse_starlette.sse import AppStatus

        AppStatus.should_exit = False   # process-global; a previous stop() may have set it
        main_module.jobs.clear()
        config = uvicorn.Config(
            main_module.app, host="127.0.0.1", port=self.port, log_level="warning",
            # Open /progress streams never end by themselves; cancel them.
            timeout_graceful_shutdown=1,
        )
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)
        self._thread.start()
        deadline = time.monotonic() + 10
        while not self._server.started:
            assert time.monotonic() < deadline, "server did not start"
            time.sleep(0.02)

    def stop(self) -> None:
        """Stop serving. Running jobs die with it, as when the process is killed."""
        if self._server is None:
            return
        self._server.should_exit = True
        self._thread.join(timeout=15)
        assert not self._thread.is_alive(), "server did not stop"
        self._server = None
        # Unblock decode threads that were still held, and forget the jobs:
        # a restarted process starts with an empty job store.
        with self._lock:
            for gate in self._gates.values():
                gate.set()
            self._gates.clear()
        main_module.jobs.clear()

    def restart(self) -> None:
        self.stop()
        self.start()

    def drop_connections(self) -> None:
        """Cut every open connection without stopping anything.

        What a network hiccup looks like from the browser: its /progress
        stream breaks while the job carries on.
        """
        state = self._server.server_state
        loop = self._server.servers[0].get_loop()
        for connection in list(state.connections):
            loop.call_soon_threadsafe(connection.transport.close)

    # ── Server-side state, read or prepared directly ─────────────────────────

    def seed(self, entry_id: str, filename: str, audio: Path | None = None,
             segments: list[dict] | None = None) -> str:
        """Put a finished transcript (and optionally its audio) in the archive."""
        ext = None
        if audio is not None:
            ext = audio.suffix
            (db_module.AUDIO_DIR / f"{entry_id}{ext}").write_bytes(audio.read_bytes())
        _run(db_module.save_transcription(
            entry_id, filename, segments if segments is not None else segments_for(filename), ext))
        return entry_id

    def save_summary(self, entry_id: str, summary: str | dict) -> None:
        _run(db_module.save_summary(entry_id, summary))

    def add_term(self, term: str, wrong_forms: list[str] | None = None) -> int:
        """Put an entry in the glossary; returns its id."""
        return _run(db_module.add_glossary_entry(term, wrong_forms or []))["id"]

    def glossary(self) -> list[dict]:
        return _run(db_module.list_glossary())

    def entry(self, entry_id: str) -> dict | None:
        return _run(db_module.get_archive_entry(entry_id))

    def entries(self) -> list[dict]:
        return _run(db_module.list_archive())

    def job_ids(self) -> list[str]:
        return list(main_module.jobs)

    def wait_job(self, filename: str, status: str = "done", timeout: float = 10) -> str:
        """Block until the job for the upload named `filename` reaches `status`."""
        deadline = time.monotonic() + timeout
        while True:
            for job in list(main_module.jobs.values()):
                if job.filename == filename and job.status == status:
                    return job.id
            assert time.monotonic() < deadline, f"no {status} job for {filename}"
            time.sleep(0.02)


@pytest.fixture(scope="session")
def browser():
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        error = None
        # Playwright's own Chromium first; an installed Google Chrome otherwise.
        for extra in ({}, {"channel": "chrome"}):
            try:
                b = p.chromium.launch(headless=True, args=CHROMIUM_ARGS, **extra)
                break
            except Exception as exc:   # no matching browser build installed
                error = exc
        else:
            pytest.skip(f"no Chromium available to Playwright: {error}")
        yield b
        b.close()


@pytest.fixture
def server(storage, monkeypatch):
    srv = AppServer(monkeypatch)
    srv.start()
    yield srv
    srv.stop()


@pytest.fixture
def context(browser, server):
    ctx = browser.new_context(
        viewport={"width": 1280, "height": 900},
        accept_downloads=True,
        permissions=["microphone", "clipboard-read", "clipboard-write"],
    )
    ctx.set_default_timeout(10_000)
    yield ctx
    ctx.close()


@pytest.fixture
def page(context, server):
    """A page on the app. Dialogs are accepted and recorded in page.dialogs;
    an uncaught JavaScript error fails the test."""
    pg = context.new_page()
    errors: list[str] = []
    pg.dialogs = []

    def on_dialog(dialog) -> None:
        pg.dialogs.append((dialog.type, dialog.message))
        dialog.accept()

    pg.on("dialog", on_dialog)
    pg.on("pageerror", lambda exc: errors.append(str(exc)))
    pg.goto(server.url)
    yield pg
    assert not errors, f"uncaught errors in the page: {errors}"


@pytest.fixture
def tone(tmp_path):
    """Factory for short synthetic audio files: tone("name.wav")."""
    def make(name: str, seconds: float = 3.0) -> Path:
        folder = tmp_path / "clips"   # not "uploads": that is the app's own folder here
        folder.mkdir(exist_ok=True)
        return write_tone(folder / name, seconds)
    return make


# ── Page helpers shared by the test modules ─────────────────────────────────

def choose_file(page, path: Path) -> None:
    with page.expect_file_chooser() as chooser:
        page.click("#drop-zone")
    chooser.value.set_files(str(path))


def upload(page, path: Path) -> None:
    choose_file(page, path)
    page.click("#transcribe-btn")


def open_archive(page) -> None:
    page.click(".tab:has-text('Archive')")
    page.wait_for_selector("#archive-view", state="visible")


def open_entry(page, name: str) -> None:
    """Open the archive entry whose list row shows `name`."""
    open_archive(page)
    page.click(f".archive-entry:has(.entry-name:text-is('{name}'))")
    page.wait_for_function(
        "name => document.getElementById('result-title')?.textContent === name"
        " && getComputedStyle(document.getElementById('result-section')).display !== 'none'",
        arg=name,
    )


def shown_title(page) -> str:
    return page.inner_text("#result-title")


def shown_text(page) -> str:
    return page.inner_text("#transcript")


def result_visible(page) -> bool:
    return page.evaluate(
        "getComputedStyle(document.getElementById('result-section')).display !== 'none'"
    )


def job_row(page, filename: str):
    return page.locator(f"#jobs-list .job:has(.job-name:text-is('{filename}'))")
