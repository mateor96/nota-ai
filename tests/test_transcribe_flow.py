"""Tests for the live transcription flow: POST /transcribe → SSE /progress →
GET /result, plus GET /jobs, upload limits and job-store eviction.

The heavy pipeline is stubbed at the module level (main.run_pipeline is the
name the endpoint schedules), so these tests exercise the HTTP surface, the
job store, and the SSE stream — not Whisper/pyannote themselves.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from app import db as db_module
from app import main as main_module
from app.jobs import Job

from .conftest import BASE_URL, SAMPLE_SEGMENTS


@pytest.fixture(autouse=True)
def _clean_jobs():
    """The job store is module-global — isolate it per test."""
    main_module.jobs.clear()
    yield
    main_module.jobs.clear()


@pytest.fixture
def stub_pipeline(monkeypatch):
    """Replace run_pipeline with a stub that completes the job immediately."""
    calls = []

    async def fake_pipeline(job_id, audio_path, jobs, min_speakers, max_speakers, filename="audio", is_call=False):
        calls.append({
            "is_call": is_call,
            "job_id": job_id,
            "audio_path": audio_path,
            "min_speakers": min_speakers,
            "max_speakers": max_speakers,
            "filename": filename,
        })
        job = jobs[job_id]
        job.result = SAMPLE_SEGMENTS
        job.publish({"stage": "done", "pct": 100, "message": "Done!"})

    monkeypatch.setattr(main_module, "run_pipeline", fake_pipeline)
    return calls


def _running_job(job_id: str = "j1", filename: str = "meeting.mp3") -> Job:
    job = Job(job_id, filename)
    job.publish({"stage": "processing", "pct": 10, "message": "Transcribing..."})
    main_module.jobs[job_id] = job
    return job


def _finished_job(job_id: str = "j1", filename: str = "meeting.mp3", age_s: float = 0) -> Job:
    job = Job(job_id, filename)
    job.result = SAMPLE_SEGMENTS
    job.publish({"stage": "done", "pct": 100, "message": "Done!"})
    job.finished_at -= age_s
    main_module.jobs[job_id] = job
    return job


def _sse_payloads(text: str) -> list[dict]:
    return [
        json.loads(line[len("data: "):])
        for line in text.splitlines()
        if line.startswith("data: ")
    ]


def _wait_for(condition, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out waiting for condition"
        time.sleep(0.005)


def _upload(client, content: bytes = b"fake-audio", filename: str = "meeting.mp3", query: str = ""):
    return client.post(
        f"/transcribe{query}",
        files={"file": (filename, content, "audio/mpeg")},
    )


# ── POST /transcribe ──────────────────────────────────────────────────────────

class TestStartTranscribe:
    async def test_returns_job_id_and_registers_job(self, client, stub_pipeline):
        r = _upload(client)
        assert r.status_code == 200
        job_id = r.json()["job_id"]
        assert job_id in main_module.jobs

    async def test_pipeline_receives_upload_and_params(self, client, stub_pipeline):
        r = _upload(client, content=b"bytes-on-disk", query="?min_speakers=2&max_speakers=4")
        assert r.status_code == 200
        # TestClient runs background tasks before returning the response.
        assert len(stub_pipeline) == 1
        call = stub_pipeline[0]
        assert call["filename"] == "meeting.mp3"
        assert call["min_speakers"] == 2
        assert call["max_speakers"] == 4
        assert Path(call["audio_path"]).suffix == ".mp3"
        assert Path(call["audio_path"]).read_bytes() == b"bytes-on-disk"
        Path(call["audio_path"]).unlink()

    async def test_upload_is_kept_next_to_the_archive_under_its_job_id(self, client, stub_pipeline):
        """Not in the system temp dir: if the server dies mid-job, the next
        start has to be able to find the upload (see db.UPLOAD_DIR)."""
        r = _upload(client, content=b"bytes-on-disk", filename="Team call.webm")
        path = Path(stub_pipeline[0]["audio_path"])
        assert path == db_module.UPLOAD_DIR / f"{r.json()['job_id']}.webm"
        assert path.read_bytes() == b"bytes-on-disk"
        assert path.stat().st_mode & 0o777 == 0o600   # recordings are private

    async def test_oversized_upload_rejected_with_413(self, client, stub_pipeline, monkeypatch):
        monkeypatch.setattr(main_module, "MAX_UPLOAD_BYTES", 8)
        r = _upload(client, content=b"way more than eight bytes")
        assert r.status_code == 413
        assert main_module.jobs == {}
        assert stub_pipeline == []
        assert [p.name for p in db_module.UPLOAD_DIR.iterdir()] == [".lock"]   # nothing left behind

    async def test_upload_that_cannot_be_stored_leaves_no_partial_file(self, storage, stub_pipeline, monkeypatch):
        """A half-written upload would be filed as an interrupted recording
        on the next start."""
        from fastapi.testclient import TestClient

        def no_space(fd):
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(main_module.os, "fsync", no_space)
        with TestClient(main_module.app, base_url=BASE_URL, raise_server_exceptions=False) as c:
            r = _upload(c)
        assert r.status_code == 500
        assert main_module.jobs == {} and stub_pipeline == []
        assert [p.name for p in db_module.UPLOAD_DIR.iterdir()] == [".lock"]


# ── GET /progress/{id} (SSE) ─────────────────────────────────────────────────

class TestProgress:
    async def test_unknown_job_returns_404(self, client):
        assert client.get("/progress/nope").status_code == 404

    def _listen(self, client, job: Job, listeners: int) -> tuple[list, list]:
        """Open `listeners` concurrent /progress streams on a running job."""
        streams: list = [None] * listeners

        def listen(i: int) -> None:
            streams[i] = _sse_payloads(client.get(f"/progress/{job.id}").text)

        threads = [threading.Thread(target=listen, args=(i,)) for i in range(listeners)]
        for t in threads:
            t.start()
        _wait_for(lambda: len(job._subscribers) == listeners)
        return streams, threads

    def test_every_listener_gets_current_state_then_all_later_events(self, client):
        """Two tabs on one job: neither may steal events from the other, and
        each starts from where the job is now. The events are published from
        this thread while the streams live on the server's loop, which is the
        cross-thread path a worker thread reporting progress uses."""
        job = _running_job()
        streams, threads = self._listen(client, job, listeners=2)

        job.publish({"stage": "processing", "pct": 80, "message": "Identifying speakers..."})
        job.publish({"stage": "merging", "pct": 90, "message": "Merging transcription and speakers..."})
        job.publish({"stage": "done", "pct": 100, "message": "Done!"})
        for t in threads:
            t.join(timeout=5)
            assert not t.is_alive(), "stream did not close after the terminal event"

        expected = [
            {"stage": "processing", "pct": 10, "message": "Transcribing..."},   # state on connect
            {"stage": "processing", "pct": 80, "message": "Identifying speakers..."},
            {"stage": "merging", "pct": 90, "message": "Merging transcription and speakers..."},
            {"stage": "done", "pct": 100, "message": "Done!"},
        ]
        assert streams == [expected, expected]
        assert job._subscribers == set()

    def test_listener_on_queued_job_starts_with_queued_state(self, client):
        job = Job("j1", "meeting.mp3")
        main_module.jobs["j1"] = job
        streams, threads = self._listen(client, job, listeners=1)

        job.publish({"stage": "error", "message": "ffmpeg error"})
        threads[0].join(timeout=5)

        assert [p["stage"] for p in streams[0]] == ["queued", "error"]
        assert streams[0][0]["pct"] == 0

    def test_late_listener_gets_terminal_event_immediately(self, client):
        _finished_job()
        r = client.get("/progress/j1")
        assert r.status_code == 200
        assert _sse_payloads(r.text) == [{"stage": "done", "pct": 100, "message": "Done!"}]
        # ...and again: a reconnecting EventSource gets the same answer.
        assert _sse_payloads(client.get("/progress/j1").text)[-1]["stage"] == "done"

    def test_late_listener_on_failed_job_gets_the_error(self, client):
        job = Job("j1", "meeting.mp3")
        job.publish({"stage": "error", "message": "MLX exploded", "audio_kept_at": "/somewhere/a.mp3"})
        main_module.jobs["j1"] = job
        assert _sse_payloads(client.get("/progress/j1").text) == [
            {"stage": "error", "message": "MLX exploded", "audio_kept_at": "/somewhere/a.mp3"},
        ]


# ── GET /jobs ─────────────────────────────────────────────────────────────────

class TestJobList:
    def test_empty(self, client):
        assert client.get("/jobs").json() == {"jobs": []}

    def test_lists_running_finished_and_failed_jobs(self, client):
        """What a reloaded page needs to pick its jobs back up."""
        queued = Job("q", "queued.mp3")
        main_module.jobs["q"] = queued
        _running_job("r", "running.m4a")
        _finished_job("d", "done.mp3")
        failed = Job("f", "failed.wav")
        failed.publish({"stage": "processing", "pct": 8, "message": "Detecting speech..."})
        failed.publish({"stage": "error", "message": "MLX exploded", "audio_kept_at": "/somewhere/failed.wav"})
        main_module.jobs["f"] = failed

        listed = {j["id"]: j for j in client.get("/jobs").json()["jobs"]}

        assert list(listed) == ["q", "r", "d", "f"]   # oldest first
        for job in listed.values():
            assert {"id", "filename", "status", "stage", "pct", "message", "error"} <= set(job)
        assert listed["q"] | {"created_at": None} == {
            "id": "q", "filename": "queued.mp3", "status": "queued", "stage": "queued",
            "pct": 0, "message": "Queued...", "error": None, "created_at": None,
            "audio_kept_at": None, "rescue_file": None, "has_result": False,
        }
        assert (listed["r"]["status"], listed["r"]["stage"], listed["r"]["pct"]) == ("processing", "processing", 10)
        assert listed["r"]["message"] == "Transcribing..."
        assert (listed["d"]["status"], listed["d"]["pct"], listed["d"]["has_result"]) == ("done", 100, True)
        assert listed["d"]["error"] is None
        assert (listed["f"]["status"], listed["f"]["stage"]) == ("error", "error")
        assert listed["f"]["error"] == "MLX exploded"
        assert listed["f"]["pct"] == 8                      # where it got to
        assert listed["f"]["audio_kept_at"] == "/somewhere/failed.wav"

    def test_upload_shows_up_with_its_filename(self, client, monkeypatch):
        async def idle_pipeline(job_id, audio_path, jobs, mn, mx, filename="audio"):
            Path(audio_path).unlink()

        monkeypatch.setattr(main_module, "run_pipeline", idle_pipeline)
        job_id = _upload(client, filename="standup.mp3").json()["job_id"]
        assert [(j["id"], j["filename"], j["status"]) for j in client.get("/jobs").json()["jobs"]] == [
            (job_id, "standup.mp3", "queued"),
        ]

    def test_stale_finished_jobs_are_not_listed(self, client):
        _finished_job("old", age_s=main_module.JOB_TTL_S + 1)
        _finished_job("fresh")
        assert [j["id"] for j in client.get("/jobs").json()["jobs"]] == ["fresh"]
        assert "old" not in main_module.jobs


# ── GET /result/{id}/{fmt} ───────────────────────────────────────────────────

class TestResult:
    def _done_job(self, job_id: str = "j1") -> None:
        _finished_job(job_id)

    async def test_unknown_job_returns_404(self, client):
        assert client.get("/result/nope/json").status_code == 404

    async def test_unfinished_job_returns_404(self, client):
        _running_job("j1")
        assert client.get("/result/j1/json").status_code == 404

    async def test_json_result(self, client):
        self._done_job()
        body = client.get("/result/j1/json").json()
        assert "speakers" in body and "segments" in body

    async def test_txt_result(self, client):
        self._done_job()
        r = client.get("/result/j1/txt")
        assert r.status_code == 200
        assert "SPEAKER_00" in r.text

    async def test_unknown_format_returns_400(self, client):
        self._done_job()
        assert client.get("/result/j1/docx").status_code == 400

    async def test_evicted_job_falls_back_to_archive(self, client, stub_pipeline):
        """After JOB_TTL_S the in-memory job is gone, but the transcript was
        archived under the same id — /result must keep working."""
        await db_module.save_transcription("j1", "meeting.mp3", SAMPLE_SEGMENTS, ".mp3")
        _finished_job("j1", age_s=main_module.JOB_TTL_S + 1)
        _upload(client)                       # a new upload triggers the purge
        assert "j1" not in main_module.jobs

        r = client.get("/result/j1/json")
        assert r.status_code == 200
        assert [s["text"] for s in r.json()["segments"]] == [s["text"] for s in SAMPLE_SEGMENTS]
        assert client.get("/result/j1/txt").text == client.get("/archive/j1/download/txt").text
        assert client.get("/result/j1/docx").status_code == 400

    async def test_failed_job_with_a_transcript_in_memory_is_served(self, client):
        """Archive write failed: the transcript only exists on the job."""
        job = Job("j1", "meeting.mp3")
        job.result = SAMPLE_SEGMENTS
        job.publish({"stage": "error", "message": "could not be saved"})
        main_module.jobs["j1"] = job
        assert client.get("/result/j1/json").status_code == 200


# ── Job eviction ─────────────────────────────────────────────────────────────

class TestJobEviction:
    async def test_stale_finished_jobs_purged_on_new_upload(self, client, stub_pipeline):
        _finished_job("old", age_s=main_module.JOB_TTL_S + 1)
        _upload(client)
        assert "old" not in main_module.jobs

    async def test_running_and_fresh_jobs_survive_purge(self, client, stub_pipeline):
        _running_job("running")
        _finished_job("fresh")
        _upload(client)
        assert "running" in main_module.jobs
        assert "fresh" in main_module.jobs


# ── Uploads from the macOS call recorder ─────────────────────────────────────

class TestCallUpload:
    FILE = {"file": ("Zoom call 2026-12-31 15-04.m4a", b"audio", "application/octet-stream")}

    def test_source_call_reaches_the_pipeline(self, client, stub_pipeline):
        r = client.post("/transcribe?source=call", files=self.FILE)
        assert r.status_code == 200
        assert stub_pipeline[0]["is_call"] is True
        assert stub_pipeline[0]["filename"] == "Zoom call 2026-12-31 15-04.m4a"

    def test_other_uploads_are_not_calls(self, client, stub_pipeline):
        client.post("/transcribe", files=self.FILE)
        assert stub_pipeline[0]["is_call"] is False

    def test_unknown_source_is_refused(self, client, stub_pipeline):
        assert client.post("/transcribe?source=fax", files=self.FILE).status_code == 422
        assert stub_pipeline == []
