"""Tests for the in-memory job endpoints — POST /transcribe, GET /progress, GET /result.

These endpoints orchestrate around the `jobs` dict on the main module. The
heavy `run_pipeline` is patched out — we only verify the orchestration logic
(job creation, progress streaming, format selection).
"""
from __future__ import annotations

import io
import json

import pytest

from app import main as main_module
from app.export import to_txt
from app.jobs import Job


@pytest.fixture(autouse=True)
def clear_jobs():
    """Reset the in-memory job dict before each test."""
    main_module.jobs.clear()
    yield
    main_module.jobs.clear()


@pytest.fixture
def fake_pipeline(monkeypatch):
    """Replace run_pipeline with a no-op coroutine so /transcribe doesn't actually run."""
    called = {}

    async def fake_run_pipeline(job_id, audio_path, jobs, min_speakers, max_speakers, filename="audio"):
        called["args"] = (job_id, audio_path, min_speakers, max_speakers, filename)
        # Deliberately publishes nothing: the job stays "queued".

    monkeypatch.setattr(main_module, "run_pipeline", fake_run_pipeline)
    return called


SAMPLE_SEGMENTS = [
    {"speaker": "SPEAKER_00", "start": 0, "end": 1, "text": "hi", "words": []},
]


def _done_job(job_id: str = "job1") -> Job:
    job = Job(job_id, "audio.mp3")
    job.result = SAMPLE_SEGMENTS
    job.publish({"stage": "done", "pct": 100, "message": "Done!"})
    return job


# ── POST /transcribe ──────────────────────────────────────────────────────────

class TestTranscribePost:
    def test_returns_job_id(self, client, fake_pipeline):
        files = {"file": ("audio.mp3", io.BytesIO(b"fake-audio-bytes"), "audio/mpeg")}
        r = client.post("/transcribe", files=files)
        assert r.status_code == 200
        body = r.json()
        assert "job_id" in body
        assert isinstance(body["job_id"], str)
        assert len(body["job_id"]) > 0

    def test_creates_job_in_dict(self, client, fake_pipeline):
        files = {"file": ("audio.mp3", io.BytesIO(b"x"), "audio/mpeg")}
        r = client.post("/transcribe", files=files)
        job_id = r.json()["job_id"]
        assert job_id in main_module.jobs
        assert main_module.jobs[job_id].status == "queued"
        assert main_module.jobs[job_id].filename == "audio.mp3"

    def test_forwards_speaker_range_to_pipeline(self, client, fake_pipeline):
        files = {"file": ("a.mp3", io.BytesIO(b"x"), "audio/mpeg")}
        client.post("/transcribe?min_speakers=2&max_speakers=4", files=files)
        assert fake_pipeline["args"][2] == 2  # min
        assert fake_pipeline["args"][3] == 4  # max

    def test_forwards_filename_to_pipeline(self, client, fake_pipeline):
        files = {"file": ("Recording_2026.webm", io.BytesIO(b"x"), "audio/webm")}
        client.post("/transcribe", files=files)
        assert fake_pipeline["args"][4] == "Recording_2026.webm"


# ── GET /progress/{job_id} ────────────────────────────────────────────────────

class TestProgress:
    def test_missing_job_returns_404(self, client):
        r = client.get("/progress/missing")
        assert r.status_code == 404

    def test_finished_job_streams_its_terminal_event_and_closes(self, client):
        """Connecting after the job is over must not hang: the stream delivers
        the terminal event straight away and ends."""
        job = Job("job1", "audio.mp3")
        job.publish({"stage": "processing", "pct": 50})
        job.publish({"stage": "done", "pct": 100})
        main_module.jobs["job1"] = job

        r = client.get("/progress/job1")
        events = []
        for line in r.text.splitlines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
        assert events == [{"stage": "done", "pct": 100}]


# ── GET /result/{job_id}/{fmt} ────────────────────────────────────────────────

class TestResult:
    def test_missing_job_returns_404(self, client):
        r = client.get("/result/missing/json")
        assert r.status_code == 404

    def test_unfinished_job_returns_404(self, client):
        job = Job("job1", "audio.mp3")
        job.publish({"stage": "processing", "pct": 10, "message": "Transcribing..."})
        main_module.jobs["job1"] = job
        r = client.get("/result/job1/json")
        assert r.status_code == 404

    def test_done_job_returns_json(self, client):
        main_module.jobs["job1"] = _done_job()
        r = client.get("/result/job1/json")
        assert r.status_code == 200
        body = r.json()
        assert body["segments"][0]["text"] == "hi"

    def test_done_job_returns_txt(self, client):
        main_module.jobs["job1"] = _done_job()
        r = client.get("/result/job1/txt")
        assert r.status_code == 200
        assert r.text == to_txt(SAMPLE_SEGMENTS)

    def test_job_in_memory_is_served_when_the_archive_cannot_be_read(self, client, monkeypatch):
        """If neither the archive nor a rescue file could take the transcript,
        memory is the only place it is in."""
        async def broken(entry_id):
            raise OSError("disk full")
        monkeypatch.setattr(main_module, "get_archive_entry", broken)
        main_module.jobs["job1"] = _done_job()
        assert client.get("/result/job1/txt").text == to_txt(SAMPLE_SEGMENTS)

    def test_done_job_unknown_format_returns_400(self, client):
        main_module.jobs["job1"] = _done_job()
        r = client.get("/result/job1/xml")
        assert r.status_code == 400
