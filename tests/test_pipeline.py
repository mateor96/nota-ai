"""Tests for app.pipeline — audio persistence, cleanup, and DB record on success/failure.

The heavy collaborators (ffmpeg, whisper, pyannote) are stubbed so the test
runs in milliseconds. The test focuses on the file-management contract:
- Source audio is MOVED to AUDIO_DIR on success (not deleted)
- WAV intermediate is always deleted
- save_transcription is called with the resolved audio_ext
- On pipeline error, the source audio is KEPT (moved to FAILED_DIR) and no DB
  row is written
- If the archive write fails, the finished transcript goes to a rescue file
  that the next start imports; no path loses both transcript and audio

It also pins the VAD contract added for the silence-hallucination fix: VAD
regions reach transcribe(), VAD is skipped on short audio, and a VAD failure
is never load-bearing (see app/transcribe.py's module docstring).
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
from pathlib import Path

import pytest

from app import db as db_module
from app import pipeline as pipeline_module
from app.diarize import Diarization
from app.jobs import Job
from app.pipeline import run_pipeline


@pytest.fixture
def make_audio(tmp_path):
    """Factory creating a temp 'audio' file at a given path, returns the path."""
    def _factory(name: str = "input.mp3") -> str:
        path = tmp_path / name
        path.write_bytes(b"fake audio bytes")
        return str(path)
    return _factory


@pytest.fixture
def stub_pipeline(monkeypatch):
    """Stub ffmpeg, transcribe, diarize, merge with deterministic fakes."""

    # ffmpeg.input → .output → .run(...). We don't care about ffmpeg behaviour,
    # just that the WAV file exists when the rest of the pipeline runs.
    class _FfmpegChain:
        def __init__(self, dst_path):
            self._dst = dst_path
        def output(self, dst, **kw):
            return _FfmpegChain(dst)
        def run(self, quiet=True, overwrite_output=True):
            Path(self._dst).write_bytes(b"wav bytes")

    monkeypatch.setattr(pipeline_module.ffmpeg, "input", lambda src: _FfmpegChain(src))

    monkeypatch.setattr(pipeline_module, "detect_speech", lambda wav: [(0.0, 1.0)])
    monkeypatch.setattr(pipeline_module, "transcribe",
                        lambda wav, speech_regions=None, progress=None: {"segments": []})
    monkeypatch.setattr(pipeline_module, "diarize",    lambda wav, mn, mx: Diarization([], []))
    monkeypatch.setattr(pipeline_module, "merge",      lambda w, turns, overlap_turns: [
        {"speaker": "SPEAKER_00", "start": 0.0, "end": 1.0, "text": "hi", "words": []},
    ])


async def _run(jobs: dict, src: str, filename: str = "x.mp3", job_id: str = "job1") -> list:
    """Run the pipeline while listening the way a /progress client does.

    Returns every event the listener saw, starting with the "queued" state it
    was handed on connecting.
    """
    job = jobs[job_id]
    events: list = []

    async def listen():
        async for event in job.subscribe():
            events.append(event)

    listener = asyncio.create_task(listen())
    await asyncio.sleep(0)   # let the listener register before the first emit
    try:
        await run_pipeline(job_id, src, jobs, None, None, filename=filename)
    finally:
        await asyncio.wait_for(listener, timeout=5)
    return events


# ── Happy path ───────────────────────────────────────────────────────────────

async def test_pipeline_persists_audio_to_audio_dir(initialized_db, stub_pipeline, make_audio):
    src = make_audio("input.mp3")
    jobs = {"job1": Job("job1")}

    await _run(jobs, src, filename="meeting.mp3")

    persisted = db_module.AUDIO_DIR / "job1.mp3"
    assert persisted.exists()
    assert persisted.read_bytes() == b"fake audio bytes"


async def test_pipeline_deletes_wav_intermediate(initialized_db, stub_pipeline, make_audio):
    src = make_audio("input.mp3")
    wav_path = src + ".wav"
    jobs = {"job1": Job("job1")}

    await _run(jobs, src)

    assert not os.path.exists(wav_path), "WAV intermediate should be cleaned up"


async def test_pipeline_writes_db_record_with_audio_ext(initialized_db, stub_pipeline, make_audio):
    src = make_audio("input.mp3")
    jobs = {"job1": Job("job1")}

    await _run(jobs, src, filename="meeting.mp3")

    entry = await db_module.get_archive_entry("job1")
    assert entry is not None
    assert entry["audio_ext"] == ".mp3"
    assert entry["filename"]  == "meeting.mp3"


async def test_pipeline_marks_job_as_done(initialized_db, stub_pipeline, make_audio):
    src = make_audio("input.mp3")
    jobs = {"job1": Job("job1")}

    await _run(jobs, src)

    assert jobs["job1"].status == "done"
    assert jobs["job1"].finished
    assert jobs["job1"].result is not None


async def test_pipeline_emits_done_event_with_pct_100(initialized_db, stub_pipeline, make_audio):
    src = make_audio("input.mp3")
    jobs = {"job1": Job("job1")}

    events = await _run(jobs, src)
    done = [e for e in events if e.get("stage") == "done"]
    assert done and done[-1]["pct"] == 100


async def test_pipeline_audio_ext_from_recorded_filename(initialized_db, stub_pipeline, make_audio):
    """Live-recorded files end with .webm; the extension should be preserved."""
    src = make_audio("input.webm")
    jobs = {"job1": Job("job1")}

    await _run(jobs, src, filename="Recording_2026.webm")

    entry = await db_module.get_archive_entry("job1")
    assert entry["audio_ext"] == ".webm"
    assert (db_module.AUDIO_DIR / "job1.webm").exists()


def _detects(monkeypatch, language: str) -> None:
    monkeypatch.setattr(pipeline_module, "transcribe",
                        lambda wav, speech_regions=None, progress=None: {"segments": [], "language": language})


async def test_pipeline_stores_the_detected_language(initialized_db, stub_pipeline, make_audio, monkeypatch):
    _detects(monkeypatch, "pl")
    await _run({"job1": Job("job1")}, make_audio("input.mp3"))
    assert (await db_module.get_archive_entry("job1"))["language"] == "pl"


# ── Error path: nothing the owner made may be destroyed ──────────────────────

def _failing(exc: BaseException):
    def _raise(*args, **kwargs):
        raise exc
    return _raise


def _break_moves_into(monkeypatch, directory: Path) -> None:
    """Make shutil.move fail for destinations inside `directory` only.

    app.db and app.pipeline share the one shutil module, so patching
    shutil.move outright would break every move at once.
    """
    import shutil
    real_move = shutil.move

    def _move(src, dst, *args, **kwargs):
        if Path(dst).parent == directory:
            raise OSError("permission denied")
        return real_move(src, dst, *args, **kwargs)

    monkeypatch.setattr(shutil, "move", _move)


async def test_pipeline_failure_keeps_upload_and_skips_db_write(initialized_db, stub_pipeline, make_audio, monkeypatch):
    src = make_audio("input.mp3")
    monkeypatch.setattr(pipeline_module, "transcribe", _failing(RuntimeError("MLX exploded")))

    jobs = {"job1": Job("job1")}
    events = await _run(jobs, src, filename="Team sync.mp3")

    # The upload was moved - not deleted - into the failed folder, intact.
    kept = list(db_module.FAILED_DIR.iterdir())
    assert len(kept) == 1
    assert kept[0].read_bytes() == b"fake audio bytes"
    assert kept[0].suffix == ".mp3"
    assert "Team_sync" in kept[0].name and "job1" in kept[0].name
    assert not os.path.exists(src)
    # Nothing half-archived: no audio in the archive folder, no DB row, no rescue file.
    assert not (db_module.AUDIO_DIR / "job1.mp3").exists()
    assert await db_module.get_archive_entry("job1") is None
    assert not db_module.RESCUE_DIR.exists()
    # The terminal event carries the reason and says where the audio is.
    error = events[-1]
    assert error["stage"] == "error"
    assert "MLX exploded" in error["message"]
    assert error["audio_kept_at"] == str(kept[0])
    assert str(kept[0]) in error["message"]
    assert jobs["job1"].status == "error"
    assert jobs["job1"].error == error["message"]
    assert jobs["job1"].finished
    # WAV intermediates are still cleaned up.
    assert not os.path.exists(src + ".wav")
    assert not os.path.exists(src + ".diar.wav")


async def test_pipeline_failure_leaves_upload_in_place_when_it_cannot_be_moved(
    initialized_db, stub_pipeline, make_audio, monkeypatch
):
    src = make_audio("input.mp3")
    monkeypatch.setattr(pipeline_module, "transcribe", _failing(RuntimeError("MLX exploded")))
    _break_moves_into(monkeypatch, db_module.FAILED_DIR)

    jobs = {"job1": Job("job1")}
    events = await _run(jobs, src)

    assert Path(src).read_bytes() == b"fake audio bytes"
    assert events[-1]["stage"] == "error"
    assert events[-1]["audio_kept_at"] == src


async def test_pipeline_failure_with_unusable_filename_still_keeps_upload(
    initialized_db, stub_pipeline, make_audio, monkeypatch
):
    """The client controls the filename; it must not be able to break the keep."""
    src = make_audio("input.mp3")
    monkeypatch.setattr(pipeline_module, "transcribe", _failing(RuntimeError("boom")))

    jobs = {"job1": Job("job1")}
    events = await _run(jobs, src, filename="../../etc/we ird\x00.m\x00p3")

    kept = list(db_module.FAILED_DIR.iterdir())
    assert len(kept) == 1 and kept[0].read_bytes() == b"fake audio bytes"
    assert kept[0].parent == db_module.FAILED_DIR
    assert events[-1]["stage"] == "error"


async def test_save_failure_writes_rescue_file_and_keeps_audio(initialized_db, stub_pipeline, make_audio, monkeypatch):
    src = make_audio("input.mp3")
    monkeypatch.setattr(pipeline_module, "save_transcription", _failing(RuntimeError("database is locked")))

    jobs = {"job1": Job("job1")}
    events = await _run(jobs, src, filename="meeting.mp3")

    # The transcript is on disk, complete.
    rescue = db_module.RESCUE_DIR / "job1.json"
    data = json.loads(rescue.read_text())
    assert data["id"] == "job1"
    assert data["filename"] == "meeting.mp3"
    assert data["audio_ext"] == ".mp3"
    assert data["segments"] == [
        {"speaker": "SPEAKER_00", "start": 0.0, "end": 1.0, "text": "hi", "words": []},
    ]
    assert "database is locked" in data["error"]
    # The audio is where the imported entry will look for it - and nowhere else.
    assert (db_module.AUDIO_DIR / "job1.mp3").read_bytes() == b"fake audio bytes"
    assert not db_module.FAILED_DIR.exists()
    assert not os.path.exists(src)
    # Reported as an error that says nothing is lost and where it went.
    error = events[-1]
    assert error["stage"] == "error"
    assert error["rescue_file"] == str(rescue)
    assert "database is locked" in error["message"]
    assert str(rescue) in error["message"]
    assert jobs["job1"].status == "error"
    # ...and the transcript stays reachable through /result meanwhile.
    assert jobs["job1"].result == data["segments"]
    assert await db_module.get_archive_entry("job1") is None


async def test_rescue_file_carries_the_detected_language(initialized_db, stub_pipeline, make_audio, monkeypatch):
    _detects(monkeypatch, "pl")
    monkeypatch.setattr(pipeline_module, "save_transcription", _failing(RuntimeError("database is locked")))
    await _run({"job1": Job("job1")}, make_audio("input.mp3"))
    assert json.loads((db_module.RESCUE_DIR / "job1.json").read_text())["language"] == "pl"


async def test_rescued_transcript_is_imported_on_next_start(initialized_db, stub_pipeline, make_audio, monkeypatch):
    src = make_audio("input.mp3")
    with monkeypatch.context() as m:
        m.setattr(pipeline_module, "save_transcription", _failing(RuntimeError("database is locked")))
        await _run({"job1": Job("job1")}, src, filename="meeting.mp3")
    rescue = db_module.RESCUE_DIR / "job1.json"
    rescued_at = json.loads(rescue.read_text())["created_at"]

    assert await db_module.import_rescued() == ["job1"]

    entry = await db_module.get_archive_entry("job1")
    assert entry["filename"] == "meeting.mp3"
    assert entry["audio_ext"] == ".mp3"
    assert entry["segments"][0]["text"] == "hi"
    assert entry["created_at"] == rescued_at   # when it was transcribed, not when imported
    assert (db_module.AUDIO_DIR / "job1.mp3").exists()
    assert [h["id"] for h in await db_module.search_archive("hi")] == ["job1"]
    assert not rescue.exists()
    assert await db_module.import_rescued() == []


async def test_save_and_rescue_failure_keeps_transcript_in_memory_and_audio_out_of_archive(
    initialized_db, stub_pipeline, make_audio, monkeypatch
):
    src = make_audio("input.mp3")
    monkeypatch.setattr(pipeline_module, "save_transcription", _failing(RuntimeError("disk I/O error")))
    monkeypatch.setattr(db_module, "write_rescue_file", _failing(OSError("disk full")))

    jobs = {"job1": Job("job1")}
    events = await _run(jobs, src, filename="meeting.mp3")

    # No archive row and no rescue file will ever claim the audio, so it must
    # not stay behind in the archive folder as an orphan.
    assert not (db_module.AUDIO_DIR / "job1.mp3").exists()
    kept = list(db_module.FAILED_DIR.iterdir())
    assert len(kept) == 1 and kept[0].read_bytes() == b"fake audio bytes"
    error = events[-1]
    assert error["stage"] == "error"
    assert error["audio_kept_at"] == str(kept[0])
    assert "rescue_file" not in error
    assert "memory" in error["message"]
    assert jobs["job1"].result[0]["text"] == "hi"


async def test_audio_move_failure_records_entry_without_audio_and_keeps_upload(
    initialized_db, stub_pipeline, make_audio, monkeypatch
):
    src = make_audio("input.mp3")
    _break_moves_into(monkeypatch, db_module.AUDIO_DIR)

    jobs = {"job1": Job("job1")}
    events = await _run(jobs, src, filename="meeting.mp3")

    # The row does not point at audio that is not there...
    entry = await db_module.get_archive_entry("job1")
    assert entry is not None and entry["audio_ext"] is None
    assert not (db_module.AUDIO_DIR / "job1.mp3").exists()
    # ...and the upload was kept rather than deleted.
    done = events[-1]
    assert done["stage"] == "done" and done["pct"] == 100
    kept = Path(done["audio_kept_at"])
    assert kept.parent == db_module.FAILED_DIR
    assert kept.read_bytes() == b"fake audio bytes"
    assert done["audio_kept_at"] in done["warning"]
    assert jobs["job1"].status == "done"


async def test_upload_survives_when_no_move_works_at_all(initialized_db, stub_pipeline, make_audio, monkeypatch):
    """Worst case for the audio: neither the archive nor the failed folder takes it."""
    src = make_audio("input.mp3")
    monkeypatch.setattr(pipeline_module.shutil, "move", _failing(OSError("disk full")))

    events = await _run({"job1": Job("job1")}, src, filename="meeting.mp3")

    assert Path(src).read_bytes() == b"fake audio bytes"
    assert events[-1]["stage"] == "done"
    assert events[-1]["audio_kept_at"] == src
    assert (await db_module.get_archive_entry("job1"))["audio_ext"] is None


async def test_audio_move_and_save_failure_rescues_transcript_and_keeps_upload(
    initialized_db, stub_pipeline, make_audio, monkeypatch
):
    src = make_audio("input.mp3")
    _break_moves_into(monkeypatch, db_module.AUDIO_DIR)
    monkeypatch.setattr(pipeline_module, "save_transcription", _failing(RuntimeError("database is locked")))

    events = await _run({"job1": Job("job1")}, src, filename="meeting.mp3")

    data = json.loads((db_module.RESCUE_DIR / "job1.json").read_text())
    assert data["audio_ext"] is None          # recorded: the entry will have no audio
    assert data["segments"][0]["text"] == "hi"
    error = events[-1]
    assert error["stage"] == "error"
    kept = Path(error["audio_kept_at"])
    assert kept.parent == db_module.FAILED_DIR
    assert kept.read_bytes() == b"fake audio bytes"


async def test_audio_dir_is_recreated_if_it_vanished(initialized_db, stub_pipeline, make_audio):
    """init_db creates AUDIO_DIR once at start; deleting it later must not cost the audio."""
    db_module.AUDIO_DIR.rmdir()
    src = make_audio("input.mp3")

    await _run({"job1": Job("job1")}, src, filename="meeting.mp3")

    assert (db_module.AUDIO_DIR / "job1.mp3").read_bytes() == b"fake audio bytes"
    assert (await db_module.get_archive_entry("job1"))["audio_ext"] == ".mp3"


async def test_cancelled_pipeline_keeps_upload_and_finishes_job(initialized_db, stub_pipeline, make_audio, monkeypatch):
    """A server shutdown mid-job cancels the task; that must not delete the upload."""
    src = make_audio("input.mp3")
    monkeypatch.setattr(pipeline_module, "merge", _failing(asyncio.CancelledError()))

    jobs = {"job1": Job("job1")}
    with pytest.raises(asyncio.CancelledError):
        await _run(jobs, src, filename="meeting.mp3")

    kept = list(db_module.FAILED_DIR.iterdir())
    assert len(kept) == 1 and kept[0].read_bytes() == b"fake audio bytes"
    assert jobs["job1"].status == "error"
    assert "interrupted" in jobs["job1"].error
    assert not os.path.exists(src + ".wav")


async def test_cancellation_during_save_rescues_the_transcript(initialized_db, stub_pipeline, make_audio, monkeypatch):
    src = make_audio("input.mp3")
    monkeypatch.setattr(pipeline_module, "save_transcription", _failing(asyncio.CancelledError()))

    jobs = {"job1": Job("job1")}
    with pytest.raises(asyncio.CancelledError):
        await _run(jobs, src, filename="meeting.mp3")

    data = json.loads((db_module.RESCUE_DIR / "job1.json").read_text())
    assert data["segments"][0]["text"] == "hi" and data["audio_ext"] == ".mp3"
    assert (db_module.AUDIO_DIR / "job1.mp3").exists()
    assert jobs["job1"].status == "error"


async def test_job_reaches_terminal_state_even_if_salvage_breaks(initialized_db, stub_pipeline, make_audio, monkeypatch):
    src = make_audio("input.mp3")
    monkeypatch.setattr(pipeline_module, "transcribe", _failing(RuntimeError("MLX exploded")))
    monkeypatch.setattr(pipeline_module, "_salvage", _failing(RuntimeError("salvage bug")))

    jobs = {"job1": Job("job1")}
    events = await _run(jobs, src)   # would hang on the listener if no terminal event came

    assert events[-1] == {"stage": "error", "message": "MLX exploded"}
    assert os.path.exists(src)       # untouched


# ── VAD wiring (see app/transcribe.py — Layer 1 / Layer 2) ───────────────────

@pytest.fixture
def capture_transcribe(monkeypatch):
    """Record the kwargs transcribe() is called with."""
    calls = []

    def _transcribe(wav, speech_regions=None, progress=None):
        calls.append({"wav": wav, "speech_regions": speech_regions, "progress": progress})
        return {"segments": []}

    monkeypatch.setattr(pipeline_module, "transcribe", _transcribe)
    return calls


async def test_pipeline_passes_speech_regions_to_transcribe(
    initialized_db, stub_pipeline, make_audio, capture_transcribe, monkeypatch
):
    monkeypatch.setattr(pipeline_module, "_speech_regions", lambda wav: [(1.0, 2.0)])
    src = make_audio("input.mp3")
    jobs = {"job1": Job("job1")}

    await _run(jobs, src)

    assert capture_transcribe[0]["speech_regions"] == [(1.0, 2.0)]


# ── Glossary wiring ──────────────────────────────────────────────────────────

@pytest.fixture
def capture_decode_kwargs(monkeypatch):
    """Record every keyword transcribe() is called with."""
    calls = []

    def _transcribe(wav, **kwargs):
        calls.append(kwargs)
        return {"segments": []}

    monkeypatch.setattr(pipeline_module, "transcribe", _transcribe)
    return calls


async def test_pipeline_passes_the_glossary_terms_in_the_order_they_were_added(
    initialized_db, stub_pipeline, make_audio, capture_decode_kwargs
):
    for term, forms in (("Zephyrine", ["Sefirin"]), ("Quorvex", []), ("Almendro", [])):
        await db_module.add_glossary_entry(term, forms)
    jobs = {"job1": Job("job1")}

    await _run(jobs, make_audio("input.mp3"))

    # The terms only - a wrong form must never be suggested to the decoder.
    assert capture_decode_kwargs[0]["glossary"] == ["Zephyrine", "Quorvex", "Almendro"]
    assert jobs["job1"].status == "done"


async def test_pipeline_with_an_empty_glossary_calls_transcribe_as_before(
    initialized_db, stub_pipeline, make_audio, capture_decode_kwargs
):
    """No glossary, no `glossary` argument: the decode call is the one that
    was measured before the glossary existed."""
    jobs = {"job1": Job("job1")}
    await _run(jobs, make_audio("input.mp3"))
    assert set(capture_decode_kwargs[0]) == {"speech_regions", "progress"}


async def test_pipeline_survives_an_unreadable_glossary(
    initialized_db, stub_pipeline, make_audio, capture_decode_kwargs, monkeypatch
):
    async def broken():
        raise RuntimeError("database is locked")

    monkeypatch.setattr(db_module, "list_glossary", broken)
    jobs = {"job1": Job("job1")}

    events = await _run(jobs, make_audio("input.mp3"))

    assert events[-1]["stage"] == "done"
    assert "glossary" not in capture_decode_kwargs[0]


async def test_pipeline_survives_vad_failure(
    initialized_db, stub_pipeline, make_audio, capture_transcribe, monkeypatch
):
    """VAD must never be load-bearing: a broken VAD degrades to a full decode."""
    def _raiser(wav):
        raise RuntimeError("pyannote exploded")

    monkeypatch.setattr(pipeline_module, "_MIN_VAD_SECONDS", 0.0)
    monkeypatch.setattr(pipeline_module, "detect_speech", _raiser)
    src = make_audio("input.mp3")
    jobs = {"job1": Job("job1")}

    events = await _run(jobs, src)

    assert jobs["job1"].status == "done"
    done = [e for e in events if e.get("stage") == "done"]
    assert done and done[-1]["pct"] == 100
    assert capture_transcribe[0]["speech_regions"] is None


async def test_pipeline_skips_vad_for_short_audio(
    initialized_db, stub_pipeline, make_audio, capture_transcribe, monkeypatch
):
    """A 20 s voice memo must not wait on a pyannote model load."""
    called = []
    monkeypatch.setattr(pipeline_module, "detect_speech",
                        lambda wav: called.append(wav) or [])
    src = make_audio("input.mp3")
    jobs = {"job1": Job("job1")}

    await _run(jobs, src)

    assert called == []
    assert capture_transcribe[0]["speech_regions"] is None


async def test_pipeline_emits_detecting_speech_stage(initialized_db, stub_pipeline, make_audio):
    src = make_audio("input.mp3")
    jobs = {"job1": Job("job1")}

    events = await _run(jobs, src)

    messages = [e.get("message") for e in events]
    assert "Detecting speech..." in messages
    assert messages.index("Detecting speech...") < messages.index("Transcribing...")
    vad_event = next(e for e in events if e.get("message") == "Detecting speech...")
    assert vad_event["pct"] == 8


async def test_pipeline_still_feeds_diarize_the_unnormalized_wav(
    initialized_db, stub_pipeline, make_audio, capture_transcribe, monkeypatch
):
    """Two WAVs, one absolute time axis — the clip must not disturb this."""
    diarized = []
    monkeypatch.setattr(pipeline_module, "diarize",
                        lambda wav, mn, mx: diarized.append(wav) or Diarization([], []))
    src = make_audio("input.mp3")
    jobs = {"job1": Job("job1")}

    await _run(jobs, src)

    assert diarized == [src + ".diar.wav"]
    assert capture_transcribe[0]["wav"] == src + ".wav"


async def test_pipeline_hands_merge_both_forms_of_the_diarization(
    initialized_db, stub_pipeline, make_audio, monkeypatch
):
    """merge needs the turns with overlapping speech as well, to hold its
    sentence pass back where only the other speaker is heard."""
    turns = [{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"}]
    overlap = turns + [{"start": 0.4, "end": 0.6, "speaker": "SPEAKER_01"}]
    monkeypatch.setattr(pipeline_module, "diarize", lambda wav, mn, mx: Diarization(turns, overlap))
    seen = []
    monkeypatch.setattr(pipeline_module, "merge",
                        lambda *args: seen.append(args) or [
                            {"speaker": "SPEAKER_00", "start": 0.0, "end": 1.0, "text": "hi", "words": []}])
    jobs = {"job1": Job("job1")}

    await _run(jobs, make_audio("input.mp3"))

    assert seen == [({"segments": []}, turns, overlap)]


async def test_pipeline_runs_vad_on_the_audio_as_recorded(
    initialized_db, stub_pipeline, make_audio, capture_transcribe, monkeypatch
):
    """VAD judges the recording, not the levelled copy: on a quiet file the
    gain lifts noise in silent stretches far enough for it to pass as speech,
    and the decode then walks into them."""
    seen = []
    monkeypatch.setattr(pipeline_module, "_speech_regions",
                        lambda wav: seen.append(wav) or [(1.0, 2.0)])
    src = make_audio("input.mp3")
    jobs = {"job1": Job("job1")}

    await _run(jobs, src)

    assert seen == [src + ".diar.wav"]
    assert capture_transcribe[0]["wav"] == src + ".wav"      # Whisper: the levelled one


# ── Decode progress ──────────────────────────────────────────────────────────

async def test_pipeline_publishes_decode_progress_between_10_and_80(
    initialized_db, stub_pipeline, make_audio, monkeypatch
):
    """The bar must move during the decode instead of sitting at 10 % until it
    is over. transcribe() reports fractions from its worker thread."""
    def _transcribe(wav, speech_regions=None, progress=None):
        for fraction in (0.0, 0.1, 0.5, 0.25, 0.504, 0.9, 1.0):
            progress(fraction)
        return {"segments": []}

    monkeypatch.setattr(pipeline_module, "transcribe", _transcribe)
    src = make_audio("input.mp3")
    jobs = {"job1": Job("job1")}

    events = await _run(jobs, src)

    messages = [e.get("message") for e in events]
    first = messages.index("Transcribing...")
    last = messages.index("Identifying speakers...")
    decode = events[first:last]
    assert [e["pct"] for e in decode] == [10, 17, 45, 73, 80]   # whole percents, never back
    assert all(e["stage"] == "processing" and e["message"] == "Transcribing..." for e in decode)
    assert events[last]["pct"] == 80
    assert jobs["job1"].status == "done"


async def test_pipeline_clamps_wild_progress_values(
    initialized_db, stub_pipeline, make_audio, monkeypatch
):
    def _transcribe(wav, speech_regions=None, progress=None):
        for fraction in (-3.0, 0.5, 17.0):
            progress(fraction)
        return {"segments": []}

    monkeypatch.setattr(pipeline_module, "transcribe", _transcribe)
    src = make_audio("input.mp3")
    jobs = {"job1": Job("job1")}

    events = await _run(jobs, src)

    pcts = [e["pct"] for e in events if e.get("message") == "Transcribing..."]
    assert pcts == [10, 45, 80]


# ── Audio preparation: one constant gain instead of loudnorm ─────────────────

_LIMITER = "alimiter=limit=0.84:level=false:attack=1:release=50"


def _ebur128_summary(loudness: str) -> bytes:
    """What ffmpeg's ebur128 filter prints when it is done."""
    return (
        "[Parsed_ebur128_0 @ 0x600000] Summary:\n\n"
        "  Integrated loudness:\n"
        f"    I:         {loudness} LUFS\n"
        "    Threshold: -49.3 LUFS\n\n"
        "  Loudness range:\n"
        "    LRA:        19.7 LU\n"
    ).encode()


class _RecordingFfmpeg:
    """Stands in for ffmpeg-python's input().output().run() chain, records every
    run and answers the loudness measurement with a scripted stderr."""

    def __init__(self, stderr: bytes = b"", fail_on=None):
        self.runs: list[dict] = []
        self.stderr = stderr
        self.fail_on = fail_on or (lambda run: False)

    def input(self, src):
        outer = self

        class _Chain:
            def output(self, dst, **kw):
                self.run_info = {"src": src, "dst": dst, **kw}
                return self

            def run(self, quiet=True, overwrite_output=True):
                outer.runs.append(self.run_info)
                if outer.fail_on(self.run_info):
                    raise RuntimeError("ffmpeg failed")
                if self.run_info["dst"] == os.devnull:
                    return b"", outer.stderr
                Path(self.run_info["dst"]).write_bytes(
                    b"wav of " + os.path.basename(src).encode()
                    + b" " + self.run_info.get("af", "plain").encode())
                return b"", b""

        return _Chain()


def _prepare(monkeypatch, tmp_path, fake: _RecordingFfmpeg):
    monkeypatch.setattr(pipeline_module.ffmpeg, "input", fake.input)
    src = str(tmp_path / "upload.m4a")
    Path(src).write_bytes(b"source")
    pipeline_module._prepare_audio(src, src + ".wav", src + ".diar.wav")
    return src


def test_prepare_audio_applies_one_constant_gain(monkeypatch, tmp_path):
    """Measure once, gain once: a quiet recording (-39.1 LUFS) is raised by
    23.1 dB to the -16 target, through a limiter. No loudnorm anywhere."""
    fake = _RecordingFfmpeg(_ebur128_summary("-39.1"))
    src = _prepare(monkeypatch, tmp_path, fake)

    decode, measure, level = fake.runs
    assert decode == {"src": src, "dst": src + ".diar.wav", "ar": 16000, "ac": 1}
    assert measure["src"] == src + ".diar.wav" and measure["dst"] == os.devnull
    assert measure["af"].startswith("ebur128")
    assert level == {"src": src + ".diar.wav", "dst": src + ".wav", "ar": 16000, "ac": 1,
                     "af": f"volume=23.1dB,{_LIMITER}"}
    assert not any("loudnorm" in run.get("af", "") for run in fake.runs)


def test_prepare_audio_levels_the_decoded_wav_not_the_upload(monkeypatch, tmp_path):
    """The levelled copy is made from the as-recorded WAV, so both hold the
    same samples and share one time axis for merge."""
    fake = _RecordingFfmpeg(_ebur128_summary("-24.4"))
    src = _prepare(monkeypatch, tmp_path, fake)
    assert [run["src"] for run in fake.runs] == [src, src + ".diar.wav", src + ".diar.wav"]
    assert Path(src + ".wav").read_bytes().startswith(b"wav of upload.m4a.diar.wav volume=8.4dB")


def test_prepare_audio_turns_a_loud_file_down(monkeypatch, tmp_path):
    fake = _RecordingFfmpeg(_ebur128_summary("-9.5"))
    _prepare(monkeypatch, tmp_path, fake)
    assert fake.runs[2]["af"] == f"volume=-6.5dB,{_LIMITER}"


def test_prepare_audio_caps_the_gain(monkeypatch, tmp_path):
    """A file that would need more than 30 dB holds little but noise."""
    fake = _RecordingFfmpeg(_ebur128_summary("-62.0"))
    _prepare(monkeypatch, tmp_path, fake)
    assert fake.runs[2]["af"] == f"volume=30.0dB,{_LIMITER}"


@pytest.mark.parametrize("stderr", [
    _ebur128_summary("-70.0"),          # digital silence, or shorter than one measuring block
    _ebur128_summary("-inf"),
    _ebur128_summary("nan"),
    b"",                                # ffmpeg said nothing we can read
    b"Unknown filter 'ebur128'",
    _ebur128_summary("-16.0"),          # already at the target
], ids=["silent", "-inf", "nan", "empty", "garbage", "on-target"])
def test_prepare_audio_without_a_usable_gain_passes_the_audio_through(monkeypatch, tmp_path, stderr):
    fake = _RecordingFfmpeg(stderr)
    src = _prepare(monkeypatch, tmp_path, fake)
    assert len(fake.runs) == 2                               # decode + measure, no gain pass
    assert Path(src + ".wav").read_bytes() == Path(src + ".diar.wav").read_bytes()


def test_prepare_audio_survives_a_failing_measurement(monkeypatch, tmp_path):
    """Levelling is an improvement, never a requirement."""
    fake = _RecordingFfmpeg(fail_on=lambda run: run["dst"] == os.devnull)
    src = _prepare(monkeypatch, tmp_path, fake)
    assert Path(src + ".wav").read_bytes() == Path(src + ".diar.wav").read_bytes()


def test_prepare_audio_survives_a_failing_gain_pass(monkeypatch, tmp_path):
    fake = _RecordingFfmpeg(_ebur128_summary("-39.1"),
                            fail_on=lambda run: "volume" in run.get("af", ""))
    src = _prepare(monkeypatch, tmp_path, fake)
    assert len(fake.runs) == 3
    assert Path(src + ".wav").read_bytes() == Path(src + ".diar.wav").read_bytes()


def test_prepare_audio_fails_when_the_upload_is_not_audio(monkeypatch, tmp_path):
    """The first conversion is the one step that must work."""
    fake = _RecordingFfmpeg(fail_on=lambda run: run["dst"].endswith(".diar.wav"))
    with pytest.raises(RuntimeError):
        _prepare(monkeypatch, tmp_path, fake)


def test_loudness_reading_is_the_summary_not_a_frame_line(monkeypatch, tmp_path):
    """If ffmpeg does print per-block lines, the last reading is the summary."""
    frames = (b"[Parsed_ebur128_0 @ 0x6] t: 0.4 TARGET:-23 LUFS M: -41.0 S:-120.7 "
              b"I: -41.0 LUFS LRA: 0.0 LU\n") * 3
    fake = _RecordingFfmpeg(frames + _ebur128_summary("-30.0"))
    monkeypatch.setattr(pipeline_module.ffmpeg, "input", fake.input)
    assert pipeline_module._integrated_loudness("x.wav") == -30.0


def test_gain_db():
    assert pipeline_module._gain_db(None) == 0.0
    assert pipeline_module._gain_db(-16.0) == 0.0
    assert pipeline_module._gain_db(-39.1) == pytest.approx(23.1)
    assert pipeline_module._gain_db(-9.5) == pytest.approx(-6.5)
    assert pipeline_module._gain_db(-65.0) == 30.0
    assert pipeline_module._gain_db(20.0) == -30.0


# The same, against the real ffmpeg, on synthetic tones.

def _write_tone(path, seconds: float, amplitude: float, click: float = 0.0) -> int:
    """16 kHz mono 440 Hz tone at `amplitude` (0..1), optionally with a 2 ms
    click of amplitude `click` every 400 ms. Returns the sample count."""
    import math
    import struct
    import wave

    n = int(seconds * 16000)
    samples = [amplitude * math.sin(2 * math.pi * 440 * i / 16000) for i in range(n)]
    if click:
        for start in range(0, n - 32, 6400):
            for i in range(start, start + 32):
                samples[i] = click * (1 if (i // 4) % 2 else -1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(struct.pack(f"<{n}h", *(int(32767 * x) for x in samples)))
    return n


def _read_samples(path) -> list[int]:
    import struct
    import wave

    with wave.open(str(path), "rb") as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2)
        return list(struct.unpack(f"<{w.getnframes()}h", w.readframes(w.getnframes())))


def _rms_db(samples: list[int]) -> float:
    import math
    return 10 * math.log10(sum(x * x for x in samples) / len(samples) / 32768 ** 2)


needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")


@needs_ffmpeg
def test_real_ffmpeg_quiet_tone_is_raised_by_one_gain(tmp_path):
    src = tmp_path / "quiet.wav"
    n = _write_tone(src, 6.0, 0.005)              # about -49 dBFS RMS
    wav, diar = str(src) + ".wav", str(src) + ".diar.wav"

    pipeline_module._prepare_audio(str(src), wav, diar)
    loudness = pipeline_module._integrated_loudness(diar)

    raw, levelled = _read_samples(diar), _read_samples(wav)
    assert len(raw) == len(levelled) == n         # same samples, same time axis
    gain = pipeline_module._gain_db(loudness)
    assert 20 < gain <= 30
    # Constant: the first and the second half were raised by the same amount.
    half = n // 2
    for part in (slice(1600, half), slice(half, n - 1600)):
        assert _rms_db(levelled[part]) - _rms_db(raw[part]) == pytest.approx(gain, abs=0.5)


@needs_ffmpeg
def test_real_ffmpeg_limiter_holds_the_peaks(tmp_path):
    """A quiet file with near-full-scale clicks: the gain alone would push the
    clicks far over full scale, where they would clip. The limiter holds them."""
    src = tmp_path / "clicks.wav"
    _write_tone(src, 6.0, 0.01, click=0.9)
    wav, diar = str(src) + ".wav", str(src) + ".diar.wav"

    pipeline_module._prepare_audio(str(src), wav, diar)

    assert pipeline_module._gain_db(pipeline_module._integrated_loudness(diar)) > 3
    raw, levelled = _read_samples(diar), _read_samples(wav)
    assert max(abs(x) for x in raw) > 0.8 * 32767
    assert max(abs(x) for x in levelled) < 32767   # nothing clipped at full scale
    assert len(levelled) == len(raw)


@needs_ffmpeg
@pytest.mark.parametrize("seconds, amplitude", [(6.0, 0.0), (0.2, 0.3)],
                         ids=["silent", "very-short"])
def test_real_ffmpeg_nothing_to_measure_means_no_gain(tmp_path, seconds, amplitude):
    src = tmp_path / "edge.wav"
    _write_tone(src, seconds, amplitude)
    wav, diar = str(src) + ".wav", str(src) + ".diar.wav"

    pipeline_module._prepare_audio(str(src), wav, diar)

    assert pipeline_module._integrated_loudness(diar) is None
    assert _read_samples(wav) == _read_samples(diar)


@needs_ffmpeg
def test_real_ffmpeg_loud_tone_is_turned_down(tmp_path):
    src = tmp_path / "loud.wav"
    _write_tone(src, 6.0, 0.9)
    wav, diar = str(src) + ".wav", str(src) + ".diar.wav"

    pipeline_module._prepare_audio(str(src), wav, diar)

    gain = pipeline_module._gain_db(pipeline_module._integrated_loudness(diar))
    assert gain < -5
    assert _rms_db(_read_samples(wav)) - _rms_db(_read_samples(diar)) == pytest.approx(gain, abs=0.5)


@needs_ffmpeg
def test_real_ffmpeg_not_audio_still_fails(tmp_path):
    src = tmp_path / "notes.txt"
    src.write_text("this is not audio")
    with pytest.raises(Exception):
        pipeline_module._prepare_audio(str(src), str(src) + ".wav", str(src) + ".diar.wav")


# ── Calls recorded by the macOS app ──────────────────────────────────────────

async def _run_call(monkeypatch, src: str, owner, **options) -> dict:
    """Run a job as a call; returns its archive entry."""
    def extract(audio, wav):
        assert audio == src and Path(src).exists()        # before the upload is moved away
        Path(wav).write_bytes(b"computer side")
    monkeypatch.setattr(pipeline_module.call_audio, "extract_computer_side", extract)
    monkeypatch.setattr(pipeline_module.call_audio, "find_owner", owner)
    jobs = {"job1": Job("job1")}
    await run_pipeline("job1", src, jobs, None, None, filename="Zoom call.m4a", **options)
    assert jobs["job1"].status == "done"
    return await db_module.get_archive_entry("job1")


async def test_call_names_the_owner(initialized_db, stub_pipeline, make_audio, monkeypatch):
    src = make_audio("call.m4a")
    monkeypatch.setattr(pipeline_module, "transcribe",
                        lambda wav, speech_regions=None, progress=None: {"segments": [], "language": "de"})
    entry = await _run_call(monkeypatch, src, lambda segments, wav: "SPEAKER_00", is_call=True)
    assert entry["speaker_names"] == {"SPEAKER_00": "Ich"}
    assert not Path(src + ".computer.wav").exists()


async def test_call_without_a_clear_owner_has_no_names(initialized_db, stub_pipeline, make_audio, monkeypatch):
    entry = await _run_call(monkeypatch, make_audio("call.m4a"), lambda segments, wav: None, is_call=True)
    assert entry["speaker_names"] == {}


async def test_call_survives_a_failing_owner_search(initialized_db, stub_pipeline, make_audio, monkeypatch):
    """The name is an extra: without it the transcript is still a transcript."""
    def broken(segments, wav):
        raise RuntimeError("boom")
    src = make_audio("call.m4a")
    entry = await _run_call(monkeypatch, src, broken, is_call=True)
    assert entry["speaker_names"] == {} and entry["segments"]
    assert not Path(src + ".computer.wav").exists()


async def test_other_recordings_are_not_searched_for_an_owner(initialized_db, stub_pipeline, make_audio, monkeypatch):
    def must_not_run(segments, wav):
        raise AssertionError("not a call")
    entry = await _run_call(monkeypatch, make_audio("a.m4a"), must_not_run)
    assert entry["speaker_names"] == {}
