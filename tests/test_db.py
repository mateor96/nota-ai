"""Tests for app.db — schema, migrations, CRUD, and audio-file cascade."""
from __future__ import annotations

import json
from pathlib import Path

import aiosqlite
import pytest

from app import db as db_module
from app.db import (
    _sanitize_fts_query,
    delete_archive_entry,
    get_archive_entry,
    get_settings,
    import_rescued,
    init_db,
    keep_failed_audio,
    list_archive,
    save_settings,
    save_summary,
    save_transcription,
    search_archive,
    update_filename,
    update_speaker_names,
    write_rescue_file,
)

from .conftest import SAMPLE_SEGMENTS


# ── init_db ──────────────────────────────────────────────────────────────────

async def test_init_db_creates_archive_and_settings_tables(storage: Path):
    await init_db()
    async with aiosqlite.connect(db_module.DB_PATH) as db:
        async with db.execute("SELECT name FROM sqlite_master WHERE type='table'") as cur:
            tables = {row[0] for row in await cur.fetchall()}
    assert "archive" in tables
    assert "settings" in tables


async def test_init_db_creates_audio_dir(storage: Path):
    # Remove the audio dir created by the fixture so we can verify init_db creates it
    db_module.AUDIO_DIR.rmdir()
    assert not db_module.AUDIO_DIR.exists()
    await init_db()
    assert db_module.AUDIO_DIR.exists()


async def test_init_db_idempotent(storage: Path):
    await init_db()
    await init_db()  # second call must not error
    cfg = await get_settings()
    assert cfg["provider"] == "lmstudio"


async def test_init_db_migrates_legacy_schema(storage: Path):
    """An archive table missing the new columns should pick them up."""
    db_module.DB_PATH.parent.mkdir(exist_ok=True)
    async with aiosqlite.connect(db_module.DB_PATH) as db:
        await db.execute(
            """CREATE TABLE archive (
                id            TEXT PRIMARY KEY,
                filename      TEXT NOT NULL,
                created_at    TEXT NOT NULL,
                duration_s    REAL,
                speaker_count INTEGER,
                result_json   TEXT NOT NULL
            )"""
        )
        await db.commit()

    await init_db()

    async with aiosqlite.connect(db_module.DB_PATH) as db:
        async with db.execute("PRAGMA table_info(archive)") as cur:
            cols = {row[1] for row in await cur.fetchall()}
    assert {"speaker_names", "summary", "audio_ext"}.issubset(cols)


# ── save_transcription / get_archive_entry ───────────────────────────────────

async def test_save_transcription_round_trip(initialized_db):
    await save_transcription("job1", "meeting.mp3", SAMPLE_SEGMENTS, audio_ext=".mp3")
    entry = await get_archive_entry("job1")
    assert entry is not None
    assert entry["filename"]    == "meeting.mp3"
    assert entry["duration_s"]  == 9.5
    assert entry["speaker_count"] == 2
    assert entry["audio_ext"]   == ".mp3"
    assert entry["segments"]    == SAMPLE_SEGMENTS
    assert entry["speaker_names"] == {}


async def test_save_transcription_without_audio_ext(initialized_db):
    await save_transcription("job1", "meeting.mp3", SAMPLE_SEGMENTS)
    entry = await get_archive_entry("job1")
    assert entry["audio_ext"] is None


async def test_save_transcription_empty_segments(initialized_db):
    await save_transcription("job1", "empty.mp3", [])
    entry = await get_archive_entry("job1")
    assert entry["duration_s"] == 0
    assert entry["speaker_count"] == 0
    assert entry["segments"] == []


async def test_get_archive_entry_missing(initialized_db):
    assert await get_archive_entry("nonexistent") is None


# ── list_archive ─────────────────────────────────────────────────────────────

async def test_list_archive_empty(initialized_db):
    assert await list_archive() == []


async def test_list_archive_returns_entries(initialized_db):
    await save_transcription("a", "a.mp3", SAMPLE_SEGMENTS)
    await save_transcription("b", "b.mp3", SAMPLE_SEGMENTS)
    entries = await list_archive()
    assert len(entries) == 2
    ids = {e["id"] for e in entries}
    assert ids == {"a", "b"}


async def test_list_archive_ordered_newest_first(initialized_db):
    """SQLite sorts by created_at desc; verify by inserting with explicit timestamps."""
    async with aiosqlite.connect(db_module.DB_PATH) as db:
        await db.execute(
            "INSERT INTO archive (id, filename, created_at, duration_s, speaker_count, result_json, speaker_names) VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("old", "old.mp3", "2024-01-01T00:00:00", 1.0, 1, "[]", "{}"),
        )
        await db.execute(
            "INSERT INTO archive (id, filename, created_at, duration_s, speaker_count, result_json, speaker_names) VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("new", "new.mp3", "2026-01-01T00:00:00", 1.0, 1, "[]", "{}"),
        )
        await db.commit()
    entries = await list_archive()
    assert [e["id"] for e in entries] == ["new", "old"]


async def test_list_archive_has_summary_flag_false_initially(initialized_db):
    await save_transcription("a", "a.mp3", SAMPLE_SEGMENTS)
    entries = await list_archive()
    assert entries[0]["has_summary"] == 0


async def test_list_archive_has_summary_flag_true_after_save_summary(initialized_db):
    await save_transcription("a", "a.mp3", SAMPLE_SEGMENTS)
    await save_summary("a", "Some summary")
    entries = await list_archive()
    assert entries[0]["has_summary"] == 1


async def test_list_archive_has_summary_false_when_empty_string(initialized_db):
    await save_transcription("a", "a.mp3", SAMPLE_SEGMENTS)
    await save_summary("a", "")
    entries = await list_archive()
    assert entries[0]["has_summary"] == 0


# ── update_speaker_names ─────────────────────────────────────────────────────

async def test_update_speaker_names_persists(initialized_db):
    await save_transcription("a", "a.mp3", SAMPLE_SEGMENTS)
    ok = await update_speaker_names("a", {"SPEAKER_00": "Mateo", "SPEAKER_01": "Alice"})
    assert ok is True
    entry = await get_archive_entry("a")
    assert entry["speaker_names"] == {"SPEAKER_00": "Mateo", "SPEAKER_01": "Alice"}


async def test_update_speaker_names_missing_entry_returns_false(initialized_db):
    assert await update_speaker_names("nope", {"x": "y"}) is False


# ── update_filename ──────────────────────────────────────────────────────────

async def test_update_filename_persists(initialized_db):
    await save_transcription("a", "old.mp3", SAMPLE_SEGMENTS)
    ok = await update_filename("a", "new name.mp3")
    assert ok is True
    entry = await get_archive_entry("a")
    assert entry["filename"] == "new name.mp3"


async def test_update_filename_missing_entry_returns_false(initialized_db):
    assert await update_filename("nope", "x") is False


# ── settings CRUD ────────────────────────────────────────────────────────────

async def test_get_settings_defaults_when_table_empty(initialized_db):
    cfg = await get_settings()
    assert cfg == {
        "provider":      "lmstudio",
        "base_url":      "http://localhost:1234",
        "model":         "",
        "api_key":       "",
        "prompt_style":  "meeting",
        "custom_prompt": "",
    }


async def test_save_settings_creates_row(initialized_db):
    await save_settings("ollama", "http://localhost:11434", "llama3:8b", "")
    cfg = await get_settings()
    assert cfg["provider"] == "ollama"
    assert cfg["base_url"] == "http://localhost:11434"
    assert cfg["model"]    == "llama3:8b"


async def test_save_settings_replaces_existing_row(initialized_db):
    await save_settings("lmstudio", "http://localhost:1234", "", "")
    await save_settings("anthropic", "", "claude-sonnet-4-6", "sk-abc123")
    cfg = await get_settings()
    assert cfg["provider"] == "anthropic"
    assert cfg["model"]    == "claude-sonnet-4-6"
    assert cfg["api_key"]  == "sk-abc123"


async def test_save_settings_only_one_row_exists(initialized_db):
    await save_settings("ollama", "url1", "m1", "")
    await save_settings("openai", "", "m2", "key")
    await save_settings("gemini", "", "m3", "key")
    async with aiosqlite.connect(db_module.DB_PATH) as db:
        async with db.execute("SELECT COUNT(*) FROM settings") as cur:
            row = await cur.fetchone()
    assert row[0] == 1


async def test_save_settings_empty_api_key_keeps_stored_key(initialized_db):
    """Saving with a blank key (local provider selected, field untouched) is
    "no change" - it used to delete the key from the keychain."""
    await save_settings("anthropic", "", "claude-sonnet-4-6", "sk-abc123")
    await save_settings("lmstudio", "http://localhost:1234", "some-model", "")
    assert (await get_settings())["api_key"] == "sk-abc123"
    await save_settings("ollama", "http://localhost:11434", "m")   # api_key omitted
    assert (await get_settings())["api_key"] == "sk-abc123"


async def test_save_settings_clear_api_key_removes_stored_key(initialized_db):
    await save_settings("anthropic", "", "claude-sonnet-4-6", "sk-abc123")
    await save_settings("anthropic", "", "claude-sonnet-4-6", "", clear_api_key=True)
    assert (await get_settings())["api_key"] == ""
    # Clearing when nothing is stored is not an error.
    await save_settings("anthropic", "", "claude-sonnet-4-6", "", clear_api_key=True)
    assert (await get_settings())["api_key"] == ""


async def test_save_settings_new_key_wins_over_clear_flag(initialized_db):
    await save_settings("anthropic", "", "m", "sk-old")
    await save_settings("anthropic", "", "m", "sk-new", clear_api_key=True)
    assert (await get_settings())["api_key"] == "sk-new"


# ── save_summary ─────────────────────────────────────────────────────────────

async def test_save_summary_updates_existing_entry(initialized_db):
    await save_transcription("a", "a.mp3", SAMPLE_SEGMENTS)
    ok = await save_summary("a", "- Topic\n- Decision")
    assert ok is True
    entry = await get_archive_entry("a")
    assert entry["summary"] == "- Topic\n- Decision"


async def test_save_summary_missing_entry_returns_false(initialized_db):
    assert await save_summary("nope", "anything") is False


async def test_save_summary_overwrites(initialized_db):
    await save_transcription("a", "a.mp3", SAMPLE_SEGMENTS)
    await save_summary("a", "first")
    await save_summary("a", "second")
    entry = await get_archive_entry("a")
    assert entry["summary"] == "second"


# ── delete_archive_entry (with audio cascade) ─────────────────────────────────

async def test_delete_archive_entry_removes_row(initialized_db):
    await save_transcription("a", "a.mp3", SAMPLE_SEGMENTS)
    ok = await delete_archive_entry("a")
    assert ok is True
    assert await get_archive_entry("a") is None


async def test_delete_archive_entry_removes_audio_file(initialized_db):
    await save_transcription("a", "a.mp3", SAMPLE_SEGMENTS, audio_ext=".mp3")
    audio_path = db_module.AUDIO_DIR / "a.mp3"
    audio_path.write_bytes(b"fake audio")
    assert audio_path.exists()
    await delete_archive_entry("a")
    assert not audio_path.exists()


async def test_delete_archive_entry_no_audio_does_not_fail(initialized_db):
    await save_transcription("a", "a.mp3", SAMPLE_SEGMENTS)  # no audio_ext
    ok = await delete_archive_entry("a")
    assert ok is True


async def test_delete_archive_entry_audio_missing_on_disk_does_not_fail(initialized_db):
    """audio_ext is set but the file was already deleted externally."""
    await save_transcription("a", "a.mp3", SAMPLE_SEGMENTS, audio_ext=".mp3")
    # Do NOT create the audio file
    ok = await delete_archive_entry("a")
    assert ok is True


async def test_delete_archive_entry_missing_returns_false(initialized_db):
    assert await delete_archive_entry("nope") is False


# ── search_archive (FTS5) ────────────────────────────────────────────────────

async def test_search_finds_word_in_transcript(initialized_db):
    await save_transcription("a", "standup.mp3", [
        {"speaker": "S0", "start": 0, "end": 1, "text": "Quarterly numbers look strong."},
    ])
    await save_transcription("b", "1on1.mp3", [
        {"speaker": "S0", "start": 0, "end": 1, "text": "Talking about the roadmap today."},
    ])
    hits = await search_archive("quarterly")
    assert [h["id"] for h in hits] == ["a"]
    assert "<mark>" in hits[0]["snippet"]


async def test_search_matches_filename(initialized_db):
    await save_transcription("a", "weekly-standup.mp3", SAMPLE_SEGMENTS)
    hits = await search_archive("standup")
    assert [h["id"] for h in hits] == ["a"]


async def test_search_is_prefix_and_and(initialized_db):
    await save_transcription("a", "a.mp3", [
        {"speaker": "S0", "start": 0, "end": 1, "text": "Hiring decisions for the team."},
    ])
    await save_transcription("b", "b.mp3", [
        {"speaker": "S0", "start": 0, "end": 1, "text": "Hiring is paused."},
    ])
    # 'hir dec' must match a (both tokens, prefix), not b (no 'dec' prefix).
    hits = await search_archive("hir dec")
    assert [h["id"] for h in hits] == ["a"]


async def test_search_and_hits_are_not_diluted_by_partial_matches(initialized_db):
    """While some entry has all the terms, entries with only one stay out."""
    await save_transcription("both", "a.mp3", [
        {"speaker": "S0", "start": 0, "end": 1, "text": "Budget review for the offsite."},
    ])
    await save_transcription("one", "b.mp3", [
        {"speaker": "S0", "start": 0, "end": 1, "text": "Budget is frozen."},
    ])
    hits = await search_archive("budget offsite")
    assert [h["id"] for h in hits] == ["both"]
    assert hits[0]["match"] == "all"


async def test_search_falls_back_to_any_term_when_no_entry_has_all(initialized_db):
    """One mistyped or absent word must not hide everything."""
    await save_transcription("two", "a.mp3", [
        {"speaker": "S0", "start": 0, "end": 1, "text": "The budget review moved the offsite to spring."},
    ])
    await save_transcription("one", "b.mp3", [
        {"speaker": "S0", "start": 0, "end": 1, "text": "The roadmap mentions an offsite somewhere in a long list of other plans."},
    ])
    await save_transcription("none", "c.mp3", [
        {"speaker": "S0", "start": 0, "end": 1, "text": "Hiring is paused."},
    ])
    # 'xylophone' is in no entry, so AND finds nothing.
    hits = await search_archive("budget offsite xylophone")
    # Ranked by relevance: the entry matching two of the terms comes first.
    assert [h["id"] for h in hits] == ["two", "one"]
    assert all(h["match"] == "any" for h in hits)
    assert "<mark>" in hits[0]["snippet"]
    # Same result shape as an AND hit.
    assert set(hits[0]) == set((await search_archive("budget"))[0])


async def test_search_single_term_has_no_fallback(initialized_db):
    await save_transcription("a", "a.mp3", [
        {"speaker": "S0", "start": 0, "end": 1, "text": "Hiring is paused."},
    ])
    assert await search_archive("xylophone") == []
    # A reserved word is not a term: this is still a one-term query.
    assert await search_archive("xylophone AND") == []


async def test_search_fallback_finds_nothing_when_no_term_matches(initialized_db):
    await save_transcription("a", "a.mp3", SAMPLE_SEGMENTS)
    assert await search_archive("xylophone zeppelin") == []


@pytest.mark.parametrize("query", [
    'budget" OR xylophone',
    "budget) OR (xylophone",
    "budget NEAR/2 xylophone",
    "filename: budget NOT xylophone",
    "budget* ^xylophone -zeppelin",
    "bud'get; DROP TABLE archive; -- xylophone",
    "budget\u201cxylophone\u201d \u2013 zeppelin",
    "OR OR budget xylophone AND NOT NEAR",
])
async def test_search_fallback_survives_hostile_input(initialized_db, query):
    """The OR retry is built from the same bare-word tokens: nothing the user
    types can become FTS5 syntax or raise, in either attempt."""
    await save_transcription("a", "a.mp3", [
        {"speaker": "S0", "start": 0, "end": 1, "text": "Budget review."},
    ])
    hits = await search_archive(query)   # AND fails on the absent word → OR retry
    assert [h["id"] for h in hits] == ["a"]
    assert [h["id"] for h in await list_archive()] == ["a"]


def test_fts_query_contains_only_bare_tokens_and_our_operator():
    q = 'Foo "bar" AND (baz) NEAR x:y* -z ^w'
    assert _sanitize_fts_query(q) == "foo* bar* baz* x* y* z* w*"
    assert _sanitize_fts_query(q, any_term=True) == "foo* OR bar* OR baz* OR x* OR y* OR z* OR w*"
    assert _sanitize_fts_query("AND or NOT near") == ""
    assert _sanitize_fts_query("AND or NOT near", any_term=True) == ""


async def test_search_empty_or_punctuation_only_returns_nothing(initialized_db):
    await save_transcription("a", "a.mp3", SAMPLE_SEGMENTS)
    assert await search_archive("") == []
    assert await search_archive("   ") == []
    assert await search_archive("!!!") == []


async def test_search_ignores_fts_operators_safely(initialized_db):
    """User typing FTS5-meaningful chars (quotes, AND, parens) must not error."""
    await save_transcription("a", "a.mp3", [
        {"speaker": "S0", "start": 0, "end": 1, "text": "Hello world."},
    ])
    hits = await search_archive('"hello" AND (world)')
    assert [h["id"] for h in hits] == ["a"]


async def test_search_reflects_renames(initialized_db):
    await save_transcription("a", "old.mp3", SAMPLE_SEGMENTS)
    assert await search_archive("freshname") == []
    await update_filename("a", "freshname.mp3")
    hits = await search_archive("freshname")
    assert [h["id"] for h in hits] == ["a"]


async def test_search_drops_deleted_entries(initialized_db):
    await save_transcription("a", "a.mp3", [
        {"speaker": "S0", "start": 0, "end": 1, "text": "Doomed transcript."},
    ])
    await delete_archive_entry("a")
    assert await search_archive("doomed") == []


async def test_init_db_backfills_existing_rows_into_fts(storage: Path):
    """Pre-existing rows (created before FTS index existed) get indexed on startup."""
    await init_db()
    # Insert a row directly bypassing save_transcription (simulating a legacy row),
    # then wipe FTS to mimic a fresh upgrade.
    import json as _json
    async with aiosqlite.connect(db_module.DB_PATH) as db:
        await db.execute(
            "INSERT INTO archive (id, filename, created_at, duration_s, speaker_count, "
            "result_json, speaker_names) VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("legacy", "legacy.mp3", "2026-01-01", 1.0, 1,
             _json.dumps([{"speaker": "S0", "start": 0, "end": 1, "text": "ancient meeting notes"}]), "{}"),
        )
        await db.execute("DELETE FROM archive_fts WHERE id = 'legacy'")
        await db.commit()
    # Re-run init_db — backfill should re-index the orphan.
    await init_db()
    hits = await search_archive("ancient")
    assert [h["id"] for h in hits] == ["legacy"]


# ── Failed uploads and rescued transcripts ───────────────────────────────────

def test_keep_failed_audio_moves_file_under_a_recognisable_name(storage: Path, tmp_path: Path):
    src = tmp_path / "tmpabc123.m4a"
    src.write_bytes(b"audio")
    kept = keep_failed_audio(src, "job-1", "Weekly sync (final).m4a")
    assert kept == db_module.FAILED_DIR / "Weekly_sync_final.job-1.m4a"
    assert kept.read_bytes() == b"audio"
    assert not src.exists()


def test_keep_failed_audio_confines_hostile_filenames(storage: Path, tmp_path: Path):
    src = tmp_path / "upload.bin"
    src.write_bytes(b"audio")
    kept = keep_failed_audio(src, "job-1", "../../../etc/passwd")
    assert kept.parent == db_module.FAILED_DIR
    assert kept.read_bytes() == b"audio"


def test_keep_failed_audio_same_file_twice_does_not_overwrite(storage: Path, tmp_path: Path):
    kept = []
    for job_id, content in (("job-1", b"first"), ("job-2", b"second")):
        src = tmp_path / "upload.mp3"
        src.write_bytes(content)
        kept.append(keep_failed_audio(src, job_id, "memo.mp3"))
    assert [k.read_bytes() for k in kept] == [b"first", b"second"]


def test_keep_failed_audio_missing_source_returns_none(storage: Path, tmp_path: Path):
    assert keep_failed_audio(tmp_path / "gone.mp3", "job-1", "memo.mp3") is None
    assert not db_module.FAILED_DIR.exists()


# ── Uploads left behind by a run that was killed ─────────────────────────────

def test_new_upload_path_creates_the_folder_and_names_the_file_after_the_job(storage: Path):
    assert not db_module.UPLOAD_DIR.exists()
    path = db_module.new_upload_path("job-1", ".webm")
    assert path == db_module.UPLOAD_DIR / "job-1.webm"
    assert db_module.UPLOAD_DIR.is_dir() and not path.exists()


def test_sweep_keeps_interrupted_uploads_and_removes_their_intermediates(storage: Path):
    """What a server killed mid-job leaves behind: the upload and the two WAVs
    the pipeline derived from it. The upload may be the only copy of a
    recording; the WAVs are scratch."""
    up = db_module.UPLOAD_DIR
    up.mkdir()
    (up / "job-1.webm").write_bytes(b"the recording")
    (up / "job-1.webm.wav").write_bytes(b"scratch")
    (up / "job-1.webm.diar.wav").write_bytes(b"scratch")
    (up / "job-2.wav").write_bytes(b"an uploaded wav")       # an upload, not an intermediate
    (up / "job-2.wav.wav").write_bytes(b"scratch")
    (up / ".lock").write_bytes(b"")

    kept = db_module.sweep_interrupted_uploads()

    failed = db_module.FAILED_DIR
    assert kept == [failed / "interrupted.job-1.webm", failed / "interrupted.job-2.wav"]
    assert (failed / "interrupted.job-1.webm").read_bytes() == b"the recording"
    assert (failed / "interrupted.job-2.wav").read_bytes() == b"an uploaded wav"
    assert sorted(p.name for p in failed.iterdir()) == ["interrupted.job-1.webm", "interrupted.job-2.wav"]
    assert [p.name for p in up.iterdir()] == [".lock"]


def test_sweep_never_deletes_a_file_it_does_not_recognise(storage: Path):
    """Only <upload>.….wav is scratch. Anything else might be a recording."""
    up = db_module.UPLOAD_DIR
    up.mkdir()
    (up / "job-1.tar.gz").write_bytes(b"odd")
    (up / "noextension").write_bytes(b"odd too")

    kept = db_module.sweep_interrupted_uploads()

    assert sorted(p.read_bytes() for p in kept) == [b"odd", b"odd too"]
    assert all(p.parent == db_module.FAILED_DIR for p in kept)
    assert list(up.iterdir()) == []


def test_sweep_leaves_upload_in_place_when_it_cannot_be_moved(storage: Path, monkeypatch):
    up = db_module.UPLOAD_DIR
    up.mkdir()
    (up / "job-1.webm").write_bytes(b"the recording")

    def refuse(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(db_module.shutil, "move", refuse)
    assert db_module.sweep_interrupted_uploads() == [up / "job-1.webm"]
    assert (up / "job-1.webm").read_bytes() == b"the recording"


def test_sweep_without_upload_dir_is_a_noop(storage: Path):
    assert db_module.sweep_interrupted_uploads() == []
    assert not db_module.UPLOAD_DIR.exists() and not db_module.FAILED_DIR.exists()


def test_upload_dir_can_be_claimed_by_one_holder_at_a_time(storage: Path):
    """A second server on the same data folder must not take the first one's
    running uploads for leftovers. flock is per open file, so a second open
    in this process stands in for the second process."""
    import fcntl
    import os

    assert db_module.claim_upload_dir() is True
    try:
        other = os.open(db_module.UPLOAD_DIR / ".lock", os.O_RDWR)
        try:
            with pytest.raises(OSError):
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            db_module.release_upload_dir()
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)   # free again
            assert db_module.claim_upload_dir() is False        # ...and now held elsewhere
        finally:
            os.close(other)
        assert db_module.claim_upload_dir() is True
    finally:
        db_module.release_upload_dir()


def test_write_rescue_file_roundtrip_and_no_partial_file(storage: Path):
    path = write_rescue_file("job-1", "Grüße.mp3", SAMPLE_SEGMENTS, ".mp3", error="database is locked")
    assert path == db_module.RESCUE_DIR / "job-1.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["id"] == "job-1" and data["filename"] == "Grüße.mp3"
    assert data["audio_ext"] == ".mp3" and data["segments"] == SAMPLE_SEGMENTS
    assert data["error"] == "database is locked" and data["created_at"]
    assert [p.name for p in db_module.RESCUE_DIR.iterdir()] == ["job-1.json"]


def test_write_rescue_file_failure_leaves_no_half_written_file(storage: Path):
    with pytest.raises(TypeError):
        write_rescue_file("job-1", "a.mp3", [{"speaker": object()}], ".mp3")   # not JSON-serializable
    assert list(db_module.RESCUE_DIR.iterdir()) == []


async def test_import_rescued_without_rescue_dir_is_a_noop(initialized_db):
    assert await import_rescued() == []


async def test_import_rescued_imports_and_removes_file(initialized_db):
    (db_module.AUDIO_DIR / "job-1.mp3").write_bytes(b"audio")
    path = write_rescue_file("job-1", "meeting.mp3", SAMPLE_SEGMENTS, ".mp3")
    created_at = json.loads(path.read_text())["created_at"]

    assert await import_rescued() == ["job-1"]

    entry = await get_archive_entry("job-1")
    assert entry["filename"] == "meeting.mp3"
    assert entry["segments"] == SAMPLE_SEGMENTS
    assert entry["audio_ext"] == ".mp3"
    assert entry["created_at"] == created_at
    assert not path.exists()
    assert [h["id"] for h in await search_archive("hello")] == ["job-1"]


async def test_import_rescued_records_missing_audio(initialized_db):
    """The row must not point at audio that is not there."""
    write_rescue_file("job-1", "meeting.mp3", SAMPLE_SEGMENTS, ".mp3")   # no audio file on disk
    assert await import_rescued() == ["job-1"]
    assert (await get_archive_entry("job-1"))["audio_ext"] is None


async def test_import_rescued_leaves_unreadable_files_alone(initialized_db):
    db_module.RESCUE_DIR.mkdir()
    broken = db_module.RESCUE_DIR / "broken.json"
    broken.write_text("{ not json")
    wrong_shape = db_module.RESCUE_DIR / "shape.json"
    wrong_shape.write_text(json.dumps({"id": "x", "filename": "a.mp3", "segments": "nope"}))
    half_written = db_module.RESCUE_DIR / "job-9.json.part"
    half_written.write_text('{"id": "job-9", "filename": "a.mp3", "segm')
    good = write_rescue_file("job-1", "meeting.mp3", SAMPLE_SEGMENTS, None)

    assert await import_rescued() == ["job-1"]   # one bad file does not block the rest

    assert broken.exists() and wrong_shape.exists() and half_written.exists()
    assert not good.exists()
    assert [e["id"] for e in await list_archive()] == ["job-1"]


async def test_import_rescued_keeps_file_when_save_fails(initialized_db, monkeypatch):
    path = write_rescue_file("job-1", "meeting.mp3", SAMPLE_SEGMENTS, None)

    async def locked(*args, **kwargs):
        raise aiosqlite.OperationalError("database is locked")

    with monkeypatch.context() as m:
        m.setattr(db_module, "save_transcription", locked)
        assert await import_rescued() == []
    assert path.exists()                       # still there for the next start
    assert await get_archive_entry("job-1") is None

    assert await import_rescued() == ["job-1"]
    assert not path.exists()


async def test_import_rescued_is_idempotent_when_entry_already_exists(initialized_db):
    """Interrupted between commit and unlink last time: do not import twice,
    and do not disturb what the owner did to the entry since."""
    await save_transcription("job-1", "meeting.mp3", SAMPLE_SEGMENTS, None)
    await update_filename("job-1", "renamed.mp3")
    path = write_rescue_file("job-1", "meeting.mp3", SAMPLE_SEGMENTS, None)

    assert await import_rescued() == ["job-1"]

    assert not path.exists()
    assert [e["filename"] for e in await list_archive()] == ["renamed.mp3"]


# ── Language and structured summaries (schema version 3) ─────────────────────

async def test_archive_of_the_previous_version_gets_the_language_column(initialized_db):
    await save_transcription("a", "x.mp3", SAMPLE_SEGMENTS)
    await save_summary("a", "- kept")
    async with aiosqlite.connect(db_module.DB_PATH) as db:
        await db.execute("ALTER TABLE archive DROP COLUMN language")
        await db.execute("UPDATE schema_version SET version = 2")
        await db.commit()

    await init_db()
    entry = await get_archive_entry("a")
    assert entry["language"] is None
    assert entry["summary"] == "- kept" and entry["segments"] == SAMPLE_SEGMENTS
    await save_transcription("b", "y.mp3", SAMPLE_SEGMENTS, language="de")
    assert (await get_archive_entry("b"))["language"] == "de"


async def test_language_survives_a_rescue_file(initialized_db):
    write_rescue_file("new", "a.mp3", SAMPLE_SEGMENTS, None, language="pl")
    old = write_rescue_file("old", "b.mp3", SAMPLE_SEGMENTS, None)
    data = json.loads(old.read_text())
    del data["language"]                      # as written before there was one
    old.write_text(json.dumps(data))
    assert sorted(await import_rescued()) == ["new", "old"]
    assert (await get_archive_entry("new"))["language"] == "pl"
    assert (await get_archive_entry("old"))["language"] is None


async def test_structured_summary_round_trip(initialized_db):
    summary = {"format": "nota-summary", "version": 1, "overview": "Grüße", "sections": []}
    await save_transcription("a", "x.mp3", SAMPLE_SEGMENTS)
    await save_summary("a", summary)
    assert (await get_archive_entry("a"))["summary"] == summary
    assert (await list_archive())[0]["has_summary"] == 1
