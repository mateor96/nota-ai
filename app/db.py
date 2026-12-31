import fcntl
import json
import logging
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

import aiosqlite

from . import glossary as glossary_rules
from . import keychain
from . import summary as summaries

logger = logging.getLogger(__name__)

DB_PATH   = Path.home() / ".transcribe" / "archive.db"
AUDIO_DIR = Path.home() / ".transcribe" / "audio"
# Uploads of jobs that are still running, as <job id><extension>. Not the
# system temp dir on purpose: when the server dies mid-job (crash, kill,
# closed terminal, power loss) no failure handling gets to run, and a
# recording made in the Record tab then exists only as this file - the
# browser deleted its own copy when the upload was accepted. Here the next
# start finds it (sweep_interrupted_uploads); in $TMPDIR it would sit under a
# random name until macOS purges it.
UPLOAD_DIR = Path.home() / ".transcribe" / "uploads"
# Original uploads of jobs that did not make it into the archive. Nothing in
# here is ever deleted by the app: a recording may exist nowhere else.
FAILED_DIR = Path.home() / ".transcribe" / "failed"
# Finished transcripts whose archive write failed, one JSON file per job,
# waiting for import_rescued() on the next start.
RESCUE_DIR = Path.home() / ".transcribe" / "rescue"

# Bump this and append a migration to _MIGRATIONS when the schema changes.
SCHEMA_VERSION = 3


def _connect() -> aiosqlite.Connection:
    return aiosqlite.connect(DB_PATH)


async def _configure(db: aiosqlite.Connection) -> None:
    # WAL lets readers and a writer coexist; busy_timeout makes a second
    # writer wait instead of failing immediately with "database is locked".
    await db.execute("PRAGMA journal_mode=WAL")
    await db.execute("PRAGMA busy_timeout=5000")


async def _column_exists(db: aiosqlite.Connection, table: str, column: str) -> bool:
    async with db.execute(f"PRAGMA table_info({table})") as cur:
        return any(row[1] == column for row in await cur.fetchall())


async def _get_schema_version(db: aiosqlite.Connection) -> int:
    await db.execute(
        "CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL)"
    )
    async with db.execute("SELECT version FROM schema_version") as cur:
        row = await cur.fetchone()
    return row[0] if row else 0


async def _set_schema_version(db: aiosqlite.Connection, version: int) -> None:
    await db.execute("DELETE FROM schema_version")
    await db.execute("INSERT INTO schema_version (version) VALUES (?)", (version,))


async def _migrate_to_v1(db: aiosqlite.Connection) -> None:
    """Baseline migration — brings any pre-versioning database up to date.

    Legacy databases predate the schema_version table, so we can't know which
    of the incremental ALTERs already ran; column checks make each step
    idempotent instead of guessing with a swallowed exception.
    """
    for table, column, ddl in (
        ("archive",  "speaker_names", "ALTER TABLE archive ADD COLUMN speaker_names TEXT NOT NULL DEFAULT '{}'"),
        ("archive",  "summary",       "ALTER TABLE archive ADD COLUMN summary TEXT"),
        ("archive",  "audio_ext",     "ALTER TABLE archive ADD COLUMN audio_ext TEXT"),
        ("settings", "prompt_style",  "ALTER TABLE settings ADD COLUMN prompt_style TEXT NOT NULL DEFAULT 'meeting'"),
        ("settings", "custom_prompt", "ALTER TABLE settings ADD COLUMN custom_prompt TEXT NOT NULL DEFAULT ''"),
    ):
        if not await _column_exists(db, table, column):
            await db.execute(ddl)

    # Move any legacy plaintext api_key out of SQLite into the OS keychain.
    async with db.execute("SELECT api_key FROM settings WHERE id = 1") as cur:
        row = await cur.fetchone()
    if row and row[0]:
        keychain.set_api_key(row[0])
        await db.execute("UPDATE settings SET api_key = '' WHERE id = 1")


async def _migrate_to_v2(db: aiosqlite.Connection) -> None:
    """The owner's glossary, and the log of replacements made with it.

    wrong_forms is a JSON list of strings. A replacement's id is written into
    the transcripts it changed (see app/glossary.py), so ids must never be
    handed out twice: AUTOINCREMENT, and rows are never deleted - an undone
    replacement is marked with undone_at.
    """
    await db.execute("""
        CREATE TABLE IF NOT EXISTS glossary (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            term        TEXT NOT NULL,
            wrong_forms TEXT NOT NULL DEFAULT '[]',
            created_at  TEXT NOT NULL
        )
    """)
    await db.execute("""
        CREATE TABLE IF NOT EXISTS glossary_replacements (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            wrong_form TEXT NOT NULL,
            term       TEXT NOT NULL,
            count      INTEGER NOT NULL,
            entry_ids  TEXT NOT NULL DEFAULT '[]',
            undone_at  TEXT
        )
    """)


async def _migrate_to_v3(db: aiosqlite.Connection) -> None:
    """The language Whisper detected, as its code ("de"). NULL for entries made
    before: a summary then goes by the text alone (see app/summarize.py)."""
    if not await _column_exists(db, "archive", "language"):
        await db.execute("ALTER TABLE archive ADD COLUMN language TEXT")


_MIGRATIONS = [
    (1, _migrate_to_v1),
    (2, _migrate_to_v2),
    (3, _migrate_to_v3),
]


async def init_db() -> None:
    DB_PATH.parent.mkdir(exist_ok=True)
    AUDIO_DIR.mkdir(exist_ok=True)
    async with _connect() as db:
        await _configure(db)
        await db.execute("""
            CREATE TABLE IF NOT EXISTS archive (
                id            TEXT PRIMARY KEY,
                filename      TEXT NOT NULL,
                created_at    TEXT NOT NULL,
                duration_s    REAL,
                speaker_count INTEGER,
                result_json   TEXT NOT NULL,
                speaker_names TEXT NOT NULL DEFAULT '{}',
                summary       TEXT,
                audio_ext     TEXT
            )
        """)
        await db.execute("""
            CREATE TABLE IF NOT EXISTS settings (
                id            INTEGER PRIMARY KEY CHECK (id = 1),
                provider      TEXT NOT NULL DEFAULT 'lmstudio',
                base_url      TEXT NOT NULL DEFAULT 'http://localhost:1234',
                model         TEXT NOT NULL DEFAULT '',
                api_key       TEXT NOT NULL DEFAULT '',
                prompt_style  TEXT NOT NULL DEFAULT 'meeting',
                custom_prompt TEXT NOT NULL DEFAULT ''
            )
        """)
        # FTS5 index over filename + concatenated transcript text.
        await db.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS archive_fts "
            "USING fts5(id UNINDEXED, filename, transcript, tokenize='unicode61')"
        )

        version = await _get_schema_version(db)
        for target, migrate in _MIGRATIONS:
            if version < target:
                logger.info("Migrating database schema to version %d", target)
                await migrate(db)
                version = target
        await _set_schema_version(db, version)

        # Self-healing FTS backfill: index any archive rows missing from the
        # search index (rows that pre-date it, or drift). Kept in sync by the
        # save/update/delete helpers below; this query is cheap at this
        # app's scale.
        async with db.execute(
            "SELECT id, filename, result_json FROM archive "
            "WHERE id NOT IN (SELECT id FROM archive_fts)"
        ) as cur:
            missing = await cur.fetchall()
        for row_id, fname, result_json in missing:
            try:
                segments = json.loads(result_json)
            except json.JSONDecodeError:
                logger.warning("Archive entry %s has unparseable result_json; indexing without transcript", row_id)
                segments = []
            await db.execute(
                "INSERT INTO archive_fts (id, filename, transcript) VALUES (?, ?, ?)",
                (row_id, fname, _segments_to_text(segments)),
            )
        await db.commit()


def _segments_to_text(segments: list) -> str:
    return "\n".join(s.get("text", "").strip() for s in segments if s.get("text"))


async def _fts_upsert(db, entry_id: str, filename: str, transcript: str) -> None:
    await db.execute("DELETE FROM archive_fts WHERE id = ?", (entry_id,))
    await db.execute(
        "INSERT INTO archive_fts (id, filename, transcript) VALUES (?, ?, ?)",
        (entry_id, filename, transcript),
    )


async def save_transcription(
    job_id: str,
    filename: str,
    segments: list,
    audio_ext: str | None = None,
    created_at: str | None = None,
    language: str | None = None,
    speaker_names: dict | None = None,
) -> None:
    duration = segments[-1]["end"] if segments else 0
    speakers = len({s["speaker"] for s in segments})
    # A rescued transcript keeps the time it was made, not the time it was
    # finally imported.
    created_at = created_at or datetime.now(timezone.utc).isoformat()
    async with _connect() as db:
        await _configure(db)
        await db.execute(
            """INSERT INTO archive (id, filename, created_at, duration_s, speaker_count, result_json, speaker_names, audio_ext, language)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (job_id, filename, created_at, duration, speakers, json.dumps(segments),
             json.dumps(speaker_names or {}), audio_ext, language),
        )
        await _fts_upsert(db, job_id, filename, _segments_to_text(segments))
        await db.commit()


# ── Failed jobs and rescued transcripts ──────────────────────────────────────

def _safe_stem(filename: str, limit: int = 60) -> str:
    """A filesystem-safe, recognisable stem from a client-supplied filename."""
    stem = Path(Path(filename).name).stem
    stem = re.sub(r"[^\w.-]+", "_", stem, flags=re.UNICODE).strip("._")
    return stem[:limit] or "audio"


def keep_failed_audio(src: str | Path, job_id: str, filename: str) -> Path | None:
    """Move a job's original audio into FAILED_DIR; return where it is now.

    Called when a job cannot finish. The upload may be the only copy of a
    recording (the Record tab deletes the browser's copy once the server has
    accepted the upload), so it is never deleted: if the move itself fails
    the file stays where it was and that path is returned instead. None means
    there was no file to keep.
    """
    src = Path(src)
    if not src.exists():
        return None
    ext = re.sub(r"[^\w.-]+", "_", Path(filename).suffix or src.suffix) or ".audio"
    # Original name first so the owner can recognise the recording; the job
    # id keeps two failed uploads of the same file apart.
    dest = FAILED_DIR / f"{_safe_stem(filename)}.{job_id}{ext}"
    try:
        FAILED_DIR.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dest))
        return dest
    except (OSError, ValueError):
        logger.warning("Could not move %s to %s - leaving it in place", src, dest, exc_info=True)
        return src if src.exists() else None


def new_upload_path(job_id: str, suffix: str) -> Path:
    """Where POST /transcribe writes the upload of job `job_id`."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    return UPLOAD_DIR / f"{job_id}{suffix}"


# File descriptor of UPLOAD_DIR's lock file while this process holds the lock.
_upload_lock: int | None = None


def claim_upload_dir() -> bool:
    """Take the lock that says "what is in UPLOAD_DIR belongs to this process".

    False means another running server holds it: a second instance started on
    the same data folder, typically by mistake while the first one is still
    transcribing. That one's uploads are not leftovers and must not be swept.
    The lock is an flock, so it goes away with the process however it ends.
    """
    global _upload_lock
    release_upload_dir()
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    fd = os.open(UPLOAD_DIR / ".lock", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return False
    _upload_lock = fd
    return True


def release_upload_dir() -> None:
    global _upload_lock
    if _upload_lock is not None:
        os.close(_upload_lock)
        _upload_lock = None


def sweep_interrupted_uploads() -> list[Path]:
    """Move uploads an earlier run left in UPLOAD_DIR to FAILED_DIR.

    Call at server start, after claim_upload_dir() succeeded. No job of this
    process exists yet, so every file found belongs to a job that died with a
    previous process before its failure handling could run. The original
    audio is kept like that of any other failed job. The pipeline's WAV
    intermediates sit next to it as <upload>.wav, <upload>.diar.wav and so on -
    the only names here with a second dot - and are scratch: those are deleted.
    Returns where the kept uploads are now.
    """
    if not UPLOAD_DIR.is_dir():
        return []
    kept: list[Path] = []
    for path in sorted(UPLOAD_DIR.iterdir()):
        if path.name.startswith(".") or not path.is_file():
            continue   # the lock file
        job_id, _, rest = path.name.partition(".")
        if "." in rest and path.suffix == ".wav":
            try:
                path.unlink()
            except OSError:
                logger.warning("Could not remove leftover %s", path, exc_info=True)
            continue
        # Anything else is treated as a recording and kept, never deleted.
        dest = keep_failed_audio(path, job_id, f"interrupted.{rest}" if rest else "interrupted")
        if dest is not None:
            logger.warning("Upload %s belongs to a transcription that was interrupted; kept at %s", path.name, dest)
            kept.append(dest)
    return kept


def write_rescue_file(
    job_id: str,
    filename: str,
    segments: list,
    audio_ext: str | None,
    error: str = "",
    language: str | None = None,
) -> Path:
    """Write a finished transcript to RESCUE_DIR when the archive refused it.

    Raises if the file cannot be written; the caller then has to keep the
    transcript alive some other way. Written to a temporary name and renamed,
    so import_rescued() never sees a half-written file.
    """
    RESCUE_DIR.mkdir(parents=True, exist_ok=True)
    path = RESCUE_DIR / f"{job_id}.json"
    payload = {
        "version":    1,
        "id":         job_id,
        "filename":   filename,
        "audio_ext":  audio_ext,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "error":      error,
        "language":   language,
        "segments":   segments,
    }
    tmp = path.with_name(path.name + ".part")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    return path


async def import_rescued() -> list[str]:
    """Import every rescue file into the archive; return the imported ids.

    Runs at server start. A rescue file is removed only once its transcript
    is committed to the archive (or turns out to be there already); a file
    that cannot be read or saved is left alone and tried again next start.
    """
    if not RESCUE_DIR.is_dir():
        return []
    imported: list[str] = []
    for path in sorted(RESCUE_DIR.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            entry_id  = data["id"]
            filename  = data["filename"]
            segments  = data["segments"]
            audio_ext = data.get("audio_ext")
            audio_ext = audio_ext if isinstance(audio_ext, str) and audio_ext else None
            if not (isinstance(entry_id, str) and entry_id
                    and isinstance(filename, str) and isinstance(segments, list)):
                raise ValueError("unexpected rescue file layout")
        except Exception:
            logger.warning("Rescue file %s is unreadable - leaving it in place", path, exc_info=True)
            continue

        try:
            if await get_archive_entry(entry_id) is None:
                # The audio was already moved into AUDIO_DIR under this id
                # before the save failed. If it has gone missing since, record
                # the entry as audio-less rather than pointing at nothing.
                if audio_ext and not (AUDIO_DIR / f"{entry_id}{audio_ext}").exists():
                    logger.warning("Audio for rescued transcript %s is missing; importing without audio", entry_id)
                    audio_ext = None
                await save_transcription(
                    entry_id, filename, segments, audio_ext,
                    created_at=data.get("created_at") or None,
                    language=data.get("language"),   # not in files of older versions
                )
            # else: the row exists - an earlier import was interrupted between
            # commit and unlink. Nothing left to do but drop the file.
        except Exception:
            logger.warning("Could not import rescue file %s - will retry on next start", path, exc_info=True)
            continue

        try:
            path.unlink()
        except OSError:
            logger.warning("Imported %s but could not remove %s", entry_id, path, exc_info=True)
        imported.append(entry_id)
        logger.info("Imported rescued transcript %s (%s) into the archive", entry_id, filename)
    return imported


async def list_archive() -> list[dict]:
    async with _connect() as db:
        await _configure(db)
        db.row_factory = aiosqlite.Row
        async with db.execute(
            """SELECT id, filename, created_at, duration_s, speaker_count,
                      CASE WHEN summary IS NOT NULL AND summary != '' THEN 1 ELSE 0 END AS has_summary
               FROM archive ORDER BY created_at DESC"""
        ) as cur:
            return [dict(r) for r in await cur.fetchall()]


async def get_archive_entry(entry_id: str) -> dict | None:
    async with _connect() as db:
        await _configure(db)
        db.row_factory = aiosqlite.Row
        async with db.execute("SELECT * FROM archive WHERE id = ?", (entry_id,)) as cur:
            row = await cur.fetchone()
    if row is None:
        return None
    d = dict(row)
    d["segments"]      = json.loads(d.pop("result_json"))
    d["speaker_names"] = json.loads(d.get("speaker_names") or "{}")
    d["summary"]       = summaries.loads(d.get("summary"))
    return d


async def update_speaker_names(entry_id: str, names: dict) -> bool:
    async with _connect() as db:
        await _configure(db)
        cur = await db.execute(
            "UPDATE archive SET speaker_names = ? WHERE id = ?",
            (json.dumps(names), entry_id),
        )
        await db.commit()
        return cur.rowcount > 0


async def update_filename(entry_id: str, filename: str) -> bool:
    async with _connect() as db:
        await _configure(db)
        cur = await db.execute(
            "UPDATE archive SET filename = ? WHERE id = ?",
            (filename, entry_id),
        )
        if cur.rowcount > 0:
            await db.execute(
                "UPDATE archive_fts SET filename = ? WHERE id = ?",
                (filename, entry_id),
            )
        await db.commit()
        return cur.rowcount > 0


async def get_settings() -> dict:
    async with _connect() as db:
        await _configure(db)
        db.row_factory = aiosqlite.Row
        async with db.execute(
            "SELECT provider, base_url, model, prompt_style, custom_prompt FROM settings WHERE id = 1"
        ) as cur:
            row = await cur.fetchone()
    if row is None:
        return {
            "provider": "lmstudio",
            "base_url": "http://localhost:1234",
            "model": "",
            "api_key": keychain.get_api_key(),
            "prompt_style": "meeting",
            "custom_prompt": "",
        }
    cfg = dict(row)
    cfg["api_key"] = keychain.get_api_key()
    return cfg


async def save_settings(
    provider: str,
    base_url: str,
    model: str,
    api_key: str = "",
    prompt_style: str = "meeting",
    custom_prompt: str = "",
    *,
    clear_api_key: bool = False,
) -> None:
    # An empty api_key means "no change", never "delete": the settings form
    # posts an empty key whenever the key field was left blank or a local
    # provider is selected, and that used to wipe the stored key. Removing
    # it takes the explicit clear_api_key flag.
    if api_key:
        keychain.set_api_key(api_key)
    elif clear_api_key:
        keychain.set_api_key("")
    async with _connect() as db:
        await _configure(db)
        await db.execute(
            """INSERT OR REPLACE INTO settings
               (id, provider, base_url, model, api_key, prompt_style, custom_prompt)
               VALUES (1, ?, ?, ?, '', ?, ?)""",
            (provider, base_url, model, prompt_style, custom_prompt),
        )
        await db.commit()


async def save_summary(entry_id: str, summary: str | dict) -> bool:
    """Store a summary: text, or the structure described in app/summary.py."""
    async with _connect() as db:
        await _configure(db)
        cur = await db.execute(
            "UPDATE archive SET summary = ? WHERE id = ?", (summaries.dumps(summary), entry_id)
        )
        await db.commit()
        return cur.rowcount > 0


async def delete_archive_entry(entry_id: str) -> bool:
    async with _connect() as db:
        await _configure(db)
        async with db.execute("SELECT audio_ext FROM archive WHERE id = ?", (entry_id,)) as cur:
            row = await cur.fetchone()
        cur = await db.execute("DELETE FROM archive WHERE id = ?", (entry_id,))
        await db.execute("DELETE FROM archive_fts WHERE id = ?", (entry_id,))
        await db.commit()
        if cur.rowcount > 0 and row and row[0]:
            audio_path = AUDIO_DIR / f"{entry_id}{row[0]}"
            try:
                audio_path.unlink()
            except OSError:
                pass
        return cur.rowcount > 0


# ── Glossary ─────────────────────────────────────────────────────────────────
# Entries, and replacing a known wrong form by its term in archived
# transcripts. The rules for what matches and how a replacement is recorded
# in a transcript are in app/glossary.py; this is the storage side.

# Ids arrive from the URL as arbitrary integers. SQLite's are signed 64-bit,
# and binding anything larger raises OverflowError instead of finding nothing.
_MAX_ROWID = 2**63 - 1


class GlossaryConflict(Exception):
    """The term is already in the glossary."""


class ReplacementChanged(Exception):
    """The number of matches is not the number the user confirmed."""

    def __init__(self, count: int) -> None:
        super().__init__(f"{count} match(es) now")
        self.count = count


def _glossary_entry(row) -> dict:
    try:
        forms = json.loads(row[2] or "[]")
    except json.JSONDecodeError:
        forms = []
    return {"id": row[0], "term": row[1],
            "wrong_forms": [f for f in forms if isinstance(f, str)]}


async def _glossary_rows(db: aiosqlite.Connection) -> list[dict]:
    # By id: the order the entries were added in. That order decides which
    # terms reach the decoder when the glossary outgrows its prompt budget
    # (see transcribe._GLOSSARY_MAX_TOKENS), so it must be stable.
    async with db.execute("SELECT id, term, wrong_forms FROM glossary ORDER BY id") as cur:
        return [_glossary_entry(row) for row in await cur.fetchall()]


async def list_glossary() -> list[dict]:
    async with _connect() as db:
        await _configure(db)
        return await _glossary_rows(db)


def _term_taken(entries: list[dict], term: str, except_id: int | None = None) -> bool:
    # Compared in Python: SQLite's NOCASE only knows ASCII.
    return any(e["term"].casefold() == term.casefold() and e["id"] != except_id
               for e in entries)


async def add_glossary_entry(term: str, wrong_forms: list[str]) -> dict:
    """Store a new entry. `term` and `wrong_forms` come from glossary.clean_entry."""
    async with _connect() as db:
        await _configure(db)
        # IMMEDIATE: the duplicate check and the insert are one step, also
        # with two tabs saving at once.
        await db.execute("BEGIN IMMEDIATE")
        entries = await _glossary_rows(db)
        if _term_taken(entries, term):
            raise GlossaryConflict(term)
        if len(entries) >= glossary_rules.MAX_ENTRIES:
            raise glossary_rules.GlossaryError(
                f"The glossary is full ({glossary_rules.MAX_ENTRIES} terms).")
        cur = await db.execute(
            "INSERT INTO glossary (term, wrong_forms, created_at) VALUES (?, ?, ?)",
            (term, json.dumps(wrong_forms), datetime.now(timezone.utc).isoformat()),
        )
        await db.commit()
        return {"id": cur.lastrowid, "term": term, "wrong_forms": wrong_forms}


async def update_glossary_entry(entry_id: int, term: str, wrong_forms: list[str]) -> dict | None:
    """Change an entry in place (it keeps its position). None if there is no such entry."""
    async with _connect() as db:
        await _configure(db)
        await db.execute("BEGIN IMMEDIATE")
        entries = await _glossary_rows(db)
        if not any(e["id"] == entry_id for e in entries):
            return None
        if _term_taken(entries, term, except_id=entry_id):
            raise GlossaryConflict(term)
        await db.execute(
            "UPDATE glossary SET term = ?, wrong_forms = ? WHERE id = ?",
            (term, json.dumps(wrong_forms), entry_id),
        )
        await db.commit()
        return {"id": entry_id, "term": term, "wrong_forms": wrong_forms}


async def delete_glossary_entry(entry_id: int) -> bool:
    """Remove an entry. Replacements already made with it stay as they are."""
    if not 0 < entry_id <= _MAX_ROWID:
        return False
    async with _connect() as db:
        await _configure(db)
        cur = await db.execute("DELETE FROM glossary WHERE id = ?", (entry_id,))
        await db.commit()
        return cur.rowcount > 0


def _parse_segments(entry_id: str, result_json: str) -> list | None:
    try:
        segments = json.loads(result_json)
    except json.JSONDecodeError:
        logger.warning("Archive entry %s has unparseable result_json; skipping it", entry_id)
        return None
    if not isinstance(segments, list) or not all(isinstance(seg, dict) for seg in segments):
        logger.warning("Archive entry %s does not hold a list of segments; skipping it", entry_id)
        return None
    # One damaged entry must not fail a lookup across the whole archive.
    for seg in segments:
        words = seg.get("words") or []
        if not isinstance(words, list) or not all(isinstance(w, dict) for w in words):
            logger.warning("Archive entry %s has a damaged word list; skipping it", entry_id)
            return None
    return segments


async def glossary_occurrences(entry_id: str | None = None) -> list[dict] | None:
    """Known wrong forms that occur in the archive, with how often.

    One item per (term, wrong form) pair that has at least one match:
    {"glossary_id", "term", "form", "here", "archive"}. "archive" is
    {"count", "transcripts": [{"id", "filename", "count"}], "examples"}.
    With `entry_id`, only pairs found in that transcript are listed and
    "here" is {"count", "examples"} for it; without, "here" is None.
    None means `entry_id` names no archive entry.

    Read-only: this is what the user is shown before deciding to replace.
    """
    async with _connect() as db:
        await _configure(db)
        pairs = [
            {"glossary_id": entry["id"], "term": entry["term"], "form": form, "here": None,
             "matcher": glossary_rules.matcher(form, entry["term"])}
            for entry in await _glossary_rows(db) for form in entry["wrong_forms"]
        ]
        if entry_id is not None:
            async with db.execute("SELECT result_json FROM archive WHERE id = ?", (entry_id,)) as cur:
                row = await cur.fetchone()
            if row is None:
                return None
            # This runs whenever a transcript is opened. Only the pairs that
            # occur in it are worth a look at the rest of the archive, and
            # usually that is none.
            here_segments = _parse_segments(entry_id, row[0]) or []
            present = []
            for pair in pairs:
                n = glossary_rules.count(here_segments, pair["matcher"])
                if n:
                    pair["here"] = {"count": n,
                                    "examples": glossary_rules.examples(here_segments, pair["matcher"])}
                    present.append(pair)
            pairs = present
        if not pairs:
            return []
        async with db.execute(
            "SELECT id, filename, result_json FROM archive ORDER BY created_at DESC"
        ) as cur:
            rows = await cur.fetchall()

    transcripts = []    # (id, filename, segments, plain text for a cheap first look)
    for row_id, filename, result_json in rows:
        segments = _parse_segments(row_id, result_json)
        if segments is not None:
            transcripts.append((row_id, filename, segments, glossary_rules.plain_text(segments)))

    found: list[dict] = []
    for pair in pairs:
        m = pair.pop("matcher")
        per_transcript = []
        samples: list[dict] = []
        for row_id, filename, segments, text in transcripts:
            if not glossary_rules.might_contain(text, m):
                continue
            n = glossary_rules.count(segments, m)
            if n:
                per_transcript.append({"id": row_id, "filename": filename, "count": n})
                if len(samples) < 3:
                    samples += glossary_rules.examples(segments, m, limit=3 - len(samples))
        if not per_transcript:
            continue
        pair["archive"] = {
            "count": sum(t["count"] for t in per_transcript),
            "transcripts": per_transcript,
            "examples": samples,
        }
        found.append(pair)
    return found


async def apply_replacement(
    form: str, term: str, entry_id: str | None = None, expect: int | None = None,
) -> dict | None:
    """Replace `form` by `term` in one transcript, or in all of them.

    All or nothing: the segment text, the word list and the search index of
    every transcript concerned change in ONE transaction, together with the
    log row that makes the replacement undoable. `expect` is the number of
    matches the user was shown and confirmed; if the archive holds a
    different number by now, nothing is changed and ReplacementChanged
    carries the current one.

    Returns {"id", "count", "entries": [{"id", "filename", "count"}]}; "id"
    is None when there was nothing to replace. None means `entry_id` names
    no archive entry.
    """
    m = glossary_rules.matcher(form, term)
    async with _connect() as db:
        await _configure(db)
        # IMMEDIATE takes the write lock before the transcripts are read, so
        # what is written back is based on what is in the archive now.
        await db.execute("BEGIN IMMEDIATE")
        if entry_id is None:
            query, args = "SELECT id, filename, result_json FROM archive ORDER BY created_at DESC", ()
        else:
            query, args = "SELECT id, filename, result_json FROM archive WHERE id = ?", (entry_id,)
        async with db.execute(query, args) as cur:
            rows = await cur.fetchall()
        if entry_id is not None and not rows:
            return None

        affected = []
        total = 0
        for row_id, filename, result_json in rows:
            segments = _parse_segments(row_id, result_json)
            n = glossary_rules.count(segments, m) if segments else 0
            if n:
                affected.append((row_id, filename, segments))
                total += n
        if expect is not None and total != expect:
            raise ReplacementChanged(total)
        if not total:
            return {"id": None, "count": 0, "entries": []}

        cur = await db.execute(
            """INSERT INTO glossary_replacements (created_at, wrong_form, term, count, entry_ids)
               VALUES (?, ?, ?, ?, ?)""",
            (datetime.now(timezone.utc).isoformat(), form, term, total,
             json.dumps([row_id for row_id, _, _ in affected])),
        )
        replacement_id = cur.lastrowid
        changed = []
        for row_id, filename, segments in affected:
            new_segments, n = glossary_rules.replace(segments, m, term, replacement_id)
            await db.execute(
                "UPDATE archive SET result_json = ? WHERE id = ?",
                (json.dumps(new_segments), row_id),
            )
            await _fts_upsert(db, row_id, filename, _segments_to_text(new_segments))
            changed.append({"id": row_id, "filename": filename, "count": n})
        await db.commit()
        return {"id": replacement_id, "count": total, "entries": changed}


async def undo_replacement(replacement_id: int) -> dict | None:
    """Take one replacement back everywhere it was made, in one transaction.

    Every word it changed gets its original text and timing back; whatever
    else has happened to the transcripts since is left alone. Returns
    {"id", "wrong_form", "term", "count", "entries", "already_undone"}, or
    None if there is no such replacement. A transcript deleted in the
    meantime is simply not there to restore.
    """
    if not 0 < replacement_id <= _MAX_ROWID:
        return None
    async with _connect() as db:
        await _configure(db)
        await db.execute("BEGIN IMMEDIATE")
        async with db.execute(
            "SELECT wrong_form, term, entry_ids, undone_at FROM glossary_replacements WHERE id = ?",
            (replacement_id,),
        ) as cur:
            row = await cur.fetchone()
        if row is None:
            return None
        result = {"id": replacement_id, "wrong_form": row[0], "term": row[1],
                  "count": 0, "entries": [], "already_undone": row[3] is not None}
        if row[3] is not None:
            return result
        try:
            entry_ids = [i for i in json.loads(row[2] or "[]") if isinstance(i, str)]
        except json.JSONDecodeError:
            entry_ids = []
        for row_id in entry_ids:
            async with db.execute(
                "SELECT filename, result_json FROM archive WHERE id = ?", (row_id,)
            ) as cur:
                found = await cur.fetchone()
            if found is None:
                continue
            segments = _parse_segments(row_id, found[1])
            if segments is None:
                continue
            restored, n = glossary_rules.undo(segments, replacement_id)
            if not n:
                continue
            await db.execute(
                "UPDATE archive SET result_json = ? WHERE id = ?",
                (json.dumps(restored), row_id),
            )
            await _fts_upsert(db, row_id, found[0], _segments_to_text(restored))
            result["entries"].append({"id": row_id, "filename": found[0], "count": n})
            result["count"] += n
        await db.execute(
            "UPDATE glossary_replacements SET undone_at = ? WHERE id = ?",
            (datetime.now(timezone.utc).isoformat(), replacement_id),
        )
        await db.commit()
        return result


async def list_replacements(limit: int = 20) -> list[dict]:
    """Replacements that can still be undone, newest first."""
    async with _connect() as db:
        await _configure(db)
        async with db.execute(
            """SELECT id, created_at, wrong_form, term, count, entry_ids
               FROM glossary_replacements WHERE undone_at IS NULL
               ORDER BY id DESC LIMIT ?""",
            (limit,),
        ) as cur:
            rows = await cur.fetchall()
    out = []
    for rid, created_at, form, term, count, entry_ids in rows:
        try:
            transcripts = len(json.loads(entry_ids or "[]"))
        except json.JSONDecodeError:
            transcripts = 0
        out.append({"id": rid, "created_at": created_at, "wrong_form": form,
                    "term": term, "count": count, "transcripts": transcripts})
    return out


_FTS_RESERVED = {"and", "or", "not", "near"}


def _fts_tokens(q: str) -> list[str]:
    """Reduce free-form user input to tokens that are safe inside FTS5 MATCH.

    FTS5 raises on stray operators, quotes, and many Unicode punctuation
    marks. We strip everything that isn't a word char or whitespace,
    lowercase tokens, and drop any that collide with FTS5's reserved
    operators (so a user typing 'foo AND bar' isn't required to literally
    have 'and' in the document). What is left is bare words only - every
    operator in the final expression is one this module put there.
    """
    cleaned = re.sub(r"[^\w\s]", " ", q, flags=re.UNICODE)
    return [t.lower() for t in cleaned.split() if t and t.lower() not in _FTS_RESERVED]


def _sanitize_fts_query(q: str, any_term: bool = False) -> str:
    """A safe FTS5 MATCH expression: the tokens with prefix matching, ANDed
    together (FTS5's implicit operator) or, with any_term, ORed."""
    return (" OR " if any_term else " ").join(f"{t}*" for t in _fts_tokens(q))


_SEARCH_SQL = """
    SELECT a.id, a.filename, a.created_at, a.duration_s, a.speaker_count,
           CASE WHEN a.summary IS NOT NULL AND a.summary != '' THEN 1 ELSE 0 END AS has_summary,
           snippet(archive_fts, 2, '<mark>', '</mark>', '…', 10) AS snippet
    FROM archive_fts
    JOIN archive a ON a.id = archive_fts.id
    WHERE archive_fts MATCH ?
    ORDER BY rank
    LIMIT ?
"""


async def search_archive(q: str, limit: int = 50) -> list[dict]:
    """Full-text search, best match first.

    Every term must match (AND) on the first attempt. If that finds nothing
    and there are several terms, one mistyped or absent word should not hide
    everything, so the query is retried with OR: entries matching any term,
    still ordered by FTS5's bm25 rank, which favours entries matching more
    of the terms. Each row says which attempt produced it in "match" ("all"
    or "any").
    """
    tokens = _fts_tokens(q)
    if not tokens:
        return []
    async with _connect() as db:
        await _configure(db)
        db.row_factory = aiosqlite.Row
        attempts = [("all", False)]
        if len(tokens) > 1:
            attempts.append(("any", True))
        for label, any_term in attempts:
            async with db.execute(
                _SEARCH_SQL, (_sanitize_fts_query(q, any_term=any_term), limit)
            ) as cur:
                rows = [dict(r) | {"match": label} for r in await cur.fetchall()]
            if rows:
                return rows
    return []
