import json
import logging
import mimetypes
import os
import time

import httpx

import uuid
from contextlib import aclosing, asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

from fastapi import BackgroundTasks, FastAPI, File, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from sse_starlette.sse import EventSourceResponse

from .db import (
    AUDIO_DIR, GlossaryConflict, ReplacementChanged, add_glossary_entry, apply_replacement,
    claim_upload_dir, delete_archive_entry, delete_glossary_entry, get_archive_entry,
    get_settings, glossary_occurrences, import_rescued, init_db, list_archive,
    list_glossary, list_replacements, new_upload_path, release_upload_dir,
    save_settings, save_summary, search_archive, sweep_interrupted_uploads,
    undo_replacement, update_filename, update_glossary_entry, update_speaker_names,
)
from .export import to_json, to_markdown, to_srt, to_txt
from .layout import blocks
from .glossary import GlossaryError, clean_entry
from .jobs import Job
from .pipeline import run_pipeline
from .transcribe import glossary_fit
from .security import LocalOnlyMiddleware
from .services.exceptions import ProviderAuthError, ProviderError, ProviderUnavailableError
from .services.factory import CLOUD_MODELS, get_summarizer, list_cloud_models
from .summarize import summarize

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app):
    # Uvicorn only configures its own loggers; give the app's loggers a
    # handler so pipeline/provider errors reach the terminal.
    logging.basicConfig(level=logging.INFO)
    await init_db()
    # Transcripts whose archive write failed in an earlier run were parked in
    # rescue files; bring them into the archive now.
    try:
        await import_rescued()
    except Exception:
        logger.exception("Importing rescued transcripts failed; the rescue files were left in place")
    # Uploads whose job died with an earlier run of the server (crash, kill,
    # power loss) are still in the upload folder; keep them with the failed
    # uploads. Skipped when another running instance owns that folder.
    try:
        if claim_upload_dir():
            sweep_interrupted_uploads()
        else:
            logger.warning("Another running server is using the upload folder; not sweeping it")
    except Exception:
        logger.exception("Checking for interrupted uploads failed; they were left in place")
    try:
        yield
    finally:
        release_upload_dir()


app = FastAPI(title="Transcription App", lifespan=lifespan)
# Refuse requests from other sites (DNS rebinding, cross-site POSTs).
app.add_middleware(LocalOnlyMiddleware)

# In-memory job store: job_id → Job (see app/jobs.py).
# Finished jobs are kept for a while so a reloaded page can still list them
# and fetch /result, then evicted — the transcript is already persisted in
# the archive, and /result falls back to it.
jobs: dict[str, Job] = {}
JOB_TTL_S = 3600

# Server-side cap; the UI advertises a 90-minute maximum, which fits well
# under this even at high bitrates.
MAX_UPLOAD_BYTES = 2 * 1024**3


def _purge_stale_jobs() -> None:
    now = time.monotonic()
    for job_id, job in list(jobs.items()):
        if job.finished_at is not None and now - job.finished_at > JOB_TTL_S:
            del jobs[job_id]


@app.post("/transcribe")
async def start_transcribe(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    min_speakers: Optional[int] = Query(default=None),
    max_speakers: Optional[int] = Query(default=None),
    source: Optional[Literal["call"]] = Query(default=None),
):
    """Take an audio file and transcribe it in the background.

    `source=call` comes from the macOS recorder: the file holds the two sides
    of a call in the layout described in app/call_audio.py.
    """
    _purge_stale_jobs()
    job_id = str(uuid.uuid4())

    suffix = Path(file.filename).suffix or ".audio"
    # Next to the archive, not in the system temp dir: see db.UPLOAD_DIR.
    # Owner-only, as a temp file would be - it keeps that mode in the archive.
    upload_path = new_upload_path(job_id, suffix)
    tmp = os.fdopen(os.open(upload_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb")
    received = 0
    try:
        # Stream to disk in chunks — a 90-minute recording shouldn't be
        # buffered whole in RAM.
        while chunk := await file.read(1024 * 1024):
            received += len(chunk)
            if received > MAX_UPLOAD_BYTES:
                tmp.close()
                os.unlink(upload_path)
                return JSONResponse({"error": "file too large"}, status_code=413)
            tmp.write(chunk)
        # The browser drops its own copy of a recording as soon as this
        # request succeeds, so the bytes should be on disk by then.
        tmp.flush()
        os.fsync(tmp.fileno())
    except BaseException:
        # A partial copy is of no use to anyone, and the client is told the
        # upload failed. Left behind, the next start would file it as a
        # recording that was interrupted.
        tmp.close()
        try:
            os.unlink(upload_path)
        except OSError:
            pass
        raise
    finally:
        if not tmp.closed:
            tmp.close()

    jobs[job_id] = Job(job_id, file.filename or "audio")
    background_tasks.add_task(
        run_pipeline, job_id, str(upload_path), jobs, min_speakers, max_speakers, file.filename,
        **({"is_call": True} if source == "call" else {}),
    )

    return {"job_id": job_id}


@app.get("/progress/{job_id}")
async def progress(job_id: str):
    job = jobs.get(job_id)
    if not job:
        return JSONResponse({"error": "job not found"}, status_code=404)

    async def stream():
        # Each listener gets the job's current state first and then every
        # later event up to the terminal one, so any number of tabs can
        # watch, and one that connects after the job finished is told so at
        # once. aclosing() unregisters the listener as soon as the client
        # goes away instead of whenever the generator is collected.
        async with aclosing(job.subscribe()) as events:
            async for event in events:
                yield {"data": json.dumps(event)}

    return EventSourceResponse(stream())


@app.get("/jobs")
async def list_jobs():
    """Unfinished jobs plus those that finished within JOB_TTL_S, oldest first.

    This is how a freshly loaded page finds the jobs it can no longer
    remember: follow the unfinished ones via /progress/{id}; a "done" job is
    the archive entry with the same id.
    """
    _purge_stale_jobs()
    return {"jobs": [job.snapshot() for job in jobs.values()]}


@app.get("/result/{job_id}/{fmt}")
async def get_result(job_id: str, fmt: str):
    job = jobs.get(job_id)
    # A finished job is archived under its job id. That is also where its
    # summary is, and all there is once the job was evicted after JOB_TTL_S or
    # the server was restarted.
    try:
        entry = await get_archive_entry(job_id)
    except Exception:
        # A transcript that is still in memory may be there because the
        # archive could not take it. It must not depend on the archive now.
        if not job or job.result is None:
            raise
        logger.warning("Archive not readable, serving job %s from memory", job_id, exc_info=True)
        entry = None
    summary = entry["summary"] if entry else None
    if job and job.result is not None:
        return _format_response(job.result, fmt, summary)
    if entry:
        return _format_response(entry["segments"], fmt, summary)
    return JSONResponse({"error": "result not ready"}, status_code=404)


# ── Archive ──────────────────────────────────────────────────────────────────

@app.get("/archive")
async def archive_list():
    return await list_archive()


@app.get("/archive/search")
async def archive_search(q: str = Query(default="")):
    return await search_archive(q)


@app.get("/archive/{entry_id}")
async def archive_get(entry_id: str):
    entry = await get_archive_entry(entry_id)
    if not entry:
        return JSONResponse({"error": "not found"}, status_code=404)
    # How the page shows the turns: blocks, paragraphs, interjections in place.
    # Derived on every request and never stored (see app/layout.py), so an
    # entry archived before the layout existed is shown the same way as a
    # new one.
    entry["layout"] = blocks(entry["segments"])
    return entry


# Browser-friendly MIME types — Python's defaults (e.g. audio/mp4a-latm for .m4a)
# aren't recognized by HTML5 audio.
_AUDIO_MIME = {
    ".m4a":  "audio/mp4",
    ".mp4":  "video/mp4",
    ".mp3":  "audio/mpeg",
    ".wav":  "audio/wav",
    ".webm": "audio/webm",
    ".ogg":  "audio/ogg",
    ".aac":  "audio/aac",
    ".flac": "audio/flac",
}


@app.get("/archive/{entry_id}/audio")
async def archive_audio(entry_id: str):
    entry = await get_archive_entry(entry_id)
    if not entry:
        return JSONResponse({"error": "not found"}, status_code=404)
    ext = entry.get("audio_ext")
    if not ext:
        return JSONResponse({"error": "audio not stored"}, status_code=404)
    path = AUDIO_DIR / f"{entry_id}{ext}"
    if not path.exists():
        return JSONResponse({"error": "audio file missing"}, status_code=404)
    media_type = _AUDIO_MIME.get(ext.lower()) or mimetypes.guess_type(str(path))[0] or "application/octet-stream"
    return FileResponse(path, media_type=media_type)


@app.get("/archive/{entry_id}/download/{fmt}")
async def archive_download(entry_id: str, fmt: str):
    entry = await get_archive_entry(entry_id)
    if not entry:
        return JSONResponse({"error": "not found"}, status_code=404)
    return _format_response(entry["segments"], fmt, entry["summary"])


@app.patch("/archive/{entry_id}/rename")
async def archive_rename(entry_id: str, data: dict):
    ok = await update_filename(entry_id, data.get("filename", ""))
    if not ok:
        return JSONResponse({"error": "not found"}, status_code=404)
    return {"ok": True}


@app.patch("/archive/{entry_id}/names")
async def archive_save_names(entry_id: str, names: dict):
    ok = await update_speaker_names(entry_id, names)
    if not ok:
        return JSONResponse({"error": "not found"}, status_code=404)
    return {"ok": True}


@app.delete("/archive/{entry_id}")
async def archive_delete(entry_id: str):
    ok = await delete_archive_entry(entry_id)
    if not ok:
        return JSONResponse({"error": "not found"}, status_code=404)
    return {"ok": True}


# ── Glossary ──────────────────────────────────────────────────────────────────
# Terms the recogniser should expect, each with the wrong forms it is known to
# come out as. The terms bias new transcriptions (app/transcribe.py). A wrong
# form in an archived transcript is only ever replaced through POST
# /glossary/{id}/replace, which wants the number of matches the user was shown.

@app.get("/glossary")
async def glossary_get():
    entries = await list_glossary()
    # Which terms fit the decoder's prompt budget; the rest are stored but not
    # sent, and the manager says so.
    fit = glossary_fit([e["term"] for e in entries])
    for position, entry in enumerate(entries):
        entry["in_prompt"] = position < fit["sent"]
    return {"entries": entries, "prompt": fit}


def _glossary_conflict(term: str) -> JSONResponse:
    return JSONResponse({"error": f"“{term}” is already in the glossary."}, status_code=409)


@app.post("/glossary")
async def glossary_add(body: dict):
    try:
        term, wrong_forms = clean_entry(body)
        entry = await add_glossary_entry(term, wrong_forms)
    except GlossaryError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    except GlossaryConflict:
        return _glossary_conflict(term)
    return JSONResponse(entry, status_code=201)


@app.put("/glossary/{glossary_id}")
async def glossary_update(glossary_id: int, body: dict):
    try:
        term, wrong_forms = clean_entry(body)
        entry = await update_glossary_entry(glossary_id, term, wrong_forms)
    except GlossaryError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    except GlossaryConflict:
        return _glossary_conflict(term)
    if entry is None:
        return JSONResponse({"error": "not found"}, status_code=404)
    return entry


@app.delete("/glossary/{glossary_id}")
async def glossary_delete(glossary_id: int):
    if not await delete_glossary_entry(glossary_id):
        return JSONResponse({"error": "not found"}, status_code=404)
    return {"ok": True}


@app.get("/glossary/occurrences")
async def glossary_find(entry_id: Optional[str] = Query(default=None)):
    """Known wrong forms found in one transcript (entry_id) or in the archive."""
    pairs = await glossary_occurrences(entry_id)
    if pairs is None:
        return JSONResponse({"error": "not found"}, status_code=404)
    return {"pairs": pairs}


@app.get("/glossary/replacements")
async def glossary_replacements():
    return {"replacements": await list_replacements()}


async def _refresh_job_results(entry_ids: list[str]) -> None:
    # A job that finished within the last hour still holds its transcript in
    # memory, and /result serves that copy first. Keep it the archive's.
    for entry_id in entry_ids:
        job = jobs.get(entry_id)
        if job is None or job.result is None or job.status != "done":
            continue
        entry = await get_archive_entry(entry_id)
        if entry:
            job.result = entry["segments"]


@app.post("/glossary/{glossary_id}/replace")
async def glossary_replace(glossary_id: int, body: dict):
    """Replace one known wrong form by its term, in one transcript or in all.

    Body: {"form": str, "expect": int, "entry_id": str | null, "term": str}.
    `expect` is the number of matches the user was shown and confirmed. It
    is required, and if the archive holds a different number by now nothing
    is replaced (409 with the current count) - so nothing is ever changed
    that was not seen first. `term` is the term the user was shown, and what
    the page sends along for the same reason: the entry can have been edited
    in another tab since, and then what would be written into the transcripts
    is not what was confirmed (409 as well). Optional, for callers that have
    just read the entry themselves.
    """
    entry = next((e for e in await list_glossary() if e["id"] == glossary_id), None)
    if entry is None:
        return JSONResponse({"error": "not found"}, status_code=404)
    form = body.get("form")
    if form not in entry["wrong_forms"]:
        return JSONResponse({"error": "That is not a wrong form of this term."}, status_code=400)
    if body.get("term") is not None and body["term"] != entry["term"]:
        return JSONResponse(
            {"error": "The glossary entry has changed.", "term": entry["term"]}, status_code=409)
    expect = body.get("expect")
    if isinstance(expect, bool) or not isinstance(expect, int) or expect < 1:
        return JSONResponse({"error": "'expect' must be the number of matches to replace."},
                            status_code=400)
    entry_id = body.get("entry_id")
    if entry_id is not None and not isinstance(entry_id, str):
        return JSONResponse({"error": "'entry_id' must be text or null."}, status_code=400)
    try:
        result = await apply_replacement(form, entry["term"], entry_id=entry_id, expect=expect)
    except ReplacementChanged as e:
        return JSONResponse(
            {"error": "The number of matches has changed.", "count": e.count}, status_code=409)
    if result is None:
        return JSONResponse({"error": "not found"}, status_code=404)
    await _refresh_job_results([e["id"] for e in result["entries"]])
    return {**result, "wrong_form": form, "term": entry["term"]}


@app.post("/glossary/replacements/{replacement_id}/undo")
async def glossary_undo(replacement_id: int):
    result = await undo_replacement(replacement_id)
    if result is None:
        return JSONResponse({"error": "not found"}, status_code=404)
    await _refresh_job_results([e["id"] for e in result["entries"]])
    return result


# ── Helpers ───────────────────────────────────────────────────────────────────

def _format_response(segments: list, fmt: str, summary: str | dict | None = None):
    if fmt == "json":
        return JSONResponse(to_json(segments, summary))
    if fmt == "txt":
        return PlainTextResponse(to_txt(segments, summary))
    if fmt == "srt":
        return PlainTextResponse(to_srt(segments))
    if fmt == "md":
        return PlainTextResponse(to_markdown(segments, summary))
    return JSONResponse({"error": f"unknown format: {fmt}"}, status_code=400)


# ── Settings ──────────────────────────────────────────────────────────────────

@app.get("/settings")
async def api_get_settings():
    cfg = await get_settings()
    return {
        "provider":      cfg["provider"],
        "base_url":      cfg["base_url"],
        "model":         cfg["model"],
        "api_key_set":   bool(cfg["api_key"]),
        "prompt_style":  cfg.get("prompt_style", "meeting"),
        "custom_prompt": cfg.get("custom_prompt", ""),
    }


@app.post("/settings")
async def api_save_settings(body: dict):
    allowed = {"provider", "base_url", "model", "prompt_style", "custom_prompt"}
    b = {k: str(v) for k, v in body.items() if k in allowed}
    # The stored API key only changes on purpose: a non-empty "api_key"
    # replaces it, "clear_api_key": true removes it, and anything else -
    # field missing, empty, null - leaves it alone. The settings form sends
    # an empty key whenever a local provider is selected or the key field
    # was not touched, which used to delete the key from the Keychain.
    api_key = body.get("api_key")
    # Stripped: a key of nothing but spaces is "empty", not a new key.
    api_key = api_key.strip() if isinstance(api_key, str) else ""
    # Preserve fields the client omitted so partial updates don't wipe other settings.
    saved = await get_settings()
    await save_settings(
        provider=b.get("provider",      saved["provider"]),
        base_url=b.get("base_url",      saved["base_url"]),
        model=b.get("model",            saved["model"]),
        api_key=api_key,
        prompt_style=b.get("prompt_style", saved.get("prompt_style", "meeting")),
        custom_prompt=b.get("custom_prompt", saved.get("custom_prompt", "")),
        clear_api_key=body.get("clear_api_key") is True,
    )
    return {"ok": True}


@app.post("/settings/test")
async def api_test_provider(body: dict):
    saved = await get_settings()
    cfg = {
        "provider": body.get("provider") or saved["provider"],
        "base_url": body.get("base_url") or saved["base_url"],
        "model":    body.get("model") or saved["model"],
        # Use typed key if provided, otherwise fall back to saved key
        "api_key":  body.get("api_key") or saved["api_key"],
    }
    try:
        svc = get_summarizer(cfg)
        ok  = await svc.check_health()
        return {"ok": ok, "message": "Connected" if ok else "Not reachable — check URL or model name"}
    except ProviderAuthError as e:
        return {"ok": False, "message": str(e)}
    except ProviderUnavailableError as e:
        return {"ok": False, "message": str(e)}
    except Exception as e:
        return {"ok": False, "message": str(e)}


def _is_embedding_model(model_id: str) -> bool:
    """Embedding-only models can't do chat completions; filter them out of the picker."""
    lower = model_id.lower()
    return "embed" in lower or "embedding" in lower


@app.post("/models")
async def list_models(body: dict):
    provider = body.get("provider", "")
    base_url = (body.get("base_url") or "").rstrip("/")

    if provider in CLOUD_MODELS:
        api_key = body.get("api_key")
        api_key = api_key.strip() if isinstance(api_key, str) else ""
        if not api_key:
            # There is one stored key, and it belongs to the provider it was
            # saved with. Merely looking at another provider's tile must not
            # send it there.
            saved = await get_settings()
            api_key = saved["api_key"] if saved["provider"] == provider else ""
        return await list_cloud_models(provider, api_key or "")

    if provider == "lmstudio":
        url = base_url or "http://localhost:1234"
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{url}/v1/models")
                resp.raise_for_status()
                data = resp.json()
                ids = [m["id"] for m in data.get("data", []) if "id" in m]
                return {"models": [m for m in ids if not _is_embedding_model(m)]}
        except Exception as e:
            return {"models": [], "error": f"Cannot reach LM Studio at {url}: {e}"}

    if provider == "ollama":
        url = base_url or "http://localhost:11434"
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{url}/api/tags")
                resp.raise_for_status()
                data = resp.json()
                names = [m["name"] for m in data.get("models", []) if "name" in m]
                return {"models": [n for n in names if not _is_embedding_model(n)]}
        except Exception as e:
            return {"models": [], "error": f"Cannot reach Ollama at {url}: {e}"}

    return {"models": []}


# ── Summarize ─────────────────────────────────────────────────────────────────

@app.get("/summarize/{entry_id}")
async def summarize_entry(entry_id: str):
    entry = await get_archive_entry(entry_id)
    if not entry:
        return JSONResponse({"error": "not found"}, status_code=404)

    cfg = await get_settings()
    if not cfg.get("provider"):
        return JSONResponse({"error": "no_provider", "message": "No AI provider configured."}, status_code=400)

    try:
        svc = get_summarizer(cfg)
    except (ProviderAuthError, ProviderUnavailableError, ValueError) as e:
        return JSONResponse({"error": str(e)}, status_code=400)

    async def stream():
        try:
            async with aclosing(summarize(
                svc, entry, cfg.get("prompt_style") or "meeting", cfg.get("custom_prompt") or "",
            )) as events:
                async for event in events:
                    if event["type"] == "done":
                        # Saved before the page is told, so what it shows is
                        # what the archive has.
                        await save_summary(entry_id, event["summary"])
                    yield {"data": json.dumps(event)}
        except ProviderError as e:
            logger.warning("Summarization failed for %s via %s: %s", entry_id, e.provider, e)
            yield {"data": json.dumps({"type": "error", "message": str(e)})}
        except Exception as e:
            logger.exception("Unexpected error summarizing %s", entry_id)
            yield {"data": json.dumps({"type": "error", "message": f"Unexpected error: {e}"})}

    return EventSourceResponse(stream())


@app.get("/summary/{entry_id}")
async def get_entry_summary(entry_id: str):
    """{"summary": null | text | the structure described in app/summary.py}"""
    entry = await get_archive_entry(entry_id)
    if not entry:
        return JSONResponse({"error": "not found"}, status_code=404)
    return {"summary": entry.get("summary")}


# Static files last so they don't shadow the API routes.
# Resolve relative to this file so uvicorn works no matter where it's launched from.
_STATIC_DIR = Path(__file__).parent / "static"


class _PageFiles(StaticFiles):
    """The page's files, revalidated on every load.

    Without the header browsers decide for themselves how long to reuse a
    file, and after an update could run an old app.js with the new index.html
    and API. An unchanged file still costs only a 304.
    """

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


app.mount("/", _PageFiles(directory=_STATIC_DIR, html=True), name="static")
