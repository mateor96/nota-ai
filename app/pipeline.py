import asyncio
import logging
import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import ffmpeg

from .transcribe import transcribe
from .diarize import diarize
from .vad import detect_speech
from .merge import merge
from . import call_audio, db
from .db import AUDIO_DIR, save_transcription

logger = logging.getLogger(__name__)

_executor = ThreadPoolExecutor(max_workers=4)

# 16 kHz mono s16 == 32000 bytes/s. On a sub-minute clip a pyannote model load
# can cost more than the whole decode, and the damage VAD guards against is
# bounded by the file: a loop cannot overwrite minutes of content there. Both
# layers WOULD work below this threshold (a 59 s file can carry 30 s of dead
# air and a 20 s run), so this is a wall-clock trade, not a capability limit —
# raise or lower it on that basis.
_MIN_VAD_SECONDS = 60.0
_VAD_BYTES_PER_SECOND = 16000 * 2


# ── Level for Whisper: one constant gain ─────────────────────────────────────
# Quiet recordings (a call captured at a low input level) decode worse, so the
# Whisper input is brought toward a common loudness. This used to be ffmpeg's
# single-pass `loudnorm`, which on real recordings always ran in its dynamic
# mode (19 of 19 files): a gain that changes over time and lifts the quiet
# parts most. Measured on one recording it raised silence by 26.5 dB and
# speech by 3.6 dB, so the noise floor came up to meet the speech; on a very
# quiet recording 24 to 48 windows then failed Whisper's checks and went
# through temperature fallback, against 1 to 3 with a constant gain. It was
# also by far the slowest part of audio preparation (13-47 s per recording
# where the three steps below take 1-4 s).
#
# Instead: measure the file's integrated loudness (EBU R128) once, apply ONE
# gain to the whole file, and limit the peaks that gain pushes over full scale.
# Silence stays as far below speech as it was recorded.
#
# The gain is whatever takes the measured loudness to the target. R128 gates
# out the quiet parts of a file, so a recording that is mostly quiet with a few
# loud passages is levelled by its loud passages.
_TARGET_LUFS = -16.0
# Never amplify by more than this. The recordings the gain was measured on
# needed between 2 and 26 dB; a file that would need more than 30 holds little
# besides noise, and amplifying that only gives Whisper noise to caption.
_MAX_GAIN_DB = 30.0
# ebur128 reports -70 LUFS when nothing got past its absolute gate: digital
# silence, or a file shorter than one 400 ms measuring block.
_SILENT_LUFS = -70.0
# limit=0.84 is -1.5 dBFS. level=false: without it alimiter re-normalizes the
# output and the gain would no longer be the one chosen here. The limiter looks
# 1 ms ahead and delays the audio by as much (15 samples at 16 kHz, measured),
# far below the 20 ms resolution of Whisper's timestamps.
_LIMITER = "alimiter=limit=0.84:level=false:attack=1:release=50"
_LUFS_READING = re.compile(r"\bI:\s*(-?\d+(?:\.\d+)?)\s*LUFS")


def _integrated_loudness(wav_path: str) -> float | None:
    """EBU R128 integrated loudness in LUFS, or None when there is nothing to measure.

    Run on the already-decoded 16 kHz mono WAV this takes about a second per
    hour of audio. framelog=verbose keeps ffmpeg from printing a line for every
    100 ms block; only the closing summary is read.
    """
    out = ffmpeg.input(wav_path).output(
        os.devnull, format="null", af="ebur128=framelog=verbose"
    ).run(quiet=True, overwrite_output=True)
    stderr = out[1] if out else b""
    readings = _LUFS_READING.findall(stderr.decode("utf-8", "replace"))
    if not readings:
        return None
    loudness = float(readings[-1])         # the summary comes last
    return loudness if loudness > _SILENT_LUFS else None


def _gain_db(loudness: float | None) -> float:
    """The constant gain that takes `loudness` toward the target, in dB."""
    if loudness is None:
        return 0.0
    return max(-_MAX_GAIN_DB, min(_MAX_GAIN_DB, _TARGET_LUFS - loudness))


def _prepare_audio(audio_path: str, wav_path: str, diar_wav_path: str) -> None:
    """Decode the upload to 16 kHz mono twice: as recorded, and levelled for Whisper.

    The levelled copy is made FROM the as-recorded one, so the two hold the
    same samples at different volume and share one time axis for merge.

    Only the first conversion can fail the job (the upload is not audio).
    Levelling is an improvement, not a requirement: if the loudness cannot be
    measured or the gain cannot be applied, Whisper gets the audio as recorded.
    """
    ffmpeg.input(audio_path).output(
        diar_wav_path, ar=16000, ac=1
    ).run(quiet=True, overwrite_output=True)
    try:
        gain = round(_gain_db(_integrated_loudness(diar_wav_path)), 1)
        if gain:
            ffmpeg.input(diar_wav_path).output(
                wav_path, ar=16000, ac=1, af=f"volume={gain}dB,{_LIMITER}"
            ).run(quiet=True, overwrite_output=True)
            return
    except Exception:
        logger.warning("Could not level %s - transcribing it as recorded",
                       audio_path, exc_info=True)
    shutil.copyfile(diar_wav_path, wav_path)


def _speech_regions(wav_path: str) -> list[tuple[float, float]] | None:
    """VAD regions for the recording, or None. Never fails a job."""
    try:
        if os.path.getsize(wav_path) < _MIN_VAD_SECONDS * _VAD_BYTES_PER_SECOND:
            return None
        return detect_speech(wav_path)
    except Exception:
        logger.warning("VAD failed for %s - decoding the whole file",
                       wav_path, exc_info=True)
        return None


async def _glossary_terms() -> list[str]:
    """The glossary's terms in the order they were added. Never fails a job:
    a transcript without the bias is still a transcript."""
    try:
        return [entry["term"] for entry in await db.list_glossary()]
    except Exception:
        logger.warning("Could not read the glossary - transcribing without it", exc_info=True)
        return []


def _name_owner(segments: list, audio_path: str, computer_wav: str, language: str | None) -> dict[str, str]:
    """{speaker: name} for the owner of this Mac in a call, or {}. Never fails a job."""
    try:
        call_audio.extract_computer_side(audio_path, computer_wav)
        speaker = call_audio.find_owner(segments, computer_wav)
        return {speaker: call_audio.owner_name(language)} if speaker else {}
    except Exception:
        logger.warning("Could not look for the owner's voice in %s", audio_path, exc_info=True)
        return {}


async def run_pipeline(
    job_id: str,
    audio_path: str,
    jobs: dict,
    min_speakers: int | None,
    max_speakers: int | None,
    filename: str = "audio",
    is_call: bool = False,
) -> None:
    """Transcribe one upload. `is_call`: it was made by the macOS recorder and
    holds the two sides of a call (see app/call_audio.py)."""
    job = jobs[job_id]
    loop = asyncio.get_running_loop()

    async def emit(event: dict) -> None:
        # Job.publish is thread-safe, so code running in the executor can
        # report progress by calling job.publish(...) directly.
        job.publish(event)

    # Both intermediates sit next to the upload as <upload>.….wav. That naming
    # is what db.sweep_interrupted_uploads() recognises scratch files by when
    # it cleans up after a run that was killed; keep it if more are added.
    wav_path = audio_path + ".wav"            # levelled — for Whisper
    diar_wav_path = audio_path + ".diar.wav"  # as recorded — for VAD and diarization
    computer_wav = audio_path + ".computer.wav"   # the other end of a call

    # What exists so far, so the failure path below can account for the
    # transcript and the original audio whichever step broke.
    segments: list | None = None
    audio_ext: str | None = None   # set once the audio sits in AUDIO_DIR
    language: str | None = None    # what Whisper detected

    try:
        # Two 16 kHz mono WAVs. Whisper gets a levelled copy: quiet recordings
        # sit near the noise floor, where it mishears and hallucinates filler,
        # so the file is brought toward a common loudness with one constant
        # gain (see _prepare_audio).
        #
        # Diarization gets the audio as recorded. That is the input its
        # speaker labels were measured on; with loudnorm-processed audio a
        # very quiet recording of two people came out as four clusters. Whether
        # the constant-gain copy would do as well has not been measured.
        await emit({"stage": "normalizing", "pct": 5, "message": "Normalizing audio..."})

        await loop.run_in_executor(
            _executor, _prepare_audio, audio_path, wav_path, diar_wav_path)

        # VAD also reads the audio as recorded, not the levelled copy. Measured
        # on five recordings: on four the two inputs agree on where speech
        # starts and ends and differ by a few percent in between. On the
        # fifth, a very quiet one, the gain (+19 dB) lifts noise in the silent
        # stretches far enough for pyannote to report scattered "speech"
        # there. The decode was then no longer bounded at the real speech,
        # walked into a 21-minute silent tail and filled it with "Vielen
        # Dank." (128 words over silence instead of 48, and a decode that
        # took half as long again). Both WAVs share a sample count and one
        # time axis, so the regions apply to either.
        await emit({"stage": "processing", "pct": 8, "message": "Detecting speech..."})

        # Diarization is scheduled FIRST so it overlaps the VAD pass and the
        # decode. Peak concurrent executor tasks per job stays at 2.
        diarize_future = loop.run_in_executor(
            _executor, diarize, diar_wav_path, min_speakers, max_speakers)
        regions = await loop.run_in_executor(_executor, _speech_regions, diar_wav_path)

        await emit({"stage": "processing", "pct": 10, "message": "Transcribing..."})

        # The decode is by far the longest step, so the bar follows it from 10%
        # to 80%. transcribe() calls this from its worker thread; Job.publish
        # is thread-safe. Only whole percents are published, and never a lower
        # one than before.
        decode_pct = 10

        def _on_decode_progress(fraction: float) -> None:
            nonlocal decode_pct
            pct = 10 + int(70 * max(0.0, min(1.0, fraction)))
            if pct > decode_pct:
                decode_pct = pct
                job.publish({"stage": "processing", "pct": pct, "message": "Transcribing..."})

        # The owner's glossary goes to the decoder as context (see
        # transcribe._decode_with_glossary). The argument is only passed when
        # there are terms, so with an empty glossary the call - and with it
        # the decode - is the one it was before there was a glossary.
        decode_options = {}
        terms = await _glossary_terms()
        if terms:
            decode_options["glossary"] = terms

        transcribe_future = loop.run_in_executor(
            _executor, partial(transcribe, wav_path, speech_regions=regions,
                               progress=_on_decode_progress, **decode_options))

        whisper_result = await transcribe_future
        language = whisper_result.get("language")
        await emit({"stage": "processing", "pct": 80, "message": "Identifying speakers..."})
        diarization = await diarize_future

        # merge gets both forms of the diarization: the one where every instant
        # has one speaker, to give each word its speaker, and the one that
        # keeps overlapping speech, to tell a word spoken under someone else's
        # "mhm" from a word that was the other person's (see app/merge.py).
        await emit({"stage": "merging", "pct": 90, "message": "Merging transcription and speakers..."})
        segments = await loop.run_in_executor(
            _executor, merge, whisper_result, diarization.turns, diarization.overlap_turns)

        # From here on a transcript exists. /result can serve it from memory
        # even if nothing below manages to store it.
        job.result = segments

        # Passed on only when there is a name, like the glossary above.
        archive_options = {}
        if is_call:
            names = await loop.run_in_executor(
                _executor, _name_owner, segments, audio_path, computer_wav, language)
            if names:
                archive_options["speaker_names"] = names

        # Persist the original audio alongside the transcript so click-to-seek
        # works on archived entries. The move comes BEFORE the archive write so
        # the row only ever names audio that is really there: if the move
        # fails, the entry is recorded without audio.
        ext = Path(filename).suffix or Path(audio_path).suffix or ".audio"
        try:
            AUDIO_DIR.mkdir(parents=True, exist_ok=True)
            shutil.move(audio_path, AUDIO_DIR / f"{job_id}{ext}")
            audio_ext = ext
        except (OSError, ValueError):   # ValueError: a NUL in the client's filename
            logger.warning("Could not move the audio of job %s into the archive", job_id, exc_info=True)

        await save_transcription(job_id, filename, segments, audio_ext, language=language, **archive_options)

    except BaseException as exc:
        # BaseException, not Exception: a cancelled task (server shutting down
        # mid-job) must leave the recording and any finished transcript behind
        # just like an ordinary failure does.
        interrupted = not isinstance(exc, Exception)
        if interrupted:
            logger.warning("Pipeline interrupted for job %s (%s)", job_id, filename)
        else:
            logger.exception("Pipeline failed for job %s (%s)", job_id, filename)
        reason = "Transcription was interrupted" if interrupted else (str(exc) or type(exc).__name__)
        try:
            event = _salvage(job_id, audio_path, filename, segments, audio_ext, reason, language)
        except Exception:
            # Whatever went wrong in there, the job must still reach a
            # terminal state or its listeners would wait forever.
            logger.exception("Could not salvage job %s", job_id)
            event = {"stage": "error", "message": reason}
        job.publish(event)
        if interrupted:
            raise

    else:
        done = {"stage": "done", "pct": 100, "message": "Done!"}
        if audio_ext is None:
            # Transcript archived, audio not. The upload must still not be
            # thrown away - it may be the only copy of the recording.
            try:
                kept = db.keep_failed_audio(audio_path, job_id, filename)
            except Exception:
                logger.exception("Could not keep the audio of job %s", job_id)
                kept = None
            if kept:
                done["warning"] = f"The audio could not be stored in the archive. It was kept at {kept}."
                done["audio_kept_at"] = str(kept)
        await emit(done)

    finally:
        # WAVs are always temporary.
        for tmp_wav in (wav_path, diar_wav_path, computer_wav):
            try:
                os.unlink(tmp_wav)
            except OSError:
                pass


def _salvage(
    job_id: str,
    audio_path: str,
    filename: str,
    segments: list | None,
    audio_ext: str | None,
    reason: str,
    language: str | None = None,
) -> dict:
    """Put a failed job's material somewhere safe and build its error event.

    Never deletes anything. The invariant: when this returns, the original
    audio still exists, and a finished transcript is either in a rescue file
    (imported into the archive on the next start) or, if even that could not
    be written, still in job.result for /result to serve.
    """
    reason = reason.rstrip(".")
    event: dict = {"stage": "error"}

    if segments is None:
        # Failed before there was a transcript: the recording is all there is.
        kept = db.keep_failed_audio(audio_path, job_id, filename)
        event["message"] = f"{reason}." + (f" The original audio was kept at {kept}." if kept else "")
        if kept:
            event["audio_kept_at"] = str(kept)
        return event

    # The transcript is finished but did not reach the archive.
    try:
        rescue = db.write_rescue_file(job_id, filename, segments, audio_ext, error=reason, language=language)
    except Exception:
        logger.exception("Could not write a rescue file for job %s", job_id)
        rescue = None

    if rescue is not None:
        event["rescue_file"] = str(rescue)
        message = (
            f"The transcript is finished but could not be saved to the archive ({reason}). "
            f"Nothing is lost: it was written to {rescue} and will be imported on the next start."
        )
        if audio_ext is None:
            # The upload never made it into AUDIO_DIR either; the rescue file
            # says "no audio", so keep the recording with the failed uploads.
            kept = db.keep_failed_audio(audio_path, job_id, filename)
        else:
            # The audio already sits in AUDIO_DIR under this job id - exactly
            # where the imported entry will look for it. Leave it there.
            kept = None
    else:
        # No rescue file means no archive entry will ever claim the audio in
        # AUDIO_DIR. Move it out so it is not orphaned among archived audio.
        src = AUDIO_DIR / f"{job_id}{audio_ext}" if audio_ext else audio_path
        kept = db.keep_failed_audio(src, job_id, filename)
        message = (
            f"The transcript is finished but could not be saved to the archive ({reason}), "
            "and no rescue file could be written. It is only held in memory now: "
            "download it before stopping the server."
        )

    if kept:
        event["audio_kept_at"] = str(kept)
        message += f" The original audio was kept at {kept}."
    event["message"] = message
    return event
