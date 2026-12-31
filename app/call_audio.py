"""Recordings of a call made by the macOS recorder (see macos/).

They hold both sides of the conversation, what the microphone heard and what
the computer played, and so they show who the owner of this Mac is.

The recorder stores them as stereo, each side leaking into the other channel
by BLEED so that the recording is pleasant to listen to:

    left  = (microphone + BLEED * computer) / (1 + BLEED)
    right = (BLEED * microphone + computer) / (1 + BLEED)

BLEED must equal RecordingFormat.bleed in ConversationMixer.swift.

For everything else a call is an ordinary recording and goes through the
pipeline as one mono track. Filtering rumble out of the microphone and
raising it to the level of the computer's side was tried on synthetic calls
(the owner 10 to 35 dB below the others, with hiss or with rumble): it
changed the number of recognised words by at most one in 129, in either
direction, and made strong noise worse.
"""
from __future__ import annotations

import wave

import ffmpeg
import numpy as np

BLEED = 0.6

_FRAME_S = 0.05
# The computer counts as silent this far below the level of its speech. An
# echo-free pause is digital silence; notification sounds and noise are not.
_QUIET_BELOW_SPEECH_DB = 25.0
_FLOOR_DB = -70.0

# Share of a speaker's words said while the computer was silent. The owner is
# at the top of this scale and everybody on the other end at the bottom;
# anything in between is not clear enough to put a name on.
_OWNER_MIN_SHARE = 0.7
_OTHERS_MAX_SHARE = 0.3
_OWNER_MIN_SPEECH_S = 2.0


def extract_computer_side(audio_path: str, wav_path: str) -> None:
    """Write what the computer played, without the microphone, as 16 kHz mono."""
    channels = [s.get("channels") for s in ffmpeg.probe(audio_path)["streams"] if s.get("codec_type") == "audio"]
    if channels != [2]:
        raise ValueError(f"not a call recording: expected one stereo track, found {channels}")
    # The two equations above, solved for the computer.
    own, other = 1 / (1 - BLEED), -BLEED / (1 - BLEED)
    ffmpeg.input(audio_path).output(
        wav_path, ar=16000, af=f"pan=mono|c0={own:.6f}*c1{other:+.6f}*c0",
    ).run(quiet=True, overwrite_output=True)


def _frame_levels(wav_path: str) -> np.ndarray:
    """RMS level in dB for every _FRAME_S of a mono 16-bit WAV."""
    with wave.open(wav_path) as w:
        frame = int(w.getframerate() * _FRAME_S)
        levels = []
        while data := w.readframes(frame * 1200):   # a minute at a time
            samples = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768
            whole = samples[: len(samples) // frame * frame].reshape(-1, frame)
            levels.append(20 * np.log10(np.sqrt((whole ** 2).mean(axis=1)) + 1e-9))
    return np.concatenate(levels) if levels else np.empty(0)


def find_owner(segments: list[dict], computer_wav: str) -> str | None:
    """The speaker who is the owner of this Mac, if that is beyond doubt.

    The owner is the one who talks while the computer is silent. Judged by
    the computer's side alone, because the microphone is no proof: without
    headphones it hears the others from the loudspeaker as well.

    None when nobody is on the other end, or when several people share the
    microphone.
    """
    levels = _frame_levels(computer_wav)
    audible = levels[levels > _FLOOR_DB]
    if not len(audible):
        return None
    quiet_below = max(_FLOOR_DB, float(np.percentile(audible, 90)) - _QUIET_BELOW_SPEECH_DB)
    quiet = levels < quiet_below

    spoken: dict[str, float] = {}
    alone: dict[str, float] = {}
    for segment in segments:
        for word in segment.get("words", []):
            first = int(word["start"] / _FRAME_S)
            frames = quiet[first:max(first + 1, int(np.ceil(word["end"] / _FRAME_S)))]
            if not len(frames):
                continue
            speaker, seconds = segment["speaker"], word["end"] - word["start"]
            spoken[speaker] = spoken.get(speaker, 0.0) + seconds
            alone[speaker] = alone.get(speaker, 0.0) + seconds * float(frames.mean())

    shares = {s: alone[s] / total for s, total in spoken.items() if total > 0}
    owners = [s for s, share in shares.items() if share >= _OWNER_MIN_SHARE]
    others = [share for s, share in shares.items() if s not in owners]
    if len(owners) != 1 or not others or max(others) > _OTHERS_MAX_SHARE:
        return None
    return owners[0] if spoken[owners[0]] >= _OWNER_MIN_SPEECH_S else None


def owner_name(language: str | None) -> str:
    return "Ich" if language == "de" else "Me"
