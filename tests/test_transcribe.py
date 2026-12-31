"""Tests for app.transcribe: the per-segment confidence filter, the VAD-derived
decode span (Layer 1), the silence-seeded repetition-loop repair (Layer 2), the
coverage guard (Layer 3), seeded sampling, decode progress and the glossary in
the decoder prompt. The model call itself (whole-file continuous decode) is
exercised end-to-end, not here — every test below is pure, stubs
`mlx_whisper.transcribe`, or runs the library with a tiny untrained model, so
nothing loads real weights."""
from __future__ import annotations

import threading

import mlx.core as mx
import numpy as np
import pytest
import tqdm as real_tqdm

from app import transcribe as transcribe_module
from app.language import Stretch
from app.transcribe import (
    _COVER_MAX_REDECODES,
    _MAX_REPAIRS,
    _Progress,
    _Starved,
    _clip_timestamps,
    _detect_language,
    _fill_starved_spans,
    _fitted,
    _frames_reported_to,
    _insert,
    _keep_segment,
    _key,
    _looks_looped,
    _repair_repetition_loops,
    _repetition_run,
    _resume_after_silence,
    _starved_spans,
)

# A sentence long enough to fail the _REPEAT_MAX_CHARS (60) gate, i.e. normal
# speech that can never be mistaken for a stock-phrase loop.
_LONG = "Guten Tag und herzlich willkommen zu diesem Gespraech heute Morgen hier."


def _seg(text, start, end, **kw):
    return {"text": text, "start": start, "end": end,
            "no_speech_prob": 0.0, "compression_ratio": 1.0, "words": [], **kw}


def _loop(text, n, start, step):
    """n consecutive segments of `text`, `step` seconds each, from `start`."""
    return [_seg(text, start + i * step, start + (i + 1) * step) for i in range(n)]


@pytest.fixture(autouse=True)
def one_language(monkeypatch):
    """app/language.py finds nothing, and the language comes from the probe.
    Tests about changing languages say what is spoken with `languages`."""
    monkeypatch.setattr(transcribe_module.spoken_language, "spoken", lambda *args: [])


# ── _keep_segment (pre-existing) ─────────────────────────────────────────────

def test_keep_segment_drops_silence():
    assert not _keep_segment({"text": "hallo", "no_speech_prob": 0.9})


def test_keep_segment_drops_repetitive():
    assert not _keep_segment({"text": "x" * 80, "compression_ratio": 3.0})


def test_keep_segment_drops_empty_text():
    assert not _keep_segment({"text": "   ", "no_speech_prob": 0.0})


def test_keep_segment_keeps_normal_speech():
    assert _keep_segment({"text": "hallo welt", "no_speech_prob": 0.1, "compression_ratio": 1.4})


def test_keep_segment_drops_the_decoders_last_resort():
    """A window that failed Whisper's checks at every temperature comes back
    anyway, at temperature 1.0, as varied nonsense the compression test does
    not catch. Its log-probability is under Whisper's own threshold."""
    ordinary = {"text": "hallo welt", "no_speech_prob": 0.1, "compression_ratio": 1.4}
    assert _keep_segment({**ordinary, "avg_logprob": -0.2})
    assert _keep_segment({**ordinary, "avg_logprob": -1.0})      # the threshold itself passed
    assert not _keep_segment({**ordinary, "avg_logprob": -1.01, "temperature": 1.0})
    assert not _keep_segment({**ordinary, "avg_logprob": -4.0, "temperature": 1.0})
    # NaN: Whisper skipped its own checks; such windows were ordinary text.
    assert _keep_segment({**ordinary, "avg_logprob": float("nan")})


# ── A1. _clip_timestamps — Layer 1's judgement ───────────────────────────────

def test_clip_none_without_regions():
    assert _clip_timestamps(None, 1650.0) is None
    assert _clip_timestamps([], 1650.0) is None


def test_clip_trims_the_silent_intro():
    """The real case: 3 min of dead air at the head, speech to the end."""
    assert _clip_timestamps([(181.0, 400.0), (410.0, 1640.0)], 1650.0) == [180.0, 1650.0]


def test_clip_trims_both_ends():
    assert _clip_timestamps([(200.0, 500.0)], 1650.0) == [199.0, 501.0]


def test_clip_head_only():
    assert _clip_timestamps([(200.0, 1640.0)], 1650.0) == [199.0, 1650.0]


def test_clip_ignores_short_lead():
    """A 3 s lead is under _MIN_TRIM_S, so the head is left alone; the 50 s
    tail still is trimmed."""
    assert _clip_timestamps([(3.0, 1600.0)], 1650.0) == [0.0, 1601.0]


def test_clip_no_trim_at_either_end():
    assert _clip_timestamps([(5.0, 1645.0)], 1650.0) is None


def test_clip_rejects_tiny_span():
    """A door slam is not a recording — distrust VAD and decode everything."""
    assert _clip_timestamps([(800.0, 802.0)], 1650.0) is None


def test_clip_rejects_start_past_eof():
    """Pins the silent-empty-result trap shut: a clip start beyond
    content_frames makes `while seek < seek_clip_end` never run, and
    mlx_whisper returns text='' / segments=[] with no exception."""
    assert _clip_timestamps([(1700.0, 1800.0)], 1650.0) is None


def test_clip_rejects_zero_duration():
    assert _clip_timestamps([(1.0, 2.0)], 0.0) is None


def test_clip_rejects_an_implausibly_small_share_of_the_file():
    """VAD under-detection (music, a degraded phone leg) can return one
    plausible-looking short region. Clipping to it would silently throw away 27
    minutes of speech, so the clip is refused and the whole file is decoded."""
    assert _clip_timestamps([(100.0, 104.0)], 1650.0) is None
    assert _clip_timestamps([(600.0, 640.0)], 1650.0) is None
    # ...but a span that is a real share of the recording still clips.
    assert _clip_timestamps([(200.0, 500.0)], 1650.0) == [199.0, 501.0]


# ── A2. _key ─────────────────────────────────────────────────────────────────

def test_key_normalizes_punctuation_case_and_space():
    assert _key(_seg("Vielen Dank.", 0, 1)) == "vielen dank"
    assert _key(_seg("  vielen   DANK! ", 0, 1)) == "vielen dank"


def test_key_of_empty_text_is_empty():
    assert _key(_seg("   ", 0, 1)) == ""
    assert _key({}) == ""


# ── A3. _repetition_run — Layer 2's detector ─────────────────────────────────

def test_run_fires_on_the_real_loop():
    segs = _loop("Vielen Dank.", 8, 181.0, 30.0)
    assert _repetition_run(segs) == (0, 8)


def test_run_fires_on_an_ab_cycle():
    segs = [_seg("Vielen Dank." if i % 2 == 0 else "Danke.", i * 5.0, (i + 1) * 5.0)
            for i in range(8)]
    assert _repetition_run(segs) == (0, 8)


def test_run_ignores_three_repeats():
    assert _repetition_run(_loop("Vielen Dank.", 3, 181.0, 30.0)) is None


def test_run_ignores_a_short_span():
    assert _repetition_run(_loop("Vielen Dank.", 8, 0.0, 0.75)) is None


def test_run_ignores_normal_speech():
    segs = [_seg(f"Das ist Satz Nummer {i} in diesem Gespraech.", i * 5.0, (i + 1) * 5.0)
            for i in range(8)]
    assert _repetition_run(segs) is None


def test_run_ignores_long_repeated_sentences():
    """A repeated 90-char sentence is over _REPEAT_MAX_CHARS — loops are short
    stock phrases, and a long recurring sentence is far likelier to be real."""
    long_text = "Und das ist genau der Punkt, an dem wir heute gemeinsam ansetzen wollen, meine Damen."
    assert len(long_text) > 60
    assert _repetition_run(_loop(long_text, 8, 0.0, 30.0)) is None


def test_run_finds_a_loop_after_clean_speech():
    segs = [_seg(f"{_LONG} {i}", i * 10.0, (i + 1) * 10.0) for i in range(3)]
    segs += _loop("Vielen Dank.", 8, 30.0, 30.0)
    assert _repetition_run(segs) == (3, 11)


def test_run_skips_declined_starts():
    """Declining the run's first segment skips its same-text neighbours too —
    otherwise the identical loop comes straight back one segment later."""
    segs = _loop("Vielen Dank.", 8, 181.0, 30.0)
    assert _repetition_run(segs, frozenset({181.0})) is None


def test_run_returns_the_longest_of_two():
    segs = _loop("Ja.", 6, 0.0, 5.0)
    segs.append(_seg(_LONG, 30.0, 40.0))
    segs += _loop("Vielen Dank.", 10, 40.0, 5.0)
    assert _repetition_run(segs) == (7, 17)


# ── A4. _resume_after_silence — Layer 2's guard + locator ────────────────────

def test_resume_finds_speech_after_dead_air():
    assert _resume_after_silence([(181.0, 400.0)], 0.0, 350.0) == 181.0


def test_resume_none_when_run_sits_on_speech():
    """A chant or a repeated PA announcement: the audio genuinely repeats."""
    assert _resume_after_silence([(0.0, 400.0)], 100.0, 300.0) is None


def test_resume_none_for_a_short_gap():
    assert _resume_after_silence([(0.0, 100.0), (104.0, 400.0)], 100.0, 300.0) is None


def test_resume_none_when_a_region_covers_the_whole_run():
    assert _resume_after_silence([(170.0, 400.0)], 175.0, 300.0) is None


def test_resume_looks_past_a_blip_at_the_head_of_the_run():
    """One 0.5 s VAD false positive inside the boosted-noise intro must not be
    read as "the run sits on speech" — the widest silence is what locates the
    real resumption."""
    assert _resume_after_silence(
        [(100.0, 100.5), (181.0, 1640.0)], 99.0, 377.0) == 181.0


def test_resume_looks_past_a_real_utterance_at_the_head_of_the_run():
    """Record button, "Test, test.", three minutes of dead air, then the
    meeting. The loop is seeded by the dead air, not by the test words."""
    assert _resume_after_silence(
        [(5.0, 7.0), (190.0, 1600.0)], 5.0, 248.0) == 190.0


def test_resume_none_when_speech_resumes_after_the_run():
    assert _resume_after_silence([(500.0, 600.0)], 100.0, 300.0) is None


def test_resume_none_with_no_regions_after_the_start():
    assert _resume_after_silence([(0.0, 50.0)], 100.0, 300.0) is None


# ── A5. _repair_repetition_loops — stubbed model ─────────────────────────────

@pytest.fixture
def stub_model(monkeypatch):
    """Record calls to mlx_whisper.transcribe and return a scripted result."""
    calls: list[dict] = []
    state: dict = {"result": {"segments": []}, "audios": []}

    def stub(audio, **kwargs):
        calls.append(kwargs)
        state["audios"].append(audio)
        result = state["result"]
        return result(len(calls)) if callable(result) else result

    monkeypatch.setattr(transcribe_module.mlx_whisper, "transcribe", stub)
    return calls, state


# clean_a (long, never part of a run) + a "Vielen Dank." loop 30-270 s + clean_b
_LOOP_PASS1 = ([_seg(_LONG, 0.0, 6.0)]
               + _loop("Vielen Dank.", 8, 30.0, 30.0)
               + [_seg("Und damit kommen wir langsam zum Ende dieses ausfuehrlichen Gespraechs.", 430.0, 440.0)])
_RECOVERED = [_seg("Hallo, kannst du mich gut hoeren?", 181.0, 190.0),
              _seg("Ja, ich hoere dich sehr gut, vielen Dank fuers Treffen.", 260.0, 275.0),
              _seg("Dann stelle ich mich kurz vor und beschreibe die Rolle.", 340.0, 360.0)]
_REGIONS_SEEDED = [(181.0, 1640.0)]
_DURATION = 1650.0


def _repair(segments, regions, decode_kwargs=None):
    return _repair_repetition_loops(
        np.zeros(4, dtype=np.float32), _DURATION, "model", "de",
        list(segments), regions, decode_kwargs or dict(transcribe_module._DECODE),
    )


def test_repair_splices_recovered_speech(stub_model):
    calls, state = stub_model
    state["result"] = {"segments": list(_RECOVERED)}

    out = _repair(_LOOP_PASS1, _REGIONS_SEEDED)

    assert [s["text"] for s in out] == [
        _LOOP_PASS1[0]["text"], *[s["text"] for s in _RECOVERED], _LOOP_PASS1[-1]["text"]]
    starts = [s["start"] for s in out]
    assert starts == sorted(starts)
    assert len(calls) == 1
    assert calls[0]["clip_timestamps"] == [180.0, 430.0]
    assert calls[0]["condition_on_previous_text"] is True
    assert calls[0]["word_timestamps"] is True


def test_repair_leaves_genuine_repetition_alone(stub_model):
    calls, _ = stub_model
    out = _repair(_LOOP_PASS1, [(0.0, 1640.0)])
    assert out == _LOOP_PASS1
    assert calls == []


def test_repair_never_deletes_when_redecode_is_empty(stub_model):
    calls, state = stub_model
    state["result"] = {"segments": []}
    out = _repair(_LOOP_PASS1, _REGIONS_SEEDED)
    assert out == _LOOP_PASS1
    assert len(calls) == 1


def test_repair_never_deletes_when_redecode_still_loops(stub_model):
    calls, state = stub_model
    state["result"] = {"segments": _loop("Vielen Dank.", 8, 181.0, 30.0)}
    out = _repair(_LOOP_PASS1, _REGIONS_SEEDED)
    assert out == _LOOP_PASS1
    assert len(calls) == 1


def test_repair_no_op_without_regions(stub_model):
    calls, _ = stub_model
    assert _repair(_LOOP_PASS1, None) == _LOOP_PASS1
    assert calls == []


def test_repair_no_op_without_a_loop(stub_model):
    """Clean files cost nothing: no detector hit, no model call."""
    calls, _ = stub_model
    clean = [_seg(f"{_LONG} {i}", i * 10.0, (i + 1) * 10.0) for i in range(12)]
    assert _repair(clean, _REGIONS_SEEDED) == clean
    assert calls == []


def test_repair_uses_duration_when_the_run_reaches_eof(stub_model):
    calls, state = stub_model
    state["result"] = {"segments": list(_RECOVERED)}
    _repair(_LOOP_PASS1[:-1], _REGIONS_SEEDED)
    assert len(calls) == 1
    assert calls[0]["clip_timestamps"] == [180.0, _DURATION]


def test_repair_forwards_initial_prompt(stub_model):
    calls, state = stub_model
    state["result"] = {"segments": list(_RECOVERED)}
    kwargs = dict(transcribe_module._DECODE, initial_prompt="Nota.ai, pyannote")
    _repair(_LOOP_PASS1, _REGIONS_SEEDED, kwargs)
    assert calls[0]["initial_prompt"] == "Nota.ai, pyannote"


def test_repair_is_bounded(stub_model):
    """A model that keeps looping must not spin: the repair is budgeted."""
    calls, state = stub_model
    state["result"] = lambda n: {"segments": _loop("Vielen Dank.", 8, 181.0, 30.0)}
    out = _repair(_LOOP_PASS1, _REGIONS_SEEDED)
    assert out == _LOOP_PASS1
    assert 0 < len(calls) <= _MAX_REPAIRS


def test_repair_keeps_a_real_segment_swallowed_by_the_run(stub_model):
    """_REPEAT_MAX_DISTINCT lets one short REAL utterance sit at the head of a
    run. It lies outside the re-decoded clip, so the splice must keep it rather
    than delete audio VAD itself calls speech."""
    calls, state = stub_model
    segs = ([_seg(_LONG, 80.0, 100.0), _seg("Genau.", 100.0, 105.0)]
            + _loop("Vielen Dank.", 30, 106.0, 10.0))
    regions = [(0.0, 105.0), (300.0, 1600.0)]
    state["result"] = {"segments": [_seg("Und weiter geht es mit dem eigentlichen Gespraech.", 301.0, 320.0)]}

    out = _repair(segs, regions)

    assert len(calls) == 1
    texts = [s["text"] for s in out]
    assert texts == [_LONG, "Genau.", "Und weiter geht es mit dem eigentlichen Gespraech."]
    starts = [s["start"] for s in out]
    assert starts == sorted(starts)


def test_repair_drops_the_hallucinated_head_that_vad_calls_silence(stub_model):
    """The mirror of the test above: run-head segments over dead air are NOT
    kept, or the loop would survive its own repair."""
    calls, state = stub_model
    segs = _loop("Vielen Dank.", 30, 10.0, 10.0)
    regions = [(300.0, 1600.0)]
    state["result"] = {"segments": [_seg("Und weiter geht es mit dem eigentlichen Gespraech.", 301.0, 320.0)]}

    out = _repair(segs, regions)

    assert len(calls) == 1
    assert [s["text"] for s in out] == ["Und weiter geht es mit dem eigentlichen Gespraech."]


def test_repair_survives_a_failing_redecode(stub_model):
    """A repair that explodes must not lose the usable pass-1 transcript."""
    calls, state = stub_model

    def boom(n):
        raise RuntimeError("MLX exploded")

    state["result"] = boom
    assert _repair(_LOOP_PASS1, _REGIONS_SEEDED) == _LOOP_PASS1
    assert 0 < len(calls) <= _MAX_REPAIRS


def test_repair_trims_overrun_segments(stub_model):
    """A segment at/past the clip end would break ordering at the seam."""
    calls, state = stub_model
    state["result"] = {"segments": list(_RECOVERED)
                       + [_seg("Ueberlaeufer hinter der Naht.", 430.0, 445.0)]}
    out = _repair(_LOOP_PASS1, _REGIONS_SEEDED)
    assert [s["text"] for s in out] == [
        _LOOP_PASS1[0]["text"], *[s["text"] for s in _RECOVERED], _LOOP_PASS1[-1]["text"]]
    starts = [s["start"] for s in out]
    assert starts == sorted(starts)


# ── A6. _detect_language ─────────────────────────────────────────────────────

@pytest.fixture
def probe_audio():
    """300 s of ramp audio: sample N holds the value N, so the clip a probe was
    handed reveals exactly where in the file it was taken from."""
    return np.arange(300 * 16000, dtype=np.float32)


def test_language_probe_centers_on_the_speech_span(stub_model, probe_audio):
    """On a recording that opens with dead air the file midpoint lands in
    silence; the speech-span midpoint cannot."""
    _, state = stub_model
    state["result"] = {"language": "de"}

    assert _detect_language(probe_audio, "model", [(280.0, 295.0)]) == "de"

    # speech midpoint 287.5 s, minus the 15 s half-window == 272.5 s
    assert state["audios"][0][0] == pytest.approx(272.5 * 16000)


@pytest.mark.parametrize("regions, start", [
    # The midpoint (150 s) lies in a pause: the nearest window with speech.
    ([(0.0, 100.0), (220.0, 300.0)], 70.0),
    ([(0.0, 60.0), (180.0, 300.0)], 180.0),
    # A few words at the midpoint are not enough to tell a language by.
    ([(0.0, 100.0), (149.0, 151.0), (220.0, 300.0)], 70.0),
    # Hardly any speech anywhere: the window with the most of it.
    ([(10.0, 12.0), (200.0, 206.0)], 176.0),
    # Enough speech at the midpoint: it stays, though other windows have more.
    ([(0.0, 100.0), (144.0, 156.0), (200.0, 300.0)], 135.0),
])
def test_language_probe_avoids_a_pause_at_the_midpoint(stub_model, probe_audio, regions, start):
    _, state = stub_model
    state["result"] = {"language": "de"}
    _detect_language(probe_audio, "model", regions)
    assert state["audios"][0][0] == pytest.approx(start * 16000)


def test_language_probe_falls_back_to_the_file_midpoint(stub_model, probe_audio):
    _, state = stub_model
    state["result"] = {"language": "en"}

    assert _detect_language(probe_audio, "model", None) == "en"

    # file midpoint 150 s, minus the 15 s half-window == 135 s
    assert state["audios"][0][0] == pytest.approx(135.0 * 16000)


# ── A7. transcribe() — the two integration points ────────────────────────────

@pytest.fixture
def stub_audio(monkeypatch):
    """load_audio returns a fixed-length silent buffer; `duration` follows it."""
    def _make(seconds: float):
        audio = np.zeros(int(seconds * 16000), dtype=np.float32)
        monkeypatch.setattr(transcribe_module, "load_audio", lambda path: audio)
        return audio
    return _make


def test_transcribe_installs_the_vad_clip_on_the_first_pass(stub_model, stub_audio):
    calls, state = stub_model
    stub_audio(300.0)
    state["result"] = {"segments": [_seg(_LONG, 120.0, 290.0)], "language": "de"}

    out = transcribe_module.transcribe(
        "x.wav", language="de", speech_regions=[(120.0, 290.0)])

    assert len(calls) == 1                       # no language probe, no repair, no gap
    assert calls[0]["clip_timestamps"] == [119.0, 300.0]
    assert calls[0]["condition_on_previous_text"] is True
    assert [s["text"] for s in out["segments"]] == [_LONG]


def test_transcribe_repairs_a_loop_in_the_pass_one_segments(stub_model, stub_audio):
    calls, state = stub_model
    stub_audio(300.0)
    pass1 = [_seg(_LONG, 0.0, 6.0)] + _loop("Vielen Dank.", 8, 30.0, 10.0)
    recovered = _seg("Hallo, kannst du mich gut hoeren, das ist wichtig hier.", 100.0, 290.0)
    state["result"] = lambda n: ({"segments": pass1, "language": "de"} if n == 1
                                 else {"segments": [recovered]})

    out = transcribe_module.transcribe(
        "x.wav", language="de", speech_regions=[(0.0, 6.0), (100.0, 290.0)])

    assert len(calls) == 2                       # pass 1, then the repair
    assert "clip_timestamps" not in calls[0]     # nothing worth trimming
    assert calls[1]["clip_timestamps"] == [99.0, 300.0]
    assert [s["text"] for s in out["segments"]] == [_LONG, recovered["text"]]


# ── B0. Decode parameters ────────────────────────────────────────────────────

def test_decode_params_do_not_skip_silence():
    """hallucination_silence_threshold deleted real speech (the tail of a
    window, and whole stretches through its "anomaly" jump). It must not come
    back through the shared decode parameters."""
    assert "hallucination_silence_threshold" not in transcribe_module._DECODE
    assert transcribe_module._DECODE["condition_on_previous_text"] is True
    assert transcribe_module._DECODE["word_timestamps"] is True


def test_no_decode_call_skips_silence(stub_model, stub_audio):
    """...and neither the first pass nor any re-decode may pass it."""
    calls, state = stub_model
    stub_audio(300.0)
    pass1 = [_wseg("eins zwei drei vier fuenf sechs", 0.0, 6.0)] + _loop("Vielen Dank.", 8, 30.0, 10.0)
    state["result"] = lambda n: ({"segments": pass1, "language": "de"} if n == 1
                                 else {"segments": [_wseg(_FILL, 100.0, 120.0)]})

    transcribe_module.transcribe(
        "x.wav", language="de", speech_regions=[(0.0, 6.0), (100.0, 290.0)])

    assert len(calls) >= 3                       # first pass, loop repair, coverage guard
    assert all("hallucination_silence_threshold" not in kw for kw in calls)


# ── B1. Layer 3 helpers ──────────────────────────────────────────────────────

# 12 words: enough for 10 s of speech under the guard's words-per-second floor.
_FILL = "das ist der eine Satz der beim ersten Durchgang leider gefehlt hat"


def _wseg(text, start, end, **kw):
    """A segment with evenly spaced word timings, as word_timestamps=True gives."""
    tokens = text.split()
    step = (end - start) / len(tokens)
    words = [{"word": " " + tok, "start": start + i * step, "end": start + (i + 1) * step,
              "probability": 1.0} for i, tok in enumerate(tokens)]
    return {"text": " " + text, "start": start, "end": end, "no_speech_prob": 0.0,
            "compression_ratio": 1.0, "avg_logprob": -0.2, "temperature": 0.0,
            "words": words, **kw}


def _words(segments):
    return [w["word"].strip() for seg in segments for w in seg["words"]]


def _assert_in_order(segments):
    """Segments in time order, none overlapping the next, words likewise."""
    for a, b in zip(segments, segments[1:]):
        assert a["start"] <= a["end"] <= b["start"], (a["start"], a["end"], b["start"])
    flat = [w for seg in segments for w in seg["words"]]
    for a, b in zip(flat, flat[1:]):
        assert a["end"] <= b["start"], (a, b)
    for seg in segments:
        if seg["words"]:
            assert seg["start"] <= seg["words"][0]["start"]
            assert seg["words"][-1]["end"] <= seg["end"]


def test_starved_none_when_words_cover_the_speech():
    segs = [_wseg("a b c d e f g h i j", 0.0, 10.0), _wseg("k l m n o p q r s t", 10.0, 20.0)]
    assert _starved_spans(segs, [(0.0, 20.0)], 0.0, 20.0) == []


def test_starved_finds_speech_between_two_segments():
    segs = [_wseg("a b c d e", 0.0, 10.0), _wseg("f g h i j", 40.0, 50.0)]
    spans = _starved_spans(segs, [(0.0, 50.0)], 0.0, 50.0)
    assert spans == [_Starved(10.0, 40.0, 30.0)]


def test_starved_ignores_a_hole_without_speech():
    """A pause is not a gap: no speech detected, nothing to re-decode."""
    segs = [_wseg("a b c d e", 0.0, 10.0), _wseg("f g h i j", 40.0, 50.0)]
    assert _starved_spans(segs, [(0.0, 10.0), (40.0, 50.0)], 0.0, 50.0) == []


def test_starved_ignores_short_speech():
    """Under _COVER_MIN_SPEECH_S it is laughter, a breath or timing slack."""
    segs = [_wseg("a b c d e", 0.0, 10.0), _wseg("f g h i j", 40.0, 50.0)]
    assert _starved_spans(segs, [(0.0, 10.0), (20.0, 22.9), (40.0, 50.0)], 0.0, 50.0) == []
    assert len(_starved_spans(segs, [(0.0, 10.0), (20.0, 23.1), (40.0, 50.0)], 0.0, 50.0)) == 1


def test_starved_clip_is_the_speech_not_the_whole_hole():
    """The clip is the detected speech plus a short run-up, so the re-decode
    does not walk through the dead air around it."""
    segs = [_wseg("a b c d e", 0.0, 10.0), _wseg("f g h i j", 200.0, 210.0)]
    (span,) = _starved_spans(segs, [(0.0, 10.0), (100.0, 120.0), (200.0, 210.0)], 0.0, 210.0)
    assert (span.start, span.end, span.speech) == (99.5, 120.5, 20.0)


def test_starved_clip_never_leaves_its_hole():
    """Speech runs right up to the words on both sides: the padding must not
    carry the clip over audio that already has words."""
    segs = [_wseg("a b c d e", 0.0, 10.0), _wseg("f g h i j", 20.0, 30.0)]
    (span,) = _starved_spans(segs, [(0.0, 30.0)], 0.0, 30.0)
    assert (span.start, span.end) == (10.0, 20.0)


def test_starved_bridges_pauses_inside_one_stretch():
    segs = [_wseg("a b c d e", 0.0, 10.0), _wseg("f g h i j", 60.0, 70.0)]
    regions = [(0.0, 10.0), (20.0, 22.0), (26.0, 28.0), (32.0, 34.0), (60.0, 70.0)]
    (span,) = _starved_spans(segs, regions, 0.0, 70.0)
    assert (span.start, span.end, span.speech) == (19.5, 34.5, 6.0)


def test_starved_does_not_add_up_blips_in_a_long_silence():
    """Isolated VAD blips far apart are not one stretch of speech, however
    many seconds they sum to."""
    segs = [_wseg("a b c d e", 0.0, 10.0), _wseg("f g h i j", 400.0, 410.0)]
    regions = [(0.0, 10.0), (50.0, 52.0), (120.0, 122.0), (200.0, 202.0), (300.0, 302.0),
               (400.0, 410.0)]
    assert _starved_spans(segs, regions, 0.0, 410.0) == []


def test_starved_finds_a_hole_between_the_words_of_one_segment():
    """Word timings decide, not segment bounds: one segment can span a hole."""
    seg = _wseg("a b c d e f", 0.0, 6.0)
    for w in seg["words"][3:]:
        w["start"] += 30.0
        w["end"] += 30.0
    seg["end"] = 36.0
    (span,) = _starved_spans([seg], [(0.0, 36.0)], 0.0, 36.0)
    assert (span.start, span.end) == (3.0, 33.0)


def test_starved_treats_a_segment_without_word_list_as_covered():
    segs = [_seg(_LONG, 0.0, 30.0), _seg(_LONG, 30.0, 60.0)]
    assert _starved_spans(segs, [(0.0, 60.0)], 0.0, 60.0) == []


def test_starved_sees_the_head_and_the_tail_of_the_decode_span():
    segs = [_wseg("a b c d e", 20.0, 30.0)]
    spans = _starved_spans(segs, [(5.0, 45.0)], 0.0, 50.0)
    assert [(sp.start, sp.end) for sp in spans] == [(4.5, 20.0), (30.0, 45.5)]


def test_starved_stays_inside_the_decode_span():
    """Speech VAD reports outside what the first pass decoded is not a gap in
    the transcript: Layer 1 left it out on purpose."""
    segs = [_wseg("a b c d e", 100.0, 110.0)]
    assert _starved_spans(segs, [(0.0, 50.0), (100.0, 110.0)], 100.0, 110.0) == []


def test_looks_looped():
    assert _looks_looped(_loop("Vielen Dank.", 3, 0.0, 2.0))
    assert _looks_looped([_seg("Vielen Dank.", 0, 1), _seg("Danke.", 1, 2),
                          _seg("Vielen Dank.", 2, 3), _seg("Danke.", 3, 4)])
    assert not _looks_looped([_seg("Ja.", 0, 1), _seg(_LONG, 1, 5), _seg("Ja.", 5, 6)])
    assert not _looks_looped([_wseg(_FILL, 0.0, 5.0)])


def test_fitted_holds_words_inside_the_clip():
    """A word reaching past the clip is cut back to it; one wholly outside is
    dropped. Either way nothing can overlap the transcript around the hole."""
    seg = _wseg("a b c d", 8.0, 24.0)            # words 8-12, 12-16, 16-20, 20-24
    (out,) = _fitted([seg], _Starved(10.0, 20.0, 10.0), [])
    assert [(w["word"], w["start"], w["end"]) for w in out["words"]] == [
        (" a", 10.0, 12.0), (" b", 12.0, 16.0), (" c", 16.0, 20.0)]
    assert (out["start"], out["end"], out["text"]) == (10.0, 20.0, " a b c")


def test_fitted_drops_words_that_repeat_the_neighbours():
    """Word timings are loose, so the clip can catch the word before the hole
    again, or the one after it. They must not appear twice."""
    before = _wseg("und dann kam", 0.0, 10.0)
    after = _wseg("am Ende doch", 40.0, 50.0)
    new = _wseg("dann kam " + _FILL + " am Ende", 10.0, 40.0)
    (out,) = _fitted([new], _Starved(10.0, 40.0, 30.0), [before, after])
    assert _words([out]) == _FILL.split()


def test_fitted_keeps_a_word_that_only_looks_like_a_distant_one():
    """Only the edges are compared: the same word further inside stays."""
    before = _wseg("und dann kam", 0.0, 10.0)
    new = _wseg("das kam dann spaeter noch einmal vor", 10.0, 40.0)
    (out,) = _fitted([new], _Starved(10.0, 40.0, 30.0), [before])
    assert _words([out]) == "das kam dann spaeter noch einmal vor".split()


def test_fitted_rebuilds_segment_bounds_from_the_words():
    """Whisper's segment bounds can run past the segment's words."""
    seg = _wseg("a b", 12.0, 14.0)
    seg["start"], seg["end"] = 5.0, 29.0
    (out,) = _fitted([seg], _Starved(10.0, 20.0, 10.0), [])
    assert (out["start"], out["end"]) == (12.0, 14.0)


def test_insert_between_two_segments_keeps_everything():
    a, b = _wseg("a b c", 0.0, 10.0), _wseg("d e f", 40.0, 50.0)
    new = [_wseg("x y z", 15.0, 30.0)]
    out = _insert([a, b], new, 10.0, 40.0)
    assert _words(out) == "a b c x y z d e f".split()
    _assert_in_order(out)


def test_insert_splits_a_segment_that_spans_the_hole():
    seg = _wseg("a b c d", 0.0, 4.0)
    for w in seg["words"][2:]:
        w["start"] += 30.0
        w["end"] += 30.0
    seg["end"] = 34.0
    out = _insert([seg], [_wseg("x y z", 5.0, 30.0)], 2.0, 32.0)
    assert _words(out) == "a b x y z c d".split()
    assert [s["text"] for s in out] == [" a b", " x y z", " c d"]
    _assert_in_order(out)


def test_insert_pulls_back_neighbour_bounds_that_reach_into_the_hole():
    """Without this the inserted segment would overlap its neighbours on the
    segment level even though no word does."""
    a, b = _wseg("a b c", 0.0, 10.0), _wseg("d e f", 40.0, 50.0)
    a["end"], b["start"] = 25.0, 20.0
    out = _insert([a, b], [_wseg("x y z", 12.0, 38.0)], 10.0, 40.0)
    assert (out[0]["end"], out[2]["start"]) == (10.0, 40.0)
    _assert_in_order(out)
    assert a["end"] == 25.0                       # the caller's segments are not mutated


def test_insert_at_the_very_end():
    a = _wseg("a b c", 0.0, 10.0)
    out = _insert([a], [_wseg("x y z", 12.0, 20.0)], 10.0, 30.0)
    assert _words(out) == "a b c x y z".split()


# ── B2. _fill_starved_spans — stubbed model ──────────────────────────────────

# Two spoken stretches with 10 s between them that VAD calls speech as well.
_GAP_PASS1 = [_wseg("eins zwei drei vier fuenf", 0.0, 10.0),
              _wseg("sechs sieben acht neun zehn", 20.0, 30.0)]
_GAP_REGIONS = [(0.0, 30.0)]


def _fill(segments, regions, decode_kwargs=None, lo=0.0, hi=None):
    hi = hi if hi is not None else (max(s["end"] for s in segments) if segments else 0.0)
    return _fill_starved_spans(
        np.zeros(4, dtype=np.float32), lo, hi, "model", "de",
        list(segments), regions, decode_kwargs or dict(transcribe_module._DECODE),
    )


def test_fill_inserts_the_recovered_speech(stub_model):
    calls, state = stub_model
    state["result"] = {"segments": [_wseg(_FILL, 11.0, 19.0)]}

    out = _fill(_GAP_PASS1, _GAP_REGIONS)

    assert _words(out) == ("eins zwei drei vier fuenf".split() + _FILL.split()
                           + "sechs sieben acht neun zehn".split())
    _assert_in_order(out)
    # Timestamps are the decoder's own, on the file's axis: nothing is shifted.
    assert (out[1]["start"], out[1]["end"]) == (11.0, 19.0)
    assert calls[0]["clip_timestamps"] == [10.0, 20.0]
    assert calls[0]["language"] == "de"
    assert calls[0]["word_timestamps"] is True


def test_fill_redecodes_without_the_preceding_text(stub_model):
    """The text before the hole is what the decoder was conditioned on when it
    skipped the span; the re-decode must start without it."""
    calls, state = stub_model
    state["result"] = {"segments": [_wseg(_FILL, 11.0, 19.0)]}
    _fill(_GAP_PASS1, _GAP_REGIONS)
    assert "initial_prompt" not in calls[0]
    assert "prompt" not in calls[0]


def test_fill_keeps_a_configured_initial_prompt(stub_model):
    """A vocabulary prompt is not carried-over text; it goes to every decode,
    as it does for the loop repair."""
    calls, state = stub_model
    state["result"] = {"segments": [_wseg(_FILL, 11.0, 19.0)]}
    _fill(_GAP_PASS1, _GAP_REGIONS, dict(transcribe_module._DECODE, initial_prompt="Nota.ai"))
    assert calls[0]["initial_prompt"] == "Nota.ai"


def test_fill_is_a_no_op_without_regions(stub_model):
    calls, _ = stub_model
    assert _fill(_GAP_PASS1, None) == _GAP_PASS1
    assert _fill(_GAP_PASS1, []) == _GAP_PASS1
    assert calls == []


def test_fill_costs_nothing_on_a_complete_transcript(stub_model):
    calls, _ = stub_model
    segs = [_wseg("a b c d e f g h i j", i * 10.0, (i + 1) * 10.0) for i in range(6)]
    assert _fill(segs, [(0.0, 60.0)]) == segs
    assert calls == []


@pytest.mark.parametrize("redecode", [
    [],                                                        # nothing came back
    [_wseg("Vielen Dank.", 12.0, 14.0)],                       # a stock phrase over 10 s of speech
    [_wseg("ja genau so war es dann auch", 12.0, 14.0)],       # 7 words: still too few for 10 s
    [_wseg(_FILL, 11.0, 19.0, compression_ratio=3.0)],         # fails the segment filter
    [_wseg(_FILL, 11.0, 19.0, avg_logprob=-3.6, temperature=1.0)],   # decoder's last resort
    [_wseg("Vielen Dank.", 10.0 + 0.8 * i, 10.8 + 0.8 * i) for i in range(12)],   # a loop
], ids=["empty", "stock-phrase", "too-few-words", "filtered", "low-confidence", "loop"])
def test_fill_never_changes_the_transcript_when_the_redecode_is_not_better(stub_model, redecode):
    calls, state = stub_model
    state["result"] = {"segments": redecode}
    out = _fill(_GAP_PASS1, _GAP_REGIONS)
    assert out == _GAP_PASS1
    assert len(calls) == 1                       # tried once, then left alone


def test_fill_survives_a_failing_redecode(stub_model):
    """A usable transcript exists; failing to add to it must not fail the job."""
    calls, state = stub_model

    def boom(n):
        raise RuntimeError("MLX exploded")

    state["result"] = boom
    assert _fill(_GAP_PASS1, _GAP_REGIONS) == _GAP_PASS1
    assert len(calls) == 1


def test_fill_never_deletes_existing_words(stub_model):
    """Whatever the re-decode returns - words before the hole, after it, the
    neighbours' own words again - every word that was there is still there, in
    the same order."""
    calls, state = stub_model
    state["result"] = {"segments": [
        _wseg("fuenf " + _FILL + " sechs", 10.0, 20.0)]}

    out = _fill(_GAP_PASS1, _GAP_REGIONS)

    before = _words(_GAP_PASS1)
    after = _words(out)
    assert [w for w in after if w in before] == before
    assert after.count("fuenf") == 1 and after.count("sechs") == 1   # no echo at the edges
    assert len(after) == len(before) + len(_FILL.split())
    _assert_in_order(out)


def test_fill_takes_the_largest_loss_first(stub_model):
    calls, state = stub_model
    segs = [_wseg("a b c d e", 0.0, 10.0), _wseg("f g h i j", 20.0, 30.0),
            _wseg("k l m n o", 90.0, 100.0)]
    state["result"] = {"segments": []}
    _fill(segs, [(0.0, 100.0)])
    assert [c["clip_timestamps"] for c in calls] == [[30.0, 90.0], [10.0, 20.0]]


def test_fill_does_not_retry_a_declined_span(stub_model):
    calls, state = stub_model
    state["result"] = {"segments": []}
    _fill(_GAP_PASS1, _GAP_REGIONS)
    assert len(calls) == 1


def test_fill_picks_up_a_hole_left_inside_a_redecode(stub_model):
    """A window inside the re-decode can fail as well. What it leaves open is
    found on the next round."""
    calls, state = stub_model
    segs = [_wseg("a b c d e", 0.0, 10.0), _wseg("f g h i j", 40.0, 50.0)]
    first_text = " ".join([_FILL] * 3)                           # 36 words for 30 s
    second_text = " ".join(f"w{i}" for i in range(20))
    first = [_wseg(first_text, 10.0, 25.0)]                      # 25-40 s still empty
    second = [_wseg(second_text, 26.0, 39.0)]
    state["result"] = lambda n: {"segments": first if n == 1 else second}

    out = _fill(segs, [(0.0, 50.0)])

    assert [c["clip_timestamps"] for c in calls] == [[10.0, 40.0], [25.0, 40.0]]
    assert _words(out) == ("a b c d e".split() + first_text.split()
                           + second_text.split() + "f g h i j".split())
    _assert_in_order(out)


def test_fill_is_bounded_in_count(stub_model):
    """Many holes, a decoder that never recovers: the guard stops by itself."""
    calls, state = stub_model
    segs = [_wseg("a b c d e", i * 10.0, i * 10.0 + 5.0) for i in range(40)]
    state["result"] = {"segments": []}
    out = _fill(segs, [(0.0, 400.0)])
    assert out == segs
    assert len(calls) == _COVER_MAX_REDECODES


def test_fill_is_bounded_in_audio(stub_model):
    """The re-decodes together never cover more than the allowance: a fixed
    share of the first pass, with a floor."""
    calls, state = stub_model
    segs = [_wseg("a b c d e", 0.0, 10.0)] + [
        _wseg("f g h i j", 10.0 + i * 100.0 + 80.0, 10.0 + i * 100.0 + 100.0) for i in range(10)]
    state["result"] = {"segments": []}
    _fill(segs, [(0.0, 1010.0)])
    spent = sum(c["clip_timestamps"][1] - c["clip_timestamps"][0] for c in calls)
    allowance = max(transcribe_module._COVER_MIN_BUDGET_S,
                    transcribe_module._COVER_MAX_SHARE * 1010.0)
    assert 0 < spent <= allowance + 1e-6


def test_fill_fills_a_huge_hole_in_part(stub_model):
    """One hole larger than the whole allowance is still worked on, from its
    start, for as long as the allowance lasts."""
    calls, state = stub_model
    segs = [_wseg("a b c d e", 0.0, 10.0), _wseg("f g h i j", 990.0, 1000.0)]
    state["result"] = {"segments": [_wseg(" ".join([_FILL] * 20), 12.0, 150.0)]}
    out = _fill(segs, [(0.0, 1000.0)])
    assert calls[0]["clip_timestamps"] == [10.0, 160.0]          # 15 % of 1000 s
    assert len(calls) == 1
    assert len(_words(out)) == 10 + 240
    _assert_in_order(out)


# ── B3. transcribe() with the coverage guard ─────────────────────────────────

def test_transcribe_fills_a_window_the_first_pass_skipped(stub_model, stub_audio):
    calls, state = stub_model
    stub_audio(60.0)
    state["result"] = lambda n: ({"segments": _GAP_PASS1, "language": "de"} if n == 1
                                 else {"segments": [_wseg(_FILL, 11.0, 19.0)]})

    out = transcribe_module.transcribe("x.wav", language="de", speech_regions=_GAP_REGIONS)

    assert len(calls) == 2
    assert _words(out["segments"]) == ("eins zwei drei vier fuenf".split() + _FILL.split()
                                       + "sechs sieben acht neun zehn".split())
    assert out["language"] == "de"


def test_transcribe_redecodes_a_span_the_confidence_filter_dropped(stub_model, stub_audio):
    """The first pass returned gibberish for a window, the filter dropped it:
    the speech under it must not simply be gone."""
    calls, state = stub_model
    stub_audio(60.0)
    garbage = _wseg("la " * 40, 10.0, 20.0, compression_ratio=16.0)
    pass1 = [_GAP_PASS1[0], garbage, _GAP_PASS1[1]]
    state["result"] = lambda n: ({"segments": pass1, "language": "de"} if n == 1
                                 else {"segments": [_wseg(_FILL, 11.0, 19.0)]})

    out = transcribe_module.transcribe("x.wav", language="de", speech_regions=_GAP_REGIONS)

    assert calls[1]["clip_timestamps"] == [10.0, 20.0]
    assert "la" not in _words(out["segments"])
    assert _FILL.split()[0] in _words(out["segments"])


def test_transcribe_redecodes_a_window_the_decoder_gave_up_on(stub_model, stub_audio):
    """Last-resort nonsense in the first pass is not kept: it is dropped, and
    the speech under it is decoded again from scratch."""
    calls, state = stub_model
    stub_audio(60.0)
    nonsense = _wseg("xq zv kk pl mw rr tt yy uu ii oo pp", 10.0, 20.0,
                     avg_logprob=-4.0, temperature=1.0)
    pass1 = [_GAP_PASS1[0], nonsense, _GAP_PASS1[1]]
    state["result"] = lambda n: ({"segments": pass1, "language": "de"} if n == 1
                                 else {"segments": [_wseg(_FILL, 11.0, 19.0)]})

    out = transcribe_module.transcribe("x.wav", language="de", speech_regions=_GAP_REGIONS)

    assert calls[1]["clip_timestamps"] == [10.0, 20.0]
    assert _words(out["segments"]) == ("eins zwei drei vier fuenf".split() + _FILL.split()
                                       + "sechs sieben acht neun zehn".split())


def test_transcribe_drops_last_resort_nonsense_even_when_nothing_replaces_it(stub_model, stub_audio):
    """Over silence (no speech detected under it) there is nothing to
    re-decode, and without VAD regions there is no guard at all: the nonsense
    goes either way."""
    calls, state = stub_model
    stub_audio(60.0)
    nonsense = _wseg("xq zv kk pl mw rr tt yy uu ii oo pp", 40.0, 55.0,
                     avg_logprob=-4.0, temperature=1.0)
    state["result"] = {"segments": [*_GAP_PASS1, nonsense], "language": "de"}

    covered = transcribe_module.transcribe(
        "x.wav", language="de", speech_regions=[(0.0, 10.0), (20.0, 30.0)])
    plain = transcribe_module.transcribe("x.wav", language="de")

    assert len(calls) == 2                       # one pass each, no re-decode
    for out in (covered, plain):
        assert _words(out["segments"]) == _words(_GAP_PASS1)


def test_loop_repair_does_not_take_last_resort_nonsense(stub_model, stub_audio):
    """The re-decode of a repetition loop goes through the same filter: if all
    it brings is a window the decoder gave up on, the repair is declined."""
    calls, state = stub_model
    stub_audio(300.0)
    pass1 = [_seg(_LONG, 0.0, 6.0)] + _loop("Vielen Dank.", 8, 30.0, 10.0)
    nonsense = _seg("xq zv kk pl mw rr tt yy uu ii oo pp", 100.0, 290.0,
                    avg_logprob=-4.0, temperature=1.0)
    state["result"] = lambda n: ({"segments": pass1, "language": "de"} if n == 1
                                 else {"segments": [nonsense]})

    out = transcribe_module.transcribe(
        "x.wav", language="de", speech_regions=[(0.0, 6.0), (100.0, 290.0)])

    assert "xq" not in " ".join(s["text"] for s in out["segments"])
    assert [s["text"] for s in out["segments"][:2]] == [_LONG, "Vielen Dank."]


def test_transcribe_without_regions_is_one_pass(stub_model, stub_audio):
    calls, state = stub_model
    stub_audio(60.0)
    state["result"] = {"segments": _GAP_PASS1, "language": "de"}
    out = transcribe_module.transcribe("x.wav", language="de")
    assert len(calls) == 1
    assert out["segments"] == _GAP_PASS1


# ── C. Seeded sampling ───────────────────────────────────────────────────────

def _draws(n=6):
    """n samples from the sampler mlx_whisper's decoder would call."""
    logits = mx.zeros((1, 1000))
    return [int(transcribe_module._mw_decoding.categorical(logits, 1.0)[0]) for _ in range(n)]


@pytest.fixture
def sampling_stub(monkeypatch, stub_audio):
    """mlx_whisper.transcribe replaced by something that samples, the way a
    temperature-fallback window does."""
    seen: list[list[int]] = []

    def stub(audio, **kwargs):
        seen.append(_draws())
        return {"segments": [], "language": "de"}

    monkeypatch.setattr(transcribe_module.mlx_whisper, "transcribe", stub)
    stub_audio(10.0)
    return seen


def test_the_same_file_samples_the_same_way_every_time(sampling_stub):
    """Whatever the process-wide random state is when a job starts, a
    transcription draws the same samples."""
    mx.random.seed(1)
    transcribe_module.transcribe("x.wav", language="de")
    mx.random.seed(999)
    mx.random.uniform(shape=(5,))
    transcribe_module.transcribe("x.wav", language="de")

    assert sampling_stub[0] == sampling_stub[1]
    assert len(set(sampling_stub[0])) > 1        # it really samples, not one frozen draw


def test_sampling_does_not_depend_on_another_thread_decoding(sampling_stub, monkeypatch):
    """Two jobs at once: each has its own key chain, so both draw exactly what
    a job running alone draws."""
    transcribe_module.transcribe("x.wav", language="de")
    alone = sampling_stub[0]

    barrier = threading.Barrier(2)
    lock = threading.Lock()
    together: list[list[int]] = []

    def stub(audio, **kwargs):
        barrier.wait(timeout=5)                  # both are inside a decode now
        draws = []
        for _ in range(6):                       # interleave the draws
            draws.extend(_draws(1))
        with lock:
            together.append(draws)
        return {"segments": [], "language": "de"}

    monkeypatch.setattr(transcribe_module.mlx_whisper, "transcribe", stub)
    threads = [threading.Thread(target=transcribe_module.transcribe, args=("x.wav",),
                                kwargs={"language": "de"}) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert together == [alone, alone]


def test_sampler_is_the_librarys_own_outside_a_transcription(monkeypatch):
    """Other users of mlx_whisper are not affected."""
    called = []
    monkeypatch.setattr(transcribe_module, "_library_sampler",
                        lambda logits, temp: called.append(temp) or mx.array([7]))
    assert int(transcribe_module._mw_decoding.categorical(mx.zeros((1, 10)), 0.4)[0]) == 7
    assert called == [0.4]


def test_sampling_key_is_cleared_after_a_transcription(sampling_stub):
    transcribe_module.transcribe("x.wav", language="de")
    assert getattr(transcribe_module._sampling, "key", None) is None


def test_sampling_key_is_cleared_after_a_failed_transcription(monkeypatch, stub_audio):
    stub_audio(10.0)

    def boom(audio, **kwargs):
        raise RuntimeError("MLX exploded")

    monkeypatch.setattr(transcribe_module.mlx_whisper, "transcribe", boom)
    with pytest.raises(RuntimeError):
        transcribe_module.transcribe("x.wav", language="de")
    assert getattr(transcribe_module._sampling, "key", None) is None


# ── D. Decode progress ───────────────────────────────────────────────────────

def _library_style_decode(frames_per_window, total=None):
    """Drive mlx_whisper.transcribe's progress bar the way the library does:
    look `tqdm` up in the module's globals, open a bar, update per window."""
    module = transcribe_module._mw_module
    with module.tqdm.tqdm(total=total or sum(frames_per_window), unit="frames",
                          disable=True) as pbar:
        for frames in frames_per_window:
            pbar.update(frames)


def test_frames_reach_the_listener_only_while_watching():
    module = transcribe_module._mw_module
    assert module.tqdm is real_tqdm
    got: list[int] = []
    with _frames_reported_to(got.append):
        assert module.tqdm is not real_tqdm
        _library_style_decode([3000, 3000, 1500])
    assert got == [3000, 3000, 1500]
    assert module.tqdm is real_tqdm              # restored
    _library_style_decode([3000])                # ...and nothing arrives any more
    assert got == [3000, 3000, 1500]


def test_the_tqdm_package_itself_is_never_touched():
    """Only the name inside mlx_whisper.transcribe is swapped. Every other
    tqdm user in the process keeps the real thing."""
    original = real_tqdm.tqdm
    with _frames_reported_to(lambda n: None):
        import tqdm
        assert tqdm.tqdm is original
        assert isinstance(tqdm.tqdm(total=1, disable=True), original)


def test_frames_are_restored_after_an_exception():
    module = transcribe_module._mw_module
    with pytest.raises(RuntimeError):
        with _frames_reported_to(lambda n: None):
            raise RuntimeError("decode failed")
    assert module.tqdm is real_tqdm


def test_another_thread_does_not_feed_this_listener():
    """A second job decoding at the same time (or any other caller of
    mlx_whisper) must not move this job's bar."""
    module = transcribe_module._mw_module
    got: list[int] = []
    other: dict = {}

    def other_decode():
        bar = module.tqdm.tqdm(total=10, disable=True)
        other["bar"] = bar
        bar.update(5)

    with _frames_reported_to(got.append):
        thread = threading.Thread(target=other_decode)
        thread.start()
        thread.join(timeout=5)
        _library_style_decode([100])
    assert got == [100]
    assert isinstance(other["bar"], real_tqdm.tqdm)   # a real bar, as without the hook


def test_two_watched_decodes_keep_their_frames_apart():
    module = transcribe_module._mw_module
    start = threading.Barrier(2)
    got: dict[str, list[int]] = {"a": [], "b": []}

    def job(name, frames):
        with _frames_reported_to(got[name].append):
            start.wait(timeout=5)
            _library_style_decode(frames)

    threads = [threading.Thread(target=job, args=("a", [1, 2, 3])),
               threading.Thread(target=job, args=("b", [10, 20]))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)
    assert got == {"a": [1, 2, 3], "b": [10, 20]}
    assert module.tqdm is real_tqdm              # removed once the last one is done


def test_progress_only_grows_and_survives_a_broken_listener():
    seen: list[float] = []

    def listener(fraction):
        seen.append(fraction)
        raise ValueError("listener bug")

    report = _Progress(listener)
    report.at(0.2)
    report.at(0.1)       # lower: ignored
    report.at(0.2)       # same: ignored
    report.at(0.5)
    report.at(7.0)       # clamped
    assert seen == [0.2, 0.5, 1.0]


def test_progress_maps_decoded_frames_onto_its_stretch():
    seen: list[float] = []
    report = _Progress(seen.append)
    with report.decode(0.0, 0.5, 90.0):           # 90 s == 9000 frames
        _library_style_decode([3000, 3000, 3000])
    assert seen == pytest.approx([1 / 6, 2 / 6, 0.5])


def test_progress_without_listener_leaves_the_library_alone():
    report = _Progress(None)
    with report.decode(0.0, 1.0, 30.0):
        assert transcribe_module._mw_module.tqdm is real_tqdm


def test_transcribe_reports_the_decode_as_it_advances(monkeypatch, stub_audio):
    """The first pass moves the fraction window by window; it only reaches 1.0
    when everything, re-decodes included, is done."""
    stub_audio(300.0)

    def stub(audio, **kwargs):
        clip = kwargs.get("clip_timestamps")
        seconds = clip[1] - clip[0] if clip else 300.0
        windows = max(1, int(seconds // 30))
        _library_style_decode([int(seconds * 100 / windows)] * windows, total=30000)
        return {"segments": [_seg(_LONG, 0.0, 300.0)], "language": "de"}

    monkeypatch.setattr(transcribe_module.mlx_whisper, "transcribe", stub)
    seen: list[float] = []

    transcribe_module.transcribe("x.wav", language="de", progress=seen.append)

    assert seen == sorted(seen) and len(set(seen)) == len(seen)
    assert len(seen) >= 10                        # one step per 30 s window
    assert seen[0] == pytest.approx(0.09)         # 1 of 10 windows, of the first pass's 0.9
    assert seen[-1] == 1.0
    assert max(f for f in seen[:-1]) <= 0.9 + 1e-9


def test_transcribe_progress_follows_the_vad_clip(monkeypatch, stub_audio):
    """With the decode clipped to the speech, mlx_whisper's bar still has the
    whole file as its total. The fraction must be of the clip, or a file with a
    long silent tail would finish the first pass at a few percent."""
    stub_audio(1000.0)

    def stub(audio, **kwargs):
        _library_style_decode([3000] * 10, total=100000)      # 300 s decoded of 1000 s
        return {"segments": [_seg(_LONG, 100.0, 400.0)], "language": "de"}

    monkeypatch.setattr(transcribe_module.mlx_whisper, "transcribe", stub)
    seen: list[float] = []

    transcribe_module.transcribe("x.wav", language="de", progress=seen.append,
                                 speech_regions=[(101.0, 399.0)])

    assert seen[9] == pytest.approx(0.9, abs=0.01)


def test_transcribe_progress_includes_the_redecodes(monkeypatch, stub_audio):
    """While the coverage guard re-decodes, the fraction is past the first
    pass's share but not yet at the end."""
    stub_audio(60.0)
    during: list[float] = []
    seen: list[float] = []
    calls = []

    def stub(audio, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            _library_style_decode([3000, 3000])
            return {"segments": _GAP_PASS1, "language": "de"}
        during.append(seen[-1])
        _library_style_decode([3000])
        return {"segments": [_wseg(_FILL, 11.0, 19.0)]}

    monkeypatch.setattr(transcribe_module.mlx_whisper, "transcribe", stub)

    transcribe_module.transcribe("x.wav", language="de", speech_regions=_GAP_REGIONS,
                                 progress=seen.append)

    assert len(calls) == 2
    assert during == [0.9]                        # first pass done, guard still to run
    assert seen == sorted(seen)
    assert 0.9 < seen[-2] < 1.0                   # the re-decode itself moved it
    assert seen[-1] == 1.0


def test_transcribe_progress_includes_the_loop_repair(monkeypatch, stub_audio):
    """The re-decode of a repetition loop moves the fraction through its own
    stretch after the first pass, instead of leaving the bar parked there."""
    stub_audio(300.0)
    pass1 = [_seg(_LONG, 0.0, 6.0)] + _loop("Vielen Dank.", 8, 30.0, 10.0)
    recovered = _seg("Hallo, kannst du mich gut hoeren, das ist wichtig hier.", 100.0, 290.0)
    seen: list[float] = []
    calls = []

    def stub(audio, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            _library_style_decode([3000] * 10)
            return {"segments": pass1, "language": "de"}
        _library_style_decode([10050, 10050])     # the 201 s repair clip, in two windows
        return {"segments": [recovered]}

    monkeypatch.setattr(transcribe_module.mlx_whisper, "transcribe", stub)

    transcribe_module.transcribe("x.wav", language="de", progress=seen.append,
                                 speech_regions=[(0.0, 6.0), (100.0, 290.0)])

    assert len(calls) == 2                        # first pass and the repair
    assert seen[9] == pytest.approx(0.9)          # the first pass ends at its share
    # Each of the two possible repairs has half of the stretch from 0.90 to 0.95.
    assert seen[10:12] == pytest.approx([0.9125, 0.925])
    assert seen == sorted(seen) and seen[-1] == 1.0


# ── E. The two places where mlx_whisper is hooked ────────────────────────────
# Both hooks reach into the library. These tests fail when a library upgrade
# moves what they rely on, instead of progress and repeatability silently
# going away.

def test_library_still_draws_its_progress_bar_from_the_module_global():
    import inspect
    module = transcribe_module._mw_module
    assert module.tqdm is real_tqdm
    source = inspect.getsource(module.transcribe)
    assert "tqdm.tqdm(" in source and "pbar.update(" in source


def test_library_decoder_samples_through_the_seeded_sampler():
    """The real GreedyDecoder, at a fallback temperature: two transcriptions
    draw the same tokens, and they are real draws, not one repeated token."""
    from mlx_whisper.decoding import GreedyDecoder

    assert transcribe_module._mw_decoding.categorical is transcribe_module._seeded_sampler
    decoder = GreedyDecoder(temperature=1.0, eot=49)

    def decode() -> list[int]:
        transcribe_module._sampling.key = mx.random.key(transcribe_module._SEED)
        try:
            tokens = mx.array([[0]])
            for _ in range(8):
                tokens, _, _ = decoder.update(tokens, mx.zeros((1, 50)), mx.zeros((1,)))
            return tokens[0].tolist()
        finally:
            transcribe_module._sampling.key = None

    first = decode()
    mx.random.seed(4242)
    assert decode() == first
    assert len(set(first[1:])) > 1


# ── F. The glossary in the decoder prompt ────────────────────────────────────
# Invented terms throughout.

_TERMS = ["Zephyrine", "Quorvex Labs", "Almendro-Kit"]
_PROMPT_ROOM = 223            # n_text_ctx // 2 - 1 for every Whisper model


def _encode(text):
    return transcribe_module.get_tokenizer(True, num_languages=100).encode(text)


def test_glossary_prompt_is_the_terms_as_a_list():
    tokens, used = transcribe_module._fit_glossary(_TERMS, _encode)
    assert used == 3
    assert tokens == _encode(" Zephyrine, Quorvex Labs, Almendro-Kit.")


def test_glossary_prompt_stops_at_the_budget_and_keeps_the_order():
    terms = [f"Quorvex Zephyrine Almendro {i}" for i in range(40)]
    tokens, used = transcribe_module._fit_glossary(terms, _encode)
    assert 0 < used < 40
    assert len(tokens) <= transcribe_module._GLOSSARY_MAX_TOKENS
    assert tokens == _encode(" " + ", ".join(terms[:used]) + ".")
    # One more term would not have fitted.
    assert len(_encode(" " + ", ".join(terms[:used + 1]) + ".")) > transcribe_module._GLOSSARY_MAX_TOKENS
    # Deterministic: the same list gives the same prompt.
    assert transcribe_module._fit_glossary(terms, _encode) == (tokens, used)


def test_glossary_budget_is_not_above_what_was_measured():
    """80 tokens is the size the glossary was measured clean at (see the
    comment at _GLOSSARY_MAX_TOKENS); raising it is a decision to re-measure,
    not an edit. It also leaves the running text most of the prompt."""
    assert transcribe_module._GLOSSARY_MAX_TOKENS <= 80
    assert _PROMPT_ROOM - transcribe_module._GLOSSARY_MAX_TOKENS >= 143


def test_glossary_fit_reports_what_reaches_the_decoder():
    fit = transcribe_module.glossary_fit(_TERMS)
    assert fit == {"sent": 3, "tokens": len(_encode(" Zephyrine, Quorvex Labs, Almendro-Kit.")),
                   "max_tokens": transcribe_module._GLOSSARY_MAX_TOKENS}
    assert transcribe_module.glossary_fit([]) == {
        "sent": 0, "tokens": 0, "max_tokens": transcribe_module._GLOSSARY_MAX_TOKENS}


class _FakeModel:
    """Just what the decode wrapper reads off a model."""
    is_multilingual = True
    num_languages = 100

    class dims:
        n_text_ctx = 448


@pytest.fixture
def library_decode(monkeypatch):
    """Record what reaches the library's own Whisper.decode."""
    seen: list = []

    def decode(model, mel, *args, **kwargs):
        seen.append((args, kwargs))
        return "decoded"

    monkeypatch.setattr(transcribe_module, "_library_decode", decode)
    yield seen
    transcribe_module._glossary.terms = None


def _with_glossary(terms):
    transcribe_module._glossary.terms = tuple(terms)
    transcribe_module._glossary.lead = {}


def test_decode_without_a_glossary_passes_everything_through_untouched(library_decode):
    options = transcribe_module._mw_decoding.DecodingOptions(prompt=[1, 2, 3], language="de")
    assert transcribe_module._decode_with_glossary(_FakeModel(), "mel", options) == "decoded"
    assert transcribe_module._decode_with_glossary(_FakeModel(), "mel", temperature=0.2) == "decoded"
    (args, kwargs), second = library_decode
    assert args[0] is options and kwargs == {}           # the very same object
    assert second == ((), {"temperature": 0.2})


def test_decode_puts_the_glossary_in_front_of_the_running_text(library_decode):
    _with_glossary(_TERMS)
    lead = _encode(" Zephyrine, Quorvex Labs, Almendro-Kit.")
    options = transcribe_module._mw_decoding.DecodingOptions(prompt=[7, 8, 9], language="de")

    transcribe_module._decode_with_glossary(_FakeModel(), "mel", options)

    ((sent,), kwargs), = library_decode
    assert sent.prompt == lead + [7, 8, 9]
    assert (sent.language, kwargs) == ("de", {})
    assert options.prompt == [7, 8, 9]                   # the caller's options are not modified


def test_decode_gives_the_running_text_what_is_left_of_the_prompt(library_decode):
    """A long history: the glossary stays whole, and of the running text the
    NEWEST tokens fill the rest of what the decoder keeps of a prompt."""
    _with_glossary(_TERMS)
    lead = _encode(" Zephyrine, Quorvex Labs, Almendro-Kit.")
    history = list(range(1000, 1400))

    transcribe_module._decode_with_glossary(
        _FakeModel(), "mel", transcribe_module._mw_decoding.DecodingOptions(prompt=history))

    ((sent,), _), = library_decode
    assert len(sent.prompt) == _PROMPT_ROOM
    assert sent.prompt[:len(lead)] == lead
    assert sent.prompt[len(lead):] == history[-(_PROMPT_ROOM - len(lead)):]


@pytest.mark.parametrize("prompt", [None, []])
def test_decode_with_no_running_text_still_gets_the_glossary(library_decode, prompt):
    """After a high fallback temperature the library resets the running text;
    the glossary must not go with it."""
    _with_glossary(_TERMS)
    transcribe_module._decode_with_glossary(
        _FakeModel(), "mel", transcribe_module._mw_decoding.DecodingOptions(prompt=prompt))
    ((sent,), _), = library_decode
    assert sent.prompt == _encode(" Zephyrine, Quorvex Labs, Almendro-Kit.")


def test_decode_accepts_the_librarys_other_calling_forms(library_decode):
    _with_glossary(["Zephyrine"])
    lead = _encode(" Zephyrine.")
    transcribe_module._decode_with_glossary(_FakeModel(), "mel", prompt="schon gesagt", temperature=0.4)
    transcribe_module._decode_with_glossary(
        _FakeModel(), "mel", options=transcribe_module._mw_decoding.DecodingOptions(prompt=[5]))
    ((first,), _), ((second,), _) = library_decode
    assert first.prompt == lead + _encode(" schon gesagt") and first.temperature == 0.4
    assert second.prompt == lead + [5]


@pytest.fixture
def glossary_seen(monkeypatch, stub_audio):
    """mlx_whisper.transcribe replaced by something that notes which glossary
    a decode on this thread would get."""
    seen: list = []

    def stub(audio, **kwargs):
        seen.append((kwargs.get("clip_timestamps"), getattr(transcribe_module._glossary, "terms", None)))
        result = stub.results[min(len(seen), len(stub.results)) - 1]
        if isinstance(result, Exception):
            raise result
        return result

    stub.results = [{"segments": [], "language": "de"}]
    monkeypatch.setattr(transcribe_module.mlx_whisper, "transcribe", stub)
    stub_audio(60.0)
    return seen, stub


def test_transcribe_gives_every_decode_the_glossary_but_not_the_language_probe(glossary_seen):
    seen, stub = glossary_seen
    stub.results = [
        {"segments": [], "language": "de"},                           # language probe
        {"segments": _GAP_PASS1, "language": "de"},                   # first pass
        {"segments": [_wseg(_FILL, 11.0, 19.0)]},                     # coverage-guard re-decode
    ]
    transcribe_module.transcribe("x.wav", speech_regions=_GAP_REGIONS, glossary=_TERMS)

    assert [terms for _, terms in seen] == [None, tuple(_TERMS), tuple(_TERMS)]
    assert seen[2][0] == [10.0, 20.0]


def test_transcribe_gives_the_loop_repair_the_glossary(glossary_seen, stub_audio):
    seen, stub = glossary_seen
    stub_audio(_DURATION)
    stub.results = [{"segments": list(_LOOP_PASS1), "language": "de"},
                    {"segments": list(_RECOVERED)}]
    transcribe_module.transcribe("x.wav", language="de", speech_regions=_REGIONS_SEEDED,
                                 glossary=_TERMS)
    assert len(seen) >= 2 and all(terms == tuple(_TERMS) for _, terms in seen)
    assert seen[1][0] == [180.0, 430.0]          # the repair's clip, not the first pass


@pytest.mark.parametrize("glossary", [None, [], ["", "  "]])
def test_transcribe_without_terms_sets_no_glossary(glossary_seen, glossary):
    seen, _ = glossary_seen
    transcribe_module.transcribe("x.wav", language="de", glossary=glossary)
    assert seen == [(None, None)]


def test_transcribe_passes_the_same_decode_arguments_with_and_without_a_glossary(stub_model, stub_audio):
    """The glossary travels in the wrapper, not in the arguments: nothing
    else about the decode call may differ."""
    calls, state = stub_model
    stub_audio(60.0)
    state["result"] = {"segments": [], "language": "de"}
    transcribe_module.transcribe("x.wav", language="de")
    transcribe_module.transcribe("x.wav", language="de", glossary=_TERMS)
    assert calls[0] == calls[1]
    assert "initial_prompt" not in calls[1] and "prompt" not in calls[1]


def test_glossary_is_cleared_after_a_transcription(glossary_seen):
    transcribe_module.transcribe("x.wav", language="de", glossary=_TERMS)
    assert transcribe_module._glossary.terms is None


def test_glossary_is_cleared_after_a_failed_transcription(glossary_seen):
    _, stub = glossary_seen
    stub.results = [RuntimeError("MLX exploded")]
    with pytest.raises(RuntimeError):
        transcribe_module.transcribe("x.wav", language="de", glossary=_TERMS)
    assert transcribe_module._glossary.terms is None


def test_another_threads_decode_does_not_get_this_threads_glossary(library_decode):
    _with_glossary(_TERMS)
    done = threading.Event()

    def other():
        transcribe_module._decode_with_glossary(_FakeModel(), "mel", prompt=[1])
        done.set()

    threading.Thread(target=other).start()
    assert done.wait(timeout=5)
    assert library_decode == [((), {"prompt": [1]})]


# ── F2. A recited glossary is not speech ─────────────────────────────────────
# Over a window without speech, and with no running text to lean on, Whisper
# writes out the glossary it was shown. Seen with invented glossaries on noise
# and silence: "Zephyrine, Quintabel." or the whole list, at temperature 0 and
# log-probability -0.2.

@pytest.fixture
def echo_glossary():
    """The echo rule as it answers during a decode with _TERMS: a function
    from segment texts to the texts that are kept."""
    transcribe_module._glossary.echo = frozenset(
        transcribe_module._echo_words(term) for term in _TERMS)
    yield lambda *texts: [seg["text"] for seg in transcribe_module._without_glossary_echo(
        [{"text": text} for text in texts])]
    transcribe_module._glossary.echo = None


@pytest.mark.parametrize("text", [
    " Zephyrine, Quorvex Labs.",
    " Zephyrine, Quorvex Labs, Almendro-Kit.",       # the whole list
    " Almendro-Kit, Zephyrine.",                      # in any order
    "zephyrine QUORVEX LABS",                         # however it is written
    " Zephyrine, Zephyrine.",
    " Almendro Kit - Quorvex-Labs!",
])
def test_a_segment_of_nothing_but_glossary_terms_is_an_echo(echo_glossary, text):
    assert echo_glossary(" Guten Morgen.", text, " Dann fangen wir an.") == [
        " Guten Morgen.", " Dann fangen wir an."]


@pytest.mark.parametrize("text", [
    " Zephyrine.",                                    # one term: a person may answer with a name
    " Quorvex Labs?",
    " Zephyrine und Quorvex Labs.",                   # a sentence that names two
    " Wir nehmen das Almendro-Kit, Zephyrine.",
    " Zephyrine, Quorvex Labs und die anderen kommen spaeter.",   # opens with two, then goes on
    " Zephyrine, Quorvex.",                           # "Quorvex" alone is not a term
    " Vielen Dank.",
    " ...",
])
def test_speech_that_mentions_glossary_terms_is_not_an_echo(echo_glossary, text):
    assert echo_glossary(" Wer macht das?", text, " Gut.") == [" Wer macht das?", text, " Gut."]


def test_one_term_per_segment_again_and_again_is_an_echo(echo_glossary):
    """With a short glossary the echo is one term per window: on 45 s of
    noise the transcript was the same name twice and nothing else. Segments
    that follow one another are counted together."""
    assert echo_glossary(" Quorvex Labs.", " Quorvex Labs.") == []
    assert echo_glossary(" Hallo zusammen.", " Zephyrine.", " Almendro-Kit.", " Bis morgen.") == [
        " Hallo zusammen.", " Bis morgen."]
    # ...but not across something that was said in between.
    spoken = [" Zephyrine.", " Ja, bitte?", " Zephyrine."]
    assert echo_glossary(*spoken) == spoken


def test_terms_that_contain_one_another_count_as_few_terms_as_possible(monkeypatch):
    """With "Quorvex" and "Quorvex Labs" both in the glossary, "Quorvex Labs."
    is one term said once, not two terms recited."""
    monkeypatch.setattr(transcribe_module._glossary, "echo", frozenset(
        map(transcribe_module._echo_words, ["Quorvex", "Labs", "Quorvex Labs", "Zephyrine"])), raising=False)
    try:
        assert transcribe_module._glossary_terms_only(" Quorvex Labs.") == 1
        assert transcribe_module._glossary_terms_only(" Quorvex Labs, Zephyrine.") == 2
        assert transcribe_module._glossary_terms_only(" Quorvex Labs und Zephyrine.") == 0
    finally:
        transcribe_module._glossary.echo = None


def test_nothing_is_an_echo_without_a_glossary():
    assert getattr(transcribe_module._glossary, "echo", None) is None
    segments = [{"text": " Zephyrine, Quorvex Labs."}, {"text": " Zephyrine."}, {"text": " Zephyrine."}]
    assert transcribe_module._without_glossary_echo(segments) is segments
    assert transcribe_module._glossary_terms_only(" Zephyrine, Quorvex Labs.") == 0


_ECHO = " Zephyrine, Quorvex Labs."


def test_transcribe_drops_a_recited_glossary_and_keeps_the_speech(stub_model, stub_audio):
    calls, state = stub_model
    stub_audio(60.0)
    state["result"] = {"language": "de", "segments": [
        _wseg("Zephyrine, Quorvex Labs.", 0.0, 2.0),
        _wseg("Dann sprechen wir heute mit Zephyrine ueber Quorvex Labs.", 30.0, 36.0),
        _wseg("Zephyrine.", 40.0, 41.0),
    ]}

    out = transcribe_module.transcribe("x.wav", language="de", glossary=_TERMS)

    assert [seg["text"] for seg in out["segments"]] == [
        " Dann sprechen wir heute mit Zephyrine ueber Quorvex Labs.", " Zephyrine."]
    assert transcribe_module._glossary.echo is None           # cleared with the glossary


@pytest.mark.parametrize("glossary", [None, [], ["Tharvald", "Brimolux"]])
def test_transcribe_keeps_the_same_words_when_they_are_not_its_glossary(stub_model, stub_audio, glossary):
    """Without a glossary nothing is dropped - the decode is the one it was -
    and with one, only that glossary's own terms count."""
    calls, state = stub_model
    stub_audio(60.0)
    state["result"] = {"language": "de", "segments": [_wseg("Zephyrine, Quorvex Labs.", 0.0, 2.0)]}

    out = transcribe_module.transcribe("x.wav", language="de", glossary=glossary)

    assert [seg["text"] for seg in out["segments"]] == [_ECHO]


def test_a_term_that_did_not_fit_the_prompt_cannot_come_back_as_an_echo(stub_model, stub_audio):
    """Only what the decoder was shown can be recited. Terms past the token
    budget were not, so a segment made of them is not the prompt."""
    terms = [f"Quorvex Zephyrine Almendro {i}" for i in range(40)]
    sent = transcribe_module.glossary_fit(terms)["sent"]
    assert 2 <= sent < 38
    shown = f"{terms[0]}, {terms[1]}."
    not_shown = f"{terms[38]}, {terms[39]}."
    calls, state = stub_model
    stub_audio(60.0)
    state["result"] = {"language": "de", "segments": [_wseg(shown, 0.0, 4.0), _wseg(not_shown, 30.0, 34.0)]}

    out = transcribe_module.transcribe("x.wav", language="de", glossary=terms)

    assert [seg["text"] for seg in out["segments"]] == [" " + not_shown]


# Ten words: enough for the guard's floors over the 10 s hole of _GAP_PASS1.
_EIGHT_TERMS = ["Zephyrine", "Quorvex Labs", "Almendro-Kit", "Tharvald", "Brimolux",
                "Kestrivan GmbH", "Ondrelik", "Jusquarin"]
_RECITAL = "Zephyrine, Quorvex Labs, Almendro-Kit, Tharvald, Brimolux, Kestrivan GmbH, Ondrelik, Jusquarin."


def _guard_with_a_recital(glossary_seen, glossary):
    seen, stub = glossary_seen
    stub.results = [
        {"segments": _GAP_PASS1, "language": "de"},                   # first pass
        {"segments": [_wseg(_RECITAL, 11.0, 19.0)]},                  # coverage-guard re-decode
    ]
    out = transcribe_module.transcribe("x.wav", language="de", speech_regions=_GAP_REGIONS,
                                       glossary=glossary)
    assert len(seen) == 2 and seen[1][0] == [10.0, 20.0]      # the guard did re-decode the hole
    return _words(out["segments"])


def test_the_coverage_guard_does_not_insert_a_recited_glossary(glossary_seen):
    """The guard re-decodes a hole without previous text - glossary and
    nothing else in the prompt. A recital has more words than the guard's
    floors ask for, so without this check it would go in as speech."""
    assert len(_RECITAL.split()) >= max(transcribe_module._COVER_MIN_WORDS,
                                        transcribe_module._COVER_MIN_RATE * 10.0)
    assert _guard_with_a_recital(glossary_seen, _EIGHT_TERMS) == _words(_GAP_PASS1)


def test_the_coverage_guard_inserts_the_same_words_without_that_glossary(glossary_seen):
    """The control for the test above: the very same re-decode goes in when
    the words are not the glossary's."""
    assert _guard_with_a_recital(glossary_seen, None) == (
        _words(_GAP_PASS1[:1]) + _RECITAL.split() + _words(_GAP_PASS1[1:]))


def test_the_loop_repair_still_sees_a_loop_made_of_recitals(stub_model, stub_audio):
    """Recitals over dead air can be the silence-seeded loop that overwrote
    the speech after it. They are dropped only after guard 2 has looked, so
    that the speech is re-decoded rather than just left out."""
    calls, state = stub_model
    stub_audio(_DURATION)
    pass1 = ([_seg(_LONG, 0.0, 6.0)] + _loop(_ECHO, 8, 30.0, 30.0)
             + [_seg("Und damit kommen wir langsam zum Ende dieses ausfuehrlichen Gespraechs.", 430.0, 440.0)])
    state["result"] = lambda n: {"segments": pass1, "language": "de"} if n == 1 else {"segments": list(_RECOVERED)}

    out = transcribe_module.transcribe("x.wav", language="de", speech_regions=_REGIONS_SEEDED,
                                       glossary=_TERMS)

    assert calls[1]["clip_timestamps"] == [180.0, 430.0]      # guard 2 re-decoded the run
    texts = [seg["text"] for seg in out["segments"]]
    assert _ECHO not in texts
    assert all(seg["text"] in texts for seg in _RECOVERED)


# ── G. The glossary hook against the real library ────────────────────────────
# The wrapper replaces Whisper.decode and relies on how mlx_whisper builds and
# uses a window's prompt. These run the library's own transcribe loop and its
# own DecodingTask - with a tiny untrained model, so no weights are needed -
# and fail when an upgrade changes what the wrapper depends on, instead of
# the glossary silently no longer reaching the decoder.

def _library_prompts(monkeypatch, glossary):
    """Run mlx_whisper.transcribe over 70 s (three windows) and return the
    prompt each window's decode received from the wrapper."""
    prompts: list = []
    real = transcribe_module._library_decode

    def recording(model, mel, *args, **kwargs):
        options = args[0] if args else kwargs.get("options")
        prompts.append(list(options.prompt or []))
        return real(model, mel, *args, **kwargs)

    transcribe_module._glossary.terms = tuple(glossary) if glossary else None
    transcribe_module._glossary.lead = {}
    try:
        with monkeypatch.context() as patch:
            patch.setattr(transcribe_module, "_library_decode", recording)
            import mlx_whisper
            mlx_whisper.transcribe(
                np.zeros(16000 * 70, dtype=np.float32), path_or_hf_repo="tiny-untrained",
                language="en", temperature=0.0, fp16=False, word_timestamps=False,
                condition_on_previous_text=True, sample_len=24, verbose=None,
                no_speech_threshold=None, logprob_threshold=None, compression_ratio_threshold=None,
            )
    finally:
        transcribe_module._glossary.terms = None
    return prompts


def test_library_decodes_every_window_through_the_wrapped_method(tiny_whisper, monkeypatch):
    assert transcribe_module._mw_whisper.Whisper.decode is transcribe_module._decode_with_glossary
    lead = _encode(" Zephyrine, Quorvex Labs, Almendro-Kit.")

    prompts = _library_prompts(monkeypatch, _TERMS)

    assert len(prompts) >= 3                              # one per 30 s window
    for prompt in prompts:
        assert prompt[:len(lead)] == lead                 # in EVERY window, not only the first
        assert len(prompt) <= _PROMPT_ROOM
    # The running text is still carried: later windows have more than the glossary.
    assert len(prompts[0]) == len(lead)
    assert len(prompts[-1]) > len(lead)


def test_library_prompts_are_untouched_without_a_glossary(tiny_whisper, monkeypatch):
    with_glossary = _library_prompts(monkeypatch, _TERMS)
    without = _library_prompts(monkeypatch, None)
    lead = len(_encode(" Zephyrine, Quorvex Labs, Almendro-Kit."))

    assert without[0] == []                               # nothing before the first window
    assert len(without) == len(with_glossary)
    assert all(len(p) <= _PROMPT_ROOM for p in without)
    assert not any(p[:lead] == with_glossary[0] for p in without)


def test_library_decoder_keeps_the_whole_prompt_the_wrapper_builds(tiny_whisper):
    """The wrapper sizes glossary + running text to n_text_ctx // 2 - 1 tokens
    because that is what DecodingTask keeps of a prompt (its last ones). If
    the library kept fewer, the glossary - which comes first - would be what
    is cut off."""
    from mlx_whisper.decoding import DecodingOptions, DecodingTask

    prompt = list(range(2000, 2000 + _PROMPT_ROOM))
    task = DecodingTask(tiny_whisper, DecodingOptions(prompt=prompt, language="en", fp16=False))
    initial = list(task.initial_tokens)
    assert initial[0] == task.tokenizer.sot_prev
    assert initial[1:1 + _PROMPT_ROOM] == prompt
    assert initial[1 + _PROMPT_ROOM:] == list(task.sot_sequence)

    longer = DecodingTask(tiny_whisper, DecodingOptions(prompt=[1999] + prompt, language="en", fp16=False))
    assert list(longer.initial_tokens)[1:1 + _PROMPT_ROOM] == prompt     # the last 223, as assumed


# ── F. More than one language ────────────────────────────────────────────────

_DE1, _EN, _DE2 = Stretch(0.0, 100.0, "de"), Stretch(100.0, 160.0, "en"), Stretch(160.0, 300.0, "de")


def _said(text, start, end):
    """A segment with two words per second, an unhurried way to talk."""
    words = [{"word": f" {text}{i}", "start": start + i / 2, "end": start + i / 2 + 0.4}
             for i in range(max(1, int(2 * (end - start))))]
    return _seg("".join(w["word"] for w in words), start, end, words=words)


@pytest.fixture
def languages(monkeypatch, stub_audio):
    """Say what is spoken when; decodes answer with words in the
    language they were asked for. Returns the decodes made."""
    decodes: list[tuple] = []

    def say(*stretches, seconds=300.0, answers=None):
        stub_audio(seconds)
        monkeypatch.setattr(transcribe_module.spoken_language, "spoken", lambda *args: list(stretches))

        def stub(audio, language=None, clip_timestamps=None, **kwargs):
            start, end = clip_timestamps or (0.0, seconds)
            decodes.append((language, start, end))
            segments = (answers or {}).get(language)
            return {"language": language,
                    "segments": [_said(language, start, end)] if segments is None else segments(start, end)}

        monkeypatch.setattr(transcribe_module.mlx_whisper, "transcribe", stub)
        return decodes
    return say


_ALL = [(0.0, 300.0)]


def test_every_stretch_is_decoded_in_its_language(languages):
    decodes = languages(_DE1, _EN, _DE2)
    out = transcribe_module.transcribe("x.wav", speech_regions=_ALL)

    # The foreign one first: whether it is one decides how the rest is decoded.
    assert decodes == [("en", 100.0, 160.0), ("de", 0.0, 100.0), ("de", 160.0, 300.0)]
    assert [seg["text"].split()[0] for seg in out["segments"]] == ["de0", "en0", "de0"]
    assert [seg["start"] for seg in out["segments"]] == [0.0, 100.0, 160.0]
    assert out["language"] == "de"


def test_one_language_is_the_same_single_pass_as_ever(languages):
    decodes = languages(Stretch(0.0, 300.0, "de"))
    out = transcribe_module.transcribe("x.wav", speech_regions=_ALL)
    assert decodes == [("de", 0.0, 300.0)]
    assert out["language"] == "de"


@pytest.mark.parametrize("nothing", [
    lambda start, end: [],
    lambda start, end: [_seg("Thank you.", start, end, words=[
        {"word": " Thank", "start": start, "end": start + 1}, {"word": " you.", "start": start + 1, "end": start + 2}])],
    lambda start, end: [_seg(" Ch" * 200, start, end, compression_ratio=40.0)],
])
def test_a_stretch_that_does_not_decode_is_no_stretch(languages, nothing):
    """Murmur after the end of an interview was "English" at over 90 %. Such a
    stretch must leave the recording's one continuous pass as it was."""
    decodes = languages(_DE1, _EN, _DE2, answers={"en": nothing})
    out = transcribe_module.transcribe("x.wav", speech_regions=_ALL)

    assert decodes[0] == ("en", 100.0, 160.0)
    assert decodes[-1] == ("de", 0.0, 300.0)
    assert {lang for lang, *_ in decodes[1:]} <= {"en", "de"}
    assert [seg["text"].split()[0] for seg in out["segments"]] == ["de0"]


def test_a_recording_given_back_whole_is_not_touched(languages):
    """One language after all: the same segments as if nothing had been found,
    also where a stretch between two languages would be tidied up."""
    def german(start, end):
        words = [{"word": f" {w}", "start": end - 0.1, "end": end + 0.8} for w in ("und", "das", "war", "es.")]
        return [_seg("vorher", start, end - 2, seek=0, words=_said("de", start, end - 2)["words"]),
                _seg("und das war es.", end - 0.1, end + 0.8, seek=int((end - 2) * 100), words=words)]

    regions = [(0.0, 298.0)]
    answers = {"de": german, "en": lambda start, end: []}
    languages(Stretch(0.0, 300.0, "de"), answers=answers)
    plain = transcribe_module.transcribe("x.wav", speech_regions=regions)
    languages(_DE1, _EN, _DE2, answers=answers)
    assert transcribe_module.transcribe("x.wav", speech_regions=regions) == plain
    assert plain["segments"][-1]["end"] > 300.0


def test_a_discarded_attempt_does_not_change_the_random_draws(languages):
    """Seen on a real recording: the attempt in English was thrown away, but
    had used up random numbers, and the German text came out different."""
    drawn = []

    def answer(language, segments):
        def decode(start, end):
            logits = mx.zeros((1, 1000))
            drawn.append((language, int(transcribe_module._seeded_sampler(logits, 1.0).item())))
            return segments(start, end)
        return decode

    answers = {"de": answer("de", lambda start, end: [_said("de", start, end)]),
               "en": answer("en", lambda start, end: [])}
    languages(Stretch(0.0, 300.0, "de"), answers=answers)
    transcribe_module.transcribe("x.wav", speech_regions=_ALL)
    languages(_DE1, _EN, _DE2, answers=answers)
    transcribe_module.transcribe("x.wav", speech_regions=_ALL)
    german = [n for language, n in drawn if language == "de"]
    assert len(german) == 2 and german[0] == german[1]


def test_only_the_failing_stretch_is_given_back(languages):
    fr = Stretch(200.0, 230.0, "fr")
    decodes = languages(_DE1, _EN, Stretch(160.0, 200.0, "de"), fr, Stretch(230.0, 300.0, "de"),
                        answers={"fr": lambda start, end: []})
    transcribe_module.transcribe("x.wav", speech_regions=_ALL)
    assert [d for d in decodes if d[0] != "fr"] == [("en", 100.0, 160.0), ("de", 0.0, 100.0), ("de", 160.0, 300.0)]


def test_the_guards_work_in_the_language_of_the_stretch(languages):
    """Ten seconds of the English part come back without words: the re-decode
    is asked for in English and stays inside the hole."""
    def with_a_hole(start, end):
        if (start, end) == (100.0, 160.0):
            return [_said("en", 100.0, 120.0), _said("en", 132.0, 160.0)]
        return [_said("again", start, end)]

    decodes = languages(_DE1, _EN, _DE2, answers={"en": with_a_hole})
    out = transcribe_module.transcribe("x.wav", speech_regions=_ALL)

    assert [lang for lang, *_ in decodes] == ["en", "en", "de", "de"]
    _, start, end = decodes[1]
    assert 119.0 < start < end <= 132.0
    assert any(seg["text"].strip().startswith("again") for seg in out["segments"])


def test_words_stay_inside_their_stretch(languages):
    late = lambda start, end: [_said("en", start, end - 1), _seg("tail", end - 1, end + 2, words=[
        {"word": " tail", "start": end - 0.2, "end": end + 0.6}, {"word": " end", "start": end + 0.6, "end": end + 2}])]
    languages(_DE1, _EN, _DE2, answers={"en": late})
    out = transcribe_module.transcribe("x.wav", speech_regions=_ALL)

    words = [w for seg in out["segments"] for w in seg["words"]]
    assert all(a["end"] <= b["start"] + 1e-6 for a, b in zip(words, words[1:]))
    assert all(w["start"] <= w["end"] for w in words)


@pytest.mark.parametrize("speech_until, seconds, kept", [
    (98.3, 2.0, False),     # a third of a second of speech for four words: made up
    (98.0, 2.0, False),     # none at all
    (99.5, 2.0, True),      # said quickly, but said
    (92.5, 8.0, True),      # a real last window, not a remainder
])
def test_the_made_up_end_of_a_stretch_is_dropped(languages, speech_until, seconds, kept):
    """Behind the last word of a clip the decoder repeats itself."""
    def german(start, end):
        if end != 100.0:
            return [_said("de", start, end)]
        last = 100.0 - seconds
        words = [{"word": f" {w}", "start": last, "end": last + 0.1} for w in ("und", "das", "war", "es.")]
        return [_seg("vorher", start, last, seek=0, words=_said("de", start, last)["words"]),
                _seg("und das war es.", last, last + 0.1, seek=int(last * 100), words=words)]

    languages(_DE1, _EN, _DE2, answers={"de": german})
    out = transcribe_module.transcribe("x.wav", speech_regions=[(0.0, speech_until), (100.0, 300.0)])
    assert ("und das war es." in [seg["text"] for seg in out["segments"]]) == kept


@pytest.mark.parametrize("last, kept", [
    (" Gut, dann zu den Fragen.", False),    # the sentence before, once more
    (" Gut, dann zu den Antworten.", True),
    (" Fragen.", True),                      # one word twice is how people talk
])
def test_a_last_window_repeating_the_sentence_before_is_dropped(languages, last, kept):
    """With enough speech in it for the words, so only the repetition tells."""
    def german(start, end):
        if end != 100.0:
            return [_said("de", start, end)]
        def window(text, at, seek):
            return _seg(text, at, at + 2, seek=seek, words=[
                {"word": f" {w}", "start": at, "end": at + 0.3} for w in text.split()])
        return [_seg(" vorher", start, 90.0, seek=0, words=_said("de", start, 90.0)["words"]),
                window(" Gut, dann zu den Fragen.", 94.0, 7000), window(last, 97.0, 9700)]

    languages(_DE1, _EN, _DE2, answers={"de": german})
    out = transcribe_module.transcribe("x.wav", speech_regions=_ALL)
    assert sum(seg.get("seek") == 9700 for seg in out["segments"]) == kept


def test_several_made_up_windows_in_a_row_are_dropped(languages):
    def german(start, end):
        if end != 100.0:
            return [_said("de", start, end)]
        def made_up(text, at):
            return _seg(text, at, at + 0.1, seek=round(at * 100), words=[
                {"word": f" {w}", "start": at, "end": at + 0.1} for w in text.split()])
        return [_seg("vorher", start, 99.5, seek=7000, words=_said("de", start, 99.5)["words"]),
                made_up("heim gut ip im the so", 99.5), made_up("Vielen Dank.", 99.9)]

    languages(_DE1, _EN, _DE2, answers={"de": german})
    out = transcribe_module.transcribe("x.wav", speech_regions=_ALL)
    assert [seg["text"].split()[0] for seg in out["segments"]] == ["vorher", "en0", "de0"]


def test_dead_air_next_to_a_change_is_not_decoded(languages):
    """A lunch break between the German and the English half."""
    decodes = languages(Stretch(0.0, 180.0, "de"), Stretch(180.0, 300.0, "en"))
    transcribe_module.transcribe("x.wav", speech_regions=[(0.0, 100.0), (195.0, 300.0)])
    assert sorted(decodes) == [("de", 0.0, 101.0), ("en", 180.0, 300.0)]


def test_a_given_language_is_not_questioned(languages, monkeypatch):
    decodes = languages(_DE1, _EN, _DE2)
    transcribe_module.transcribe("x.wav", language="fr", speech_regions=_ALL)
    assert decodes == [("fr", 0.0, 300.0)]


def test_without_speech_regions_the_probe_decides(languages):
    decodes = languages(_DE1, _EN, _DE2, answers={None: lambda start, end: []})
    transcribe_module.transcribe("x.wav")
    assert [lang for lang, *_ in decodes] == [None, None]    # probe, then the pass


def test_trouble_finding_the_languages_does_not_fail_the_job(languages, monkeypatch):
    decodes = languages()

    def broken(*args):
        raise AttributeError("the library has changed")

    monkeypatch.setattr(transcribe_module.spoken_language, "spoken", broken)
    out = transcribe_module.transcribe("x.wav", speech_regions=_ALL)
    assert len(decodes) == 2 and len(out["segments"]) == 1   # probe, then the pass


def test_listening_for_languages_happens_without_the_glossary(languages, monkeypatch):
    languages(_DE1, _EN, _DE2)
    during = []
    monkeypatch.setattr(transcribe_module.spoken_language, "spoken", lambda *args: during.append(
        getattr(transcribe_module._glossary, "terms", None)) or [_DE1, _EN, _DE2])
    transcribe_module.transcribe("x.wav", speech_regions=_ALL, glossary=_TERMS)
    assert during == [None]


@pytest.mark.parametrize("answers", [None, {"en": lambda start, end: []}])
def test_progress_with_several_languages(languages, monkeypatch, answers):
    languages(_DE1, _EN, _DE2, answers=answers)
    seen: list[float] = []

    def spoken(audio, model, regions, start, end, progress):
        progress(0.5)
        assert seen[-1] == pytest.approx(0.04)
        progress(1.0)
        return [_DE1, _EN, _DE2]

    monkeypatch.setattr(transcribe_module.spoken_language, "spoken", spoken)
    transcribe_module.transcribe("x.wav", speech_regions=_ALL, progress=seen.append)
    assert seen == sorted(seen) and seen[-1] == 1.0
    assert len(seen) > 5
    assert all(f < 1.0 for f in seen[:-1])
