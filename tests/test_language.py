"""Tests for app.language: where phrases are cut, which windows are listened to
again, and what counts as a change of language. What the model hears is played
by _Listener, which knows who speaks what when; how well the real model hears
was measured on recordings (see the constants in app/language.py). The last
tests run the library with a tiny untrained model, to notice an upgrade that
moves what _Ear relies on."""
from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from app import language as L
from app.language import Stretch, _phrases, _quiet_spots, _speech_in, _windows, main_language, spoken

SR = 16000
CODES = ("en", "de", "fr", "no", "nn", "hi", "ur")


def _talk(*pieces, pause=0.6, burst_s=2.0):
    """Audio and speech regions for (language, seconds) pieces: noise bursts of
    2 to 3 s (from `burst_s` on) with short pauses inside a piece, and `pause` between pieces."""
    rng = np.random.default_rng(0)
    audio, regions, truth, t = [], [], [], 0.0
    for code, seconds in pieces:
        began = t
        while seconds - (t - began) > 1e-3:   # audio is a whole number of samples
            burst = min(burst_s + rng.random(), seconds - (t - began))
            audio.append(rng.normal(0, 0.1, int(burst * SR)).astype(np.float32) * (code is not None))
            if code:
                regions.append((t, t + burst))
            t += len(audio[-1]) / SR
            if t - began < seconds - 0.4:
                audio.append(np.zeros(int(0.3 * SR), dtype=np.float32))
                t += 0.3
        truth.append((began, t, code))
        audio.append(np.zeros(int(pause * SR), dtype=np.float32))
        t += pause
    return np.concatenate(audio), regions, truth


class _Listener:
    """Stands in for _Ear: hears each language by its share of the span."""

    def __init__(self, truth, quirk=None):
        self.languages, self.truth, self.quirk = CODES, truth, quirk
        self.close_looks, self.asked = 0, []

    def __call__(self, audio, model_path):
        return self

    def listen(self, spans, shown_s, progress=lambda fraction: None):
        out = np.full((len(spans), len(CODES)), 0.002, dtype=np.float32)
        for row, (start, end) in zip(out, spans):
            self.asked.append((start, end, shown_s))
            self.close_looks += shown_s == L._CLOSE_S
            for a, b, code in self.truth:
                if code:
                    row[CODES.index(code)] += max(0.0, min(b, end) - max(a, start))
            if self.quirk:
                self.quirk(row, start, end, shown_s)
            row /= row.sum()
        progress(1.0)
        return out


@pytest.fixture
def hear(monkeypatch):
    def run(*pieces, quirk=None, **kw):
        audio, regions, truth = _talk(*pieces, **kw)
        ear = _Listener(truth, quirk)
        monkeypatch.setattr(L, "_Ear", ear)
        end = len(audio) / SR
        found = spoken(audio, "model", regions, 0.0, end)
        # Whatever is found: no gaps, no overlaps, and a change is a change.
        assert found[0].start == 0.0 and found[-1].end == pytest.approx(end)
        for a, b in zip(found, found[1:]):
            assert a.end == b.start and a.language != b.language
        return found, truth, ear
    return run


def _codes(found):
    return [s.language for s in found]


# ── Phrases and windows ──────────────────────────────────────────────────────

def test_phrases_cover_everything_and_are_short():
    audio, _, _ = _talk(("de", 95.0))
    end = len(audio) / SR
    phrases = _phrases(audio, 0.0, end)
    assert phrases[0][0] == 0.0 and phrases[-1][1] == end
    assert all(a[1] == b[0] for a, b in zip(phrases, phrases[1:]))
    assert all(1.0 < e - s <= 5.0 + 1e-6 for s, e in phrases)


def test_phrases_are_cut_in_pauses():
    audio, regions, _ = _talk(("de", 95.0))
    for _, cut in _phrases(audio, 0.0, len(audio) / SR)[:-1]:
        assert not any(s + 0.05 < cut < e - 0.05 for s, e in regions), cut


def test_phrases_keep_the_time_axis_of_the_file():
    audio, regions, _ = _talk(("de", 95.0))
    phrases = _phrases(audio, 40.0, 70.0)
    assert phrases[0][0] == 40.0 and phrases[-1][1] == 70.0
    for _, cut in phrases[:-1]:
        assert not any(s + 0.05 < cut < e - 0.05 for s, e in regions), cut


@pytest.mark.parametrize("sound", [np.zeros, np.ones])
def test_phrases_of_audio_without_any_pause(sound):
    """An hour of digital silence or of one tone: nothing to choose by, but it
    ends, and quickly."""
    phrases = _phrases(sound(3600 * SR, dtype=np.float32), 0.0, 3600.0)
    assert all(1.0 < e - s <= 5.0 + 1e-6 for s, e in phrases)


def test_phrases_of_a_short_or_empty_span():
    audio = np.zeros(10 * SR, dtype=np.float32)
    assert _phrases(audio, 1.0, 4.0) == [(1.0, 4.0)]
    assert _phrases(audio, 4.0, 4.0) == []


def test_windows_hold_whole_phrases_up_to_ten_seconds():
    phrases = [(0.0, 4.0), (4.0, 8.0), (8.0, 11.0), (11.0, 16.0), (16.0, 21.0), (21.0, 22.0)]
    assert _windows(phrases) == [
        ((0.0, 4.0), (4.0, 8.0)), ((8.0, 11.0), (11.0, 16.0)), ((16.0, 21.0), (21.0, 22.0))]


def test_quiet_spots_lie_in_the_pauses_and_apart():
    audio = np.full(6 * SR, 0.1, dtype=np.float32)
    for pause in (1.5, 3.0, 4.4):
        audio[int(pause * SR): int((pause + 0.3) * SR)] = 0.0
    spots = _quiet_spots(audio, 0.0, 6.0)
    assert all(any(p <= s <= p + 0.3 for s in spots) for p in (1.5, 3.0, 4.4))
    assert all(b - a >= L._CUT_APART_S - 1e-6 for a, b in zip([0.0, *spots], [*spots, 6.0]))


def test_speech_in_spans():
    regions = [(0.0, 2.0), (3.0, 10.0), (12.0, 13.0)]
    assert _speech_in(regions, [(0.0, 5.0), (5.0, 11.0), (11.0, 12.0), (12.5, 20.0)]) == [4.0, 5.0, 0.0, 0.5]


# ── Finding the languages ────────────────────────────────────────────────────

def test_one_language_is_one_stretch_and_costs_no_second_look(hear):
    found, _, ear = hear(("de", 300.0))
    assert _codes(found) == ["de"]
    assert ear.close_looks == 0


@pytest.mark.parametrize("seconds", [8.0, 15.0, 60.0])
def test_a_passage_in_another_language(hear, seconds):
    found, truth, _ = hear(("de", 100.0), ("en", seconds), ("de", 100.0))
    assert _codes(found) == ["de", "en", "de"]
    # Both cuts in the pause between the two languages.
    assert truth[0][1] - 0.05 <= found[1].start <= truth[1][0] + 0.05
    assert truth[1][1] - 0.05 <= found[1].end <= truth[2][0] + 0.05


@pytest.mark.parametrize("before", np.arange(60.0, 72.0, 0.75))
def test_the_cut_is_exact_wherever_in_a_window_the_change_falls(hear, before):
    """A window with a second of the other language in it is still "surely"
    one language, so windows next to a change are looked at phrase by phrase.
    With many short pauses there are too many places to cut to try them all."""
    found, truth, _ = hear(("de", float(before)), ("en", 60.0), burst_s=0.4)
    assert _codes(found) == ["de", "en"]
    assert truth[0][1] - 0.05 <= found[0].end <= truth[1][0] + 0.05


@pytest.mark.parametrize("at_the_edge, elsewhere, moved", [
    (0.98, 1.00, False),    # nothing wrong with the edge between the phrases
    (0.90, 0.92, False),    # not perfect, but no other spot is clearly better
    (0.60, 0.99, True),
])
def test_a_cut_moves_only_for_a_clear_gain(at_the_edge, elsewhere, moved):
    """Always taking the best-looking spot made the cuts worse, not better."""
    audio = np.full(10 * SR, 0.1, dtype=np.float32)
    audio[7 * SR: int(7.3 * SR)] = 0.0

    class Ear:
        def listen(self, spans, shown_s):
            p = np.array([at_the_edge if 5.0 in span else elsewhere for span in spans])
            half = len(spans) // 2
            rows = np.stack([p, 1 - p], axis=1)
            rows[half:] = rows[half:, ::-1]      # behind the cut it is the other language
            return rows

    before, after = (L._Unit(((s, s + 5.0),), 5.0, None) for s in (0.0, 5.0))
    cut = L._exact_cut(Ear(), audio, before, after, (0, 1), [(0.0, 10.0)], lambda heard: heard)
    assert (cut != 5.0) == moved


def test_a_passage_at_either_end(hear):
    found, truth, _ = hear(("en", 12.0), ("de", 200.0), ("fr", 12.0))
    assert _codes(found) == ["en", "de", "fr"]
    assert truth[0][1] - 0.05 <= found[0].end <= truth[1][0] + 0.05


def test_a_few_foreign_words_are_not_a_passage(hear):
    """"Sorry, could you repeat that?" - the decode copes with it."""
    found, _, _ = hear(("de", 100.0), ("en", 2.5), ("de", 100.0))
    assert _codes(found) == ["de"]


def test_a_wrong_first_impression_is_corrected(hear):
    """One window comes back as something else, surely and wrongly, as happened
    with a handful of windows in hours of real recordings."""
    def quirk(row, start, end, shown_s):
        if shown_s == L._QUICK_S and start <= 100.0 < end:
            row[:] = 0.001
            row[CODES.index("en")] = 1.0

    found, _, ear = hear(("de", 300.0), quirk=quirk)
    assert _codes(found) == ["de"]
    assert ear.close_looks == 1


def test_a_noise_the_model_is_wrong_about_twice_is_outweighed(hear):
    """Certain and wrong about two seconds, also at the second look."""
    def quirk(row, start, end, shown_s):
        if start <= 100.0 < end:
            row[:] = 0.001
            row[CODES.index("en")] = 1.0

    audio_with_little_speech = (("de", 97.0), (None, 6.0), ("de", 100.0))
    found, _, _ = hear(*audio_with_little_speech, quirk=quirk)
    assert _codes(found) == ["de"]


def test_silence_says_nothing(hear):
    found, _, ear = hear(("de", 60.0), (None, 120.0), ("de", 60.0))
    assert _codes(found) == ["de"]
    assert not any(70.0 < start and end < 170.0 for start, end, _ in ear.asked)


def test_a_change_across_a_long_silence_is_cut_in_the_silence(hear):
    found, truth, _ = hear(("de", 60.0), (None, 90.0), ("en", 60.0))
    assert _codes(found) == ["de", "en"]
    assert truth[0][1] - 0.05 <= found[0].end <= truth[2][0] + 0.05


def test_no_speech_no_answer(monkeypatch):
    monkeypatch.setattr(L, "_Ear", _Listener([]))
    assert spoken(np.zeros(100 * SR, dtype=np.float32), "model", [(3.0, 3.5)], 0.0, 100.0) == []


@pytest.mark.parametrize("one, other", [("no", "nn"), ("hi", "ur")])
def test_two_spellings_of_one_speech_are_not_a_change(hear, one, other):
    found, _, _ = hear((one, 100.0), (other, 40.0), (one, 100.0))
    assert _codes(found) == [one]


def test_a_recording_that_stays_unclear_does_not_take_forever(hear):
    def quirk(row, start, end, shown_s):
        row[CODES.index("en")] = row[CODES.index("de")] = row.sum()

    found, _, ear = hear(("de", 1200.0), quirk=quirk)
    windows = sum(shown_s == L._QUICK_S for *_, shown_s in ear.asked)
    assert len(found) == 1
    # The allowance, plus the looks that place a change.
    assert ear.close_looks <= max(L._MIN_CLOSE_LOOKS, windows * L._MAX_CLOSE_SHARE) + 14


def test_only_the_asked_part_of_the_file_is_listened_to(monkeypatch):
    audio, regions, truth = _talk(("en", 60.0), ("de", 200.0))
    ear = _Listener(truth)
    monkeypatch.setattr(L, "_Ear", ear)
    assert spoken(audio, "model", regions, 100.0, 200.0) == [Stretch(100.0, 200.0, "de")]
    assert all(100.0 <= start and end <= 200.0 for start, end, _ in ear.asked)


def test_the_main_language_is_the_one_with_more_speech():
    regions = [(0.0, 10.0), (100.0, 130.0)]
    assert main_language([Stretch(0.0, 100.0, "de"), Stretch(100.0, 130.0, "en")], regions) == "en"
    assert main_language([], regions) is None


# ── The library underneath ───────────────────────────────────────────────────

def test_the_ear_hears_thirty_seconds_as_the_library_does(tiny_whisper):
    from mlx_whisper.audio import N_FRAMES, log_mel_spectrogram, pad_or_trim
    from mlx_whisper.decoding import detect_language

    audio = np.random.default_rng(0).normal(0, 0.1, 40 * SR).astype(np.float32)
    ear = L._Ear(audio, "tiny-untrained")
    heard = ear.listen([(0.0, 30.0), (10.0, 40.0)], L._CLOSE_S)

    mel = log_mel_spectrogram(audio, n_mels=80, padding=30 * SR)
    for row, start in zip(heard, (0, 1000)):
        _, expected = detect_language(tiny_whisper, pad_or_trim(mel[start:], N_FRAMES, axis=-2).astype(mx.float16))
        assert dict(zip(ear.languages, row)) == pytest.approx(expected, rel=2e-2)
    assert ear.close_looks == 2


def test_the_ear_is_shown_the_right_part_of_the_audio(tiny_whisper):
    from mlx_whisper.audio import log_mel_spectrogram

    audio = np.random.default_rng(0).normal(0, 0.1, 40 * SR).astype(np.float32)
    mel = np.array(log_mel_spectrogram(audio, n_mels=80, padding=30 * SR).astype(mx.float16))
    ear = L._Ear(audio, "tiny-untrained")

    assert np.array_equal(np.array(ear._shown(12.0, 22.0, 10)), mel[1200:2200])
    short = np.array(ear._shown(12.0, 15.0, 30))
    assert short.shape == (3000, 80)
    assert np.array_equal(short[:300], mel[1200:1500])
    assert (short[300:] == mel[-1]).all()                # silence, not what comes next


def test_the_ear_takes_short_and_padded_spans(tiny_whisper):
    audio = np.random.default_rng(0).normal(0, 0.1, 12 * SR).astype(np.float32)
    ear = L._Ear(audio, "tiny-untrained")
    seen: list[float] = []
    heard = ear.listen([(i * 0.5, i * 0.5 + 3.0) for i in range(18)], L._QUICK_S, seen.append)
    assert heard.shape == (18, len(ear.languages))
    assert heard.sum(axis=1) == pytest.approx(np.ones(18), abs=1e-3)
    assert seen[-1] == 1.0 and seen == sorted(seen)
    assert ear.close_looks == 0
    assert ear.listen([], L._CLOSE_S).shape == (0, len(ear.languages))
