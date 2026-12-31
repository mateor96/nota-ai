"""Which language is spoken when.

Whisper decodes in one language at a time and is told which. Told the wrong
one it does not fail, it translates, loops or skips: a ten-second English
question in a German conversation came back as the single word "Wir", twenty
seconds came back as a German paraphrase. So before the decode this module
works out where the language changes, and app/transcribe.py decodes every
stretch in its own language. For a recording in one language the answer is one
stretch, and the decode is the one it would have been without this module.

How it listens:

1. The audio is cut into PHRASES of a few seconds, each cut at the quietest
   spot around. Nothing below ever cuts anywhere else, so a change of language
   falls into a pause and not into a word.
2. Phrases are packed into WINDOWS of up to 10 s and the model is asked for the
   language of each. This is a quick look (see _Ear).
3. Windows it is not sure about, or that disagree with both neighbours, get a
   CLOSE look: the way Whisper itself detects a language, and if that does not
   settle it, phrase by phrase. So do windows next to a change of language.
4. _settle picks the most plausible course of languages. Changing takes
   evidence worth several seconds of clear speech, so loan words, a "sorry" or
   a noise do not start a new stretch.

Measured on 19 real recordings (12 hours, German and English); the numbers are
at the constants they decided.
"""
from __future__ import annotations

import logging
from typing import Callable, NamedTuple, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_whisper.audio import HOP_LENGTH, N_SAMPLES, SAMPLE_RATE, log_mel_spectrogram
from mlx_whisper.tokenizer import get_tokenizer
from mlx_whisper.transcribe import ModelHolder

logger = logging.getLogger(__name__)

# ── Phrases and windows ──────────────────────────────────────────────────────
_PHRASE_S = 5.0        # no phrase is longer
_WINDOW_S = 10.0       # ...and no window
_LOUDNESS_STEP_S = 0.01
_LOUDNESS_SPAN_S = 0.2  # a pause this long is what a cut looks for

# ── Listening ────────────────────────────────────────────────────────────────
_QUICK_S = 10          # seconds of audio the encoder is shown; see _Ear
_CLOSE_S = 30
_BATCH = 16
# Less detected speech than this in a window says nothing about its language.
_MIN_HEARD_S = 1.5
_SURE = 0.9
# Close looks cost about 0.19 s each. The limit is for the recording that stays
# unclear all the way through; what is not looked at closely keeps its quick
# result.
_MIN_CLOSE_LOOKS = 60
_MAX_CLOSE_SHARE = 0.5   # of the number of windows

# Where exactly the language changes: this many quiet spots in the two phrases
# around the change are tried.
_CUTS_TRIED = 6
_CUT_APART_S = 0.4
_CLEARLY_BETTER = 0.3    # in seconds of speech times log-probability; 0.25 to 0.5 do equally well

# ── Deciding ─────────────────────────────────────────────────────────────────
# A probability below this counts as this: one phrase the model is certain and
# wrong about must not outweigh everything around it.
_FLOOR = 0.05
# A passage in another language is taken as one from this much clear speech on.
_MIN_PASSAGE_S = 5.0
_SWITCH_COST = -np.log(_FLOOR) * _MIN_PASSAGE_S / 2     # paid going in and coming back
_MAX_LANGUAGES = 6

# Languages Whisper tells apart although they are one spoken language written
# in two ways. Going back and forth between them would change the spelling or
# even the script in the middle of a conversation, so the one heard more in a
# recording stands for all of its group.
_SAME_SPEECH = (("no", "nn"), ("hr", "sr", "bs"), ("hi", "ur"), ("id", "ms"))


class Stretch(NamedTuple):
    start: float
    end: float
    language: str


class _Unit(NamedTuple):
    """A run of phrases the model was asked about as one."""
    phrases: tuple[tuple[float, float], ...]
    speech: float                  # seconds of detected speech in it
    heard: Optional[np.ndarray]    # probability per language, None: nothing to go by

    @property
    def start(self) -> float:
        return self.phrases[0][0]

    @property
    def end(self) -> float:
        return self.phrases[-1][1]


def _power(audio: np.ndarray, start: float, end: float) -> np.ndarray:
    """Loudness (mean square) every _LOUDNESS_STEP_S, over _LOUDNESS_SPAN_S around it."""
    step = int(_LOUDNESS_STEP_S * SAMPLE_RATE)
    samples = np.asarray(audio[int(start * SAMPLE_RATE): int(end * SAMPLE_RATE)], dtype=np.float32)
    frames = len(samples) // step
    if frames == 0:
        return np.zeros(0, dtype=np.float32)
    span = int(_LOUDNESS_SPAN_S / _LOUDNESS_STEP_S)
    power = np.square(samples[: frames * step].reshape(frames, step)).mean(axis=1)
    return np.convolve(power, np.ones(span) / span, mode="full")[span // 2: span // 2 + frames]


def _quiet_spots(audio: np.ndarray, start: float, end: float) -> list[float]:
    """Where between `start` and `end` one could cut: the quietest spots, at
    least _CUT_APART_S from each other and from both ends."""
    power = _power(audio, start, end)
    apart = int(_CUT_APART_S / _LOUDNESS_STEP_S)
    free = np.zeros(len(power), dtype=bool)
    free[apart: len(power) - apart] = True
    spots: list[float] = []
    while len(spots) < _CUTS_TRIED and free.any():
        k = int(np.where(free, power, np.inf).argmin())
        spots.append(start + k * _LOUDNESS_STEP_S)
        free[max(0, k - apart): k + apart] = False
    return sorted(spots)


def _phrases(audio: np.ndarray, start: float, end: float) -> list[tuple[float, float]]:
    """[start, end] cut into pieces of at most _PHRASE_S, at quiet spots.

    Cut in two at the quietest spot of the middle half, over and over, until
    every piece is short enough. That keeps the pieces above a second, and cuts
    fast speech without pauses at its softest consonant.
    """
    power = _power(audio, start, end)
    frames, longest = len(power), int(_PHRASE_S / _LOUDNESS_STEP_S)
    if frames <= longest:
        return [(start, end)] if end > start else []

    cuts, open_pieces = [0, frames], [(0, frames)]
    while open_pieces:
        a, b = open_pieces.pop()
        if b - a <= longest:
            continue
        quarter = (b - a) // 4
        cut = a + quarter + int(np.argmin(power[a + quarter: b - quarter]))
        cuts.append(cut)
        open_pieces += [(a, cut), (cut, b)]
    edges = [start + c * _LOUDNESS_STEP_S for c in sorted(cuts)]
    edges[-1] = end
    return list(zip(edges, edges[1:]))


def _windows(phrases: Sequence[tuple[float, float]]) -> list[tuple[tuple[float, float], ...]]:
    """Consecutive phrases packed into windows of at most _WINDOW_S."""
    windows: list[list[tuple[float, float]]] = []
    for phrase in phrases:
        if windows and phrase[1] - windows[-1][0][0] <= _WINDOW_S:
            windows[-1].append(phrase)
        else:
            windows.append([phrase])
    return [tuple(w) for w in windows]


class _Ear:
    """Asks the Whisper model which language a piece of audio is in.

    The library only offers this for 30 s of audio, padding what is shorter,
    and running the encoder over 30 s takes 0.19 s (M5 Pro). Most of a
    recording does not need that: shown 10 s and nothing else, the encoder is
    done in 0.04 s, and on an hour of conversation in two languages it named
    the right one for every 10 s window that lies in one language. It does need
    the 10 s: with 5 s windows it was wrong for 11 %, with 3 s for 58 %, nearly
    always in favour of English. Short phrases therefore get the full 30 s,
    padded, where 5 s are enough to be right every time and 3 s for 96 %.
    """

    def __init__(self, audio: np.ndarray, model_path: str) -> None:
        self._model = ModelHolder.get_model(model_path, mx.float16)   # the one the decode uses
        tokenizer = get_tokenizer(self._model.is_multilingual, num_languages=self._model.num_languages)
        self._sot = tokenizer.sot
        self._tokens = mx.array(list(tokenizer.all_language_tokens))
        self.languages: tuple[str, ...] = tuple(tokenizer.all_language_codes)
        self._mel = log_mel_spectrogram(
            audio, n_mels=self._model.dims.n_mels, padding=N_SAMPLES).astype(mx.float16)
        self.close_looks = 0

    def listen(self, spans: Sequence[tuple[float, float]], shown_s: int,
               progress: Callable[[float], None] = lambda fraction: None) -> np.ndarray:
        """Probability of each language in each span, shape (spans, languages)."""
        if shown_s == _CLOSE_S:
            self.close_looks += len(spans)
        heard = [np.zeros((0, len(self.languages)), dtype=np.float32)]
        for i in range(0, len(spans), _BATCH):
            batch = mx.stack([self._shown(*span, shown_s) for span in spans[i: i + _BATCH]])
            heard.append(np.array(self._probabilities(batch)))
            progress(min(1.0, (i + _BATCH) / len(spans)))
        return np.concatenate(heard)

    def _shown(self, start: float, end: float, shown_s: int) -> mx.array:
        rate = SAMPLE_RATE // HOP_LENGTH
        length = shown_s * rate
        mel = self._mel[int(start * rate): int(end * rate)][:length]
        if mel.shape[0] < length:      # the mel of the silence appended to the file
            quiet = mx.broadcast_to(self._mel[-1:], (length - mel.shape[0], mel.shape[1]))
            mel = mx.concatenate([mel, quiet])
        return mel

    def _probabilities(self, mel: mx.array) -> mx.array:
        """mlx_whisper.decoding.detect_language, for audio of any length: the
        library's encoder insists on 30 s, though only the position table does."""
        encoder = self._model.encoder
        x = nn.gelu(encoder.conv1(mel))
        x = nn.gelu(encoder.conv2(x))
        x = x + encoder._positional_embedding[: x.shape[1]]
        for block in encoder.blocks:
            x, _, _ = block(x)
        start_tokens = mx.array([[self._sot]] * mel.shape[0])
        logits = self._model.logits(start_tokens, encoder.ln_post(x))[:, 0]
        return mx.softmax(logits[:, self._tokens].astype(mx.float32), axis=-1)


def _same_speech(languages: Sequence[str], total: np.ndarray) -> np.ndarray:
    """For each language the index of the one that stands for it, given how
    much of each was heard in the whole recording."""
    stands_for = np.arange(len(languages))
    for group in _SAME_SPEECH:
        members = [languages.index(code) for code in group if code in languages]
        if members:
            stands_for[members] = max(members, key=lambda i: total[i])
    return stands_for


def _settle(units: Sequence[_Unit]) -> list[int]:
    """The language index of every unit: the course through the recording with
    the most evidence, where each change of language has a price (Viterbi)."""
    evidence = [(u.speech, u.heard) for u in units if u.heard is not None]
    if not evidence:
        return [0] * len(units)
    total = sum(speech * heard for speech, heard in evidence)
    named = {int(heard.argmax()) for _, heard in evidence} | {int(total.argmax())}
    candidates = sorted(named, key=lambda i: -total[i])[:_MAX_LANGUAGES]

    score = np.zeros(len(candidates))
    came_from = []
    for unit in units:
        best = int(score.argmax())
        change = score[best] - _SWITCH_COST > score
        came_from.append(np.where(change, best, np.arange(len(candidates))))
        score = np.where(change, score[best] - _SWITCH_COST, score)
        if unit.heard is not None:
            score = score + unit.speech * np.log(np.maximum(unit.heard[candidates], _FLOOR))
    k = int(score.argmax())
    course = []
    for back in reversed(came_from):
        course.append(candidates[k])
        k = int(back[k])
    return course[::-1]


def _speech_in(regions: Sequence[tuple[float, float]], spans) -> list[float]:
    """Seconds of detected speech in each of `spans` (both in time order)."""
    out, first = [], 0
    for start, end in spans:
        while first < len(regions) and regions[first][1] <= start:
            first += 1
        speech, i = 0.0, first
        while i < len(regions) and regions[i][0] < end:
            speech += min(end, regions[i][1]) - max(start, regions[i][0])
            i += 1
        out.append(speech)
    return out


def _speech_each(regions: Sequence[tuple[float, float]], spans) -> list[float]:
    """_speech_in for spans in any order."""
    return [_speech_in(regions, [span])[0] for span in spans]


def _doubtful(units: Sequence[_Unit]) -> list[int]:
    """Windows whose quick result needs checking: not sure, or sure of
    something that neither the window before nor the one after says."""
    known = [i for i, u in enumerate(units) if u.heard is not None]
    says = [int(units[i].heard.argmax()) if units[i].heard.max() >= _SURE else None for i in known]
    return [i for k, i in enumerate(known)
            if says[k] is None or says[k] not in says[max(0, k - 1): k] + says[k + 1: k + 2]]


def _close_up(ear: _Ear, units: list[_Unit], indices: Sequence[int],
              regions: Sequence[tuple[float, float]], fold) -> list[_Unit]:
    """`units` with those at `indices` replaced by their phrases, each heard on its own."""
    phrases = [(p,) for i in indices for p in units[i].phrases]
    speech = _speech_in(regions, [p[0] for p in phrases])
    asked = [p[0] for p, s in zip(phrases, speech) if s > 0]
    answers = iter(fold(ear.listen(asked, _CLOSE_S)))
    fine = iter([_Unit(p, s, next(answers) if s > 0 else None) for p, s in zip(phrases, speech)])
    chosen = set(indices)
    return [new for i, unit in enumerate(units)
            for new in ([next(fine) for _ in unit.phrases] if i in chosen else [unit])]


def _exact_cut(ear: _Ear, audio: np.ndarray, before: _Unit, after: _Unit, languages: tuple[int, int],
               regions: Sequence[tuple[float, float]], fold) -> float:
    """Where between two phrases in different languages the change is.

    The phrases were cut by loudness alone, so the last words of the old
    language can be at the start of the new phrase, or the other way round. A
    cut is judged by how much of the wrong language it leaves on either side:
    0 is none at all, and the edge between the phrases stays unless it is
    clearly worse than that and one of the quiet spots around is clearly
    better. Measured on 54 changes between known voices: the edge alone is
    0.35 s off on average, this 0.23 s, and the best spot regardless of how
    little better it is, 0.36 s.
    """
    def judged(cuts: list[float]) -> list[float]:
        sides = [(before.start, c) for c in cuts] + [(c, after.end) for c in cuts]
        heard = np.log(np.maximum(fold(ear.listen(sides, _CLOSE_S)), 1e-6))
        speech = _speech_each(regions, sides)
        n = len(cuts)
        return [speech[k] * heard[k, languages[0]] + speech[n + k] * heard[n + k, languages[1]]
                for k in range(n)]

    edge = before.end
    as_it_is = judged([edge])[0]
    spots = _quiet_spots(audio, before.start, after.end) if as_it_is < -_CLEARLY_BETTER else []
    if not spots:
        return edge
    scores = judged(spots)
    best = int(np.argmax(scores))
    return spots[best] if scores[best] > as_it_is + _CLEARLY_BETTER else edge


def spoken(
    audio: np.ndarray, model_path: str, regions: Sequence[tuple[float, float]],
    start: float, end: float, progress: Callable[[float], None] = lambda fraction: None,
) -> list[Stretch]:
    """The languages spoken between `start` and `end`, in order and without
    gaps. `regions` is the detected speech (app/vad.py), sorted. Empty if there
    is nothing to go by."""
    ear = _Ear(audio, model_path)
    windows = _windows(_phrases(audio, start, end))
    speech = _speech_in(regions, [(w[0][0], w[-1][1]) for w in windows])
    asked = [i for i, s in enumerate(speech) if s >= _MIN_HEARD_S]
    if not asked:
        return []
    quick = ear.listen([(windows[i][0][0], windows[i][-1][1]) for i in asked], _QUICK_S, progress)

    stands_for = _same_speech(ear.languages, (quick * np.array([speech[i] for i in asked])[:, None]).sum(axis=0))

    def fold(heard: np.ndarray) -> np.ndarray:
        folded = np.zeros_like(heard)
        for i, representative in enumerate(stands_for):
            folded[:, representative] += heard[:, i]
        return folded

    answers = dict(zip(asked, fold(quick)))
    units = [_Unit(w, s, answers.get(i)) for i, (w, s) in enumerate(zip(windows, speech))]
    allowed = max(_MIN_CLOSE_LOOKS, int(_MAX_CLOSE_SHARE * len(windows)))

    # A second opinion on the doubtful windows, and where that is not clear
    # either, one for each phrase.
    doubtful = _doubtful(units)[:allowed]
    for i, heard in zip(doubtful, fold(ear.listen([(units[i].start, units[i].end) for i in doubtful], _CLOSE_S))):
        units[i] = units[i]._replace(heard=heard)
    unclear = [i for i in doubtful if units[i].heard.max() < _SURE]

    while True:
        room = allowed - ear.close_looks
        chosen = []
        for i in unclear:
            if len(units[i].phrases) > 1 and len(units[i].phrases) <= room:
                chosen.append(i)
                room -= len(units[i].phrases)
        if chosen:
            units = _close_up(ear, units, chosen, regions, fold)
        course = _settle(units)
        # A change is only as exact as the units it lies between: look at both
        # phrase by phrase, until every change lies between two phrases.
        unclear = sorted({j for i in range(1, len(units)) if course[i] != course[i - 1]
                          for j in (i - 1, i) if len(units[j].phrases) > 1})
        if not unclear or allowed - ear.close_looks < min(len(units[i].phrases) for i in unclear):
            break

    stretches: list[Stretch] = []
    for i, (unit, index) in enumerate(zip(units, course)):
        code = ear.languages[index]
        if stretches and stretches[-1].language == code:
            stretches[-1] = stretches[-1]._replace(end=unit.end)
            continue
        begins = unit.start
        if stretches:
            begins = _exact_cut(ear, audio, units[i - 1], unit, (course[i - 1], index), regions, fold)
            stretches[-1] = stretches[-1]._replace(end=begins)
        stretches.append(Stretch(begins, unit.end, code))
    logger.info("Languages: %s (%d windows, %d close looks)",
                ", ".join(f"{s.language} {s.start:.1f}-{s.end:.1f}s" for s in stretches),
                len(asked), ear.close_looks)
    return stretches


def main_language(stretches: Sequence[Stretch], regions: Sequence[tuple[float, float]]) -> Optional[str]:
    """The language with the most speech in it."""
    spoken_s: dict[str, float] = {}
    for stretch, speech in zip(stretches, _speech_in(regions, [s[:2] for s in stretches])):
        spoken_s[stretch.language] = spoken_s.get(stretch.language, 0.0) + speech
    return max(spoken_s, key=spoken_s.get) if spoken_s else None
