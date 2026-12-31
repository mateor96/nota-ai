"""Whole-file mlx-whisper transcription.

An earlier version sliced the audio into VAD speech windows and transcribed each
window in isolation, to stop Whisper hallucinating filler over silence. It fixed
the silence case but broke normal speech: each window was decoded without the
surrounding context (`condition_on_previous_text=False`), so Whisper lost the
thread and mis-heard words a continuous pass gets right ("Reviews"->"Videos",
"Human"->"Jury"), and sentences were shredded at window boundaries.

Whisper's coherence comes from decoding the audio continuously and feeding each
segment's decoded text as the prompt for the next - so we hand it the whole file
in one pass. A light per-segment confidence filter drops what comes back as
compressed gibberish, and what the decoder itself gave up on.

`hallucination_silence_threshold` is deliberately NOT used. It was meant to let
the continuous decode skip silence, but measured on real recordings it deleted
speech instead: it discards the last <= 2 s of a window whenever the decoder's
word timings leave a gap there (4 to 22 s of speech per recording), and its
"anomaly" path jumps over whole stretches (almost half a minute of talk in one
jump).

Three VAD-derived guards sit around the single pass. All need the speech regions
the pipeline computes (`speech_regions=`), none fragments the decode, and all
are no-ops without regions.

1. The START and END of the one continuous decode are placed at the detected
   speech, so it never walks through minutes of dead air. Whisper captions dead
   air, and `condition_on_previous_text` turns that caption into a
   self-reinforcing prompt that overwrites the REAL speech that follows.
2. Such a loop is detected after the fact - it is a property of the SEQUENCE of
   segments, invisible to any per-segment gate - and just the affected span is
   re-decoded from the point VAD says speech actually resumes.
3. A coverage guard looks for the opposite failure: stretches VAD calls speech
   for which the transcript has no words at all. With previous text carried
   over, the decoder now and then answers a 30 s window of talk with a single
   word, or with garbage the confidence filter then drops, and moves on; a
   minute of conversation is silently missing. Each such stretch is re-decoded
   on its own, without the text that preceded it, and the result is inserted
   into the hole.

Guards 2 and 3 never delete: when a re-decode does not come back clean, the
transcript stays as the confidence filter left the first pass, and guard 3
only ever adds words where there were none.

Together with a constant gain in place of loudnorm (app/pipeline.py), dropping
that threshold and adding guard 3 took the speech left without words from
24-187 s per recording to 5-48 s on the five recordings this was measured on.

Two runs of the same file give the same text: Whisper's temperature fallback
samples, and here it samples from a key chain that starts over with every
transcription (see _seeded_sampler).

The owner's glossary, if there is one, is put in front of the prompt of every
decode window - the first pass and the re-decodes of guards 2 and 3 alike (see
_decode_with_glossary). Segments that come back as nothing but a recital of
that glossary are dropped (see _without_glossary_echo). Without a glossary no
decode is touched and nothing is dropped.

A decode is in one language, a conversation need not be. With speech regions
to go by, app/language.py finds where the language changes and every stretch is
decoded in its own: one continuous pass with its own guards, exactly as
described above, only shorter (see _transcribe_stretches). A recording in one
language is one stretch, and nothing about its decode is different.
"""
from __future__ import annotations

import dataclasses
import logging
import re
import sys
import threading
from contextlib import contextmanager
from typing import Callable, Iterator, NamedTuple, Optional, Sequence

import mlx.core as mx
import mlx_whisper
import mlx_whisper.decoding as _mw_decoding
import mlx_whisper.transcribe  # noqa: F401 - makes sure the submodule is in sys.modules
import mlx_whisper.whisper as _mw_whisper
from mlx_whisper.audio import SAMPLE_RATE, load_audio
from mlx_whisper.tokenizer import get_tokenizer

from . import language as spoken_language
from .language import Stretch

logger = logging.getLogger(__name__)

# `mlx_whisper/__init__.py` rebinds the name `transcribe` to the function, so
# `mlx_whisper.transcribe` is NOT the submodule. The progress hook below needs
# the module object itself, and sys.modules is the only place that has it.
_mw_module = sys.modules["mlx_whisper.transcribe"]

# large-v3-turbo. We tried the full large-v3 MLX build for higher accuracy, but
# that conversion is unreliable on real recordings — on some audio it collapses
# into lowercase, unpunctuated, repeated-word garbage ("die die die videos...")
# where turbo stays clean and correct. turbo is the consistent choice; the text
# quality comes from decoding the whole file continuously (see below), not the model.
DEFAULT_MODEL = "mlx-community/whisper-large-v3-turbo"

# Per-segment confidence gate — drops residual hallucination on noise/silence.
# Conservative so real (quiet) speech is kept.
#
# NOTE: _MAX_NO_SPEECH_PROB is effectively inert on large-v3-turbo. Measured:
# 30 s of digital silence decodes to " Vielen Dank." with no_speech_prob
# 1.5e-10 and avg_logprob -0.278, so neither this gate nor mlx_whisper's own
# no_speech_threshold=0.6 (transcribe.py L302-315) ever fires. Do not try to
# fix hallucination by tuning it. Kept because it costs nothing and would work
# if the model is ever swapped.
_MAX_NO_SPEECH_PROB = 0.85
# High ratio == repetitive gibberish WITHIN one segment. It cannot see a
# repetition LOOP: "Vielen Dank." has compression_ratio 0.60 — each segment is
# individually innocent and only the sequence is pathological. That is what
# _repetition_run below is for.
_MAX_COMPRESSION_RATIO = 2.4
# Whisper's own "this window failed" threshold (mlx_whisper's logprob_threshold).
# A window under it is decoded again at rising temperature, and when it is
# still under it at the last one, 1.0, that attempt is returned anyway - so a
# segment below this value is, by construction, one the decoder gave up on.
# Sampled at temperature 1.0 it is varied nonsense in several languages whose
# compression ratio is unremarkable (0.5 to 1.5), so the gate above lets it
# through. Measured over 74 runs of five recordings: 9 windows came back
# that way, at -1.2 to -4.6. Seven were such nonsense (up to 78 words in one
# window), two a stock phrase over silence; none was speech. Every other
# segment, 61,000 of them, was at -1.0 or above.
# Dropping the window leaves a hole where VAD has speech, which the coverage
# guard below re-decodes from scratch.
# A log-probability of NaN is let through: Whisper skips its own checks on such
# a window, and where that happened the text was ordinary.
_MIN_AVG_LOGPROB = -1.0

# Decode params. condition_on_previous_text=True (Whisper's default) is what
# carries context across the file and keeps transcription coherent — the earlier
# code disabled it and that was the main quality regression.
# No hallucination_silence_threshold: see the module docstring. Do not add it
# back without re-measuring speech lost per recording.
_DECODE = dict(
    word_timestamps=True,
    condition_on_previous_text=True,
)

# ── Seeded sampling ──────────────────────────────────────────────────────────
# When a window fails Whisper's compression / log-probability checks it is
# decoded again at temperature 0.2, 0.4, ... - by sampling. mlx_whisper's
# sampler cannot be seeded from outside: it is wrapped in mx.compile, which
# freezes the random key it was traced with. Measured on mlx-whisper 0.4.3: the
# same logits give the same "sample" on every call, mx.random.seed() changes
# nothing once the function has been traced, and the frozen key depends on
# everything that touched the random state before the first fallback of the
# process (it starts out differently on every launch; loading the model draws
# from it). So what a fallback window came out as depended on the server
# launch, not on the file: one recording came out with 3767 words in one
# launch and 3886 in the next.
#
# During a transcription started here, the sampler below is used instead. It
# draws with an explicit key chain that starts at _SEED for every file and
# lives in a thread-local, so a file decodes the same way whatever ran before
# it and whatever is decoding beside it on another thread. Any other caller of
# mlx_whisper gets the library's own sampler, untouched.
_SEED = 0
_sampling = threading.local()
_library_sampler = getattr(_mw_decoding, "categorical", None)


def _seeded_sampler(logits, temp):
    key = getattr(_sampling, "key", None)
    if key is None:
        return _library_sampler(logits, temp)
    _sampling.key, draw = mx.random.split(key)
    return mx.random.categorical(logits / temp, key=draw)


if _library_sampler is not None:
    _mw_decoding.categorical = _seeded_sampler
else:   # a different mlx_whisper: transcription works, repeatability is not ensured
    logger.warning("mlx_whisper.decoding has no `categorical`; sampling is not seeded")


# ── Glossary context in every window ─────────────────────────────────────────
# The owner's glossary (names, products, jargon) is given to Whisper as prompt
# text. mlx_whisper's `initial_prompt` cannot do that job: it is put in front
# of the running transcript, and the decoder is only ever shown the LAST 223
# tokens of that (n_text_ctx // 2 - 1), so after the first window or two the
# vocabulary has scrolled out; a window that needed a high fallback
# temperature also resets the running text, and the prompt with it.
#
# openai-whisper has `carry_initial_prompt` for this; mlx-whisper 0.4.3 has no
# such option. So the one call every window is decoded through, Whisper.decode,
# is wrapped. During a transcription that has a glossary, the terms are put in
# front of whatever prompt the library built, and the running text gets the
# rest of the 223 tokens. Like the sampler above, the wrapper looks at a
# thread-local: any other caller of mlx_whisper, and a transcription without a
# glossary, goes straight through to the library's own decode with its
# arguments untouched.
#
# Measured with this code and an 18-term glossary (75 tokens), three runs each
# way per recording. On a 27-minute recording with 13 places known to be
# mis-heard, 3 came out right without the glossary and 11 with it (an earlier
# measurement with the same terms as `initial_prompt` only: 4). Over the 15
# runs on five recordings, a term appeared 74 times where the decode without
# glossary does not have it, and every time that decode has a similar-sounding
# wrong form there; no term it had written was lost. Speech left without
# words stayed the same (24 s per run either way).
#
# Budget. Every glossary token is one token less of running text, and the
# running text is what keeps the decode coherent (see the module docstring).
# Terms are taken in the order given - the pipeline passes them in the order
# they were added - until the next one would not fit; the rest are left out
# of the prompt (glossary_fit() tells the UI how many made it).
# The budget is held at what was measured clean, not at what would fit. The
# same recordings with the glossary filled up to 105 tokens (invented extra
# terms) kept the 11 of 13, but in one of 15 runs a real term replaced an
# unrelated word, and the longest recording got more words over silence (194
# per run, against 168 without a glossary and 149 with the 18 terms). Do not
# raise this without re-measuring both.
_GLOSSARY_MAX_TOKENS = 80
_glossary = threading.local()
_library_decode = getattr(_mw_whisper.Whisper, "decode", None)


def _fit_glossary(terms: Sequence[str], encode: Callable[[str], list]) -> tuple[list, int]:
    """Prompt tokens for the leading terms that fit the budget, and how many
    of `terms` that is.

    The text is the terms as a comma-separated list closed by a full stop, the
    form the measurement used, with the leading space the library gives an
    initial prompt.
    """
    tokens: list = []
    taken: list[str] = []
    used = 0
    for index, term in enumerate(terms):
        term = " ".join(str(term).split())
        if term:
            candidate = encode(" " + ", ".join(taken + [term]) + ".")
            if len(candidate) > _GLOSSARY_MAX_TOKENS:
                break
            taken.append(term)
            tokens = list(candidate)
        used = index + 1
    return tokens, used


def glossary_fit(terms: Sequence[str]) -> dict:
    """How much of a glossary reaches the decoder: {"sent", "tokens", "max_tokens"}.

    `sent` counts from the front of `terms`. Ordinary text is encoded the same
    way by every multilingual Whisper tokenizer (the variants differ in their
    special tokens only), so this needs no model.
    """
    tokens, used = _fit_glossary(terms, get_tokenizer(True, num_languages=100).encode)
    return {"sent": used, "tokens": len(tokens), "max_tokens": _GLOSSARY_MAX_TOKENS}


def _decode_with_glossary(model, mel, *args, **kwargs):
    """Whisper.decode, with the glossary in front of the window's prompt."""
    terms = getattr(_glossary, "terms", None)
    if not terms:
        return _library_decode(model, mel, *args, **kwargs)
    options = args[0] if args else kwargs.pop("options", None)
    if options is None:
        options = _mw_decoding.DecodingOptions()
    if kwargs:
        options = dataclasses.replace(options, **kwargs)
    tokenizer = get_tokenizer(
        model.is_multilingual, num_languages=model.num_languages,
        language=options.language, task=options.task,
    )
    # Encoded once per transcription and tokenizer, not once per window.
    key = (model.is_multilingual, model.num_languages)
    cache = _glossary.__dict__.setdefault("lead", {})
    lead = cache.get(key)
    if lead is None:
        lead, used = _fit_glossary(terms, tokenizer.encode)
        cache[key] = lead
        logger.info("Glossary: %d of %d term(s) in the decoder prompt (%d tokens)",
                    used, len(terms), len(lead))
    history = options.prompt or []
    if isinstance(history, str):          # the library accepts text here as well
        history = tokenizer.encode(" " + history.strip())
    # What the decoder keeps of a prompt is its last n_text_ctx // 2 - 1
    # tokens. The glossary comes first and the newest running text fills the
    # rest, so the total is exactly what the decoder will use.
    room = model.dims.n_text_ctx // 2 - 1 - len(lead)
    prompt = list(lead) + (list(history)[-room:] if room > 0 else [])
    return _library_decode(model, mel, dataclasses.replace(options, prompt=prompt))


if _library_decode is not None:
    _mw_whisper.Whisper.decode = _decode_with_glossary
else:   # a different mlx_whisper: transcription works, the glossary is not applied
    logger.warning("mlx_whisper's Whisper has no `decode`; the glossary will not reach the decoder")


# ── Glossary echo ────────────────────────────────────────────────────────────
# The price of the glossary prompt. Over a window without speech Whisper falls
# back on what it has been shown, and when the running text is empty - the
# first window of a decode, the window after a high-temperature fallback, and
# every re-decode of guard 3, which starts without previous text on purpose -
# all it has been shown is the glossary. It then writes the glossary: "Term A,
# Term B." or the whole list, at temperature 0 and a log-probability around
# -0.2, so none of the confidence gates sees anything wrong.
#
# Measured with invented glossaries of 3 to 18 terms on 45 to 90 s of noise,
# tones or silence: the transcript was such a recital in 6 of 13 combinations
# (a stock phrase like "Thank you." in the others, which is what all of them
# give without a glossary), and with a one-term glossary in 4 of 4. In
# recordings that contain speech it did not happen: none of the 14,096 segments
# the decoder returned in 30 runs of five real recordings with a glossary was
# made of glossary terms only, and none of the synthetic speech-noise-speech
# files produced one.
#
# So the rule is narrow: two or more glossary terms with nothing else - in one
# segment, or in segments that follow one another - are the prompt coming back
# and are dropped. Next to one another counts because the echo comes once per
# window: with a short glossary it is one term per segment, the same one again
# 30 s later ("Zephyrine Tharvald. Zephyrine Tharvald." was the whole
# transcript of 45 s of noise). It matters most in guard 3, whose floors
# (_COVER_MIN_WORDS, _COVER_MIN_RATE) were set against a two-word stock
# phrase; a recited glossary has enough words to pass them and would be
# inserted as speech.
# A lone segment that is ONE glossary term, with other text before and after
# it, is kept: a person answering with a name looks exactly like that. Nor is
# an echo caught that trails off into other words (seen once, at the last
# fallback temperature).
_ECHO_MIN_TERMS = 2


def _echo_words(text: str) -> tuple[str, ...]:
    return tuple(_NON_WORD.sub(" ", text.casefold()).split())


def _glossary_terms_only(text: str) -> int:
    """How many glossary terms `text` is, if it is nothing else: the fewest
    terms of the glossary this thread is decoding with that spell it out.
    0 if it holds any other word, or is empty, or no glossary is active."""
    terms = getattr(_glossary, "echo", None)
    if not terms:
        return 0
    words = _echo_words(text)
    # fewest[i]: the smallest number of terms that spell out words[:i].
    fewest: list[Optional[int]] = [0] + [None] * len(words)
    for i in range(len(words)):
        if fewest[i] is None:
            continue
        for term in terms:
            j = i + len(term)
            if words[i:j] == term and (fewest[j] is None or fewest[j] > fewest[i] + 1):
                fewest[j] = fewest[i] + 1
    return fewest[-1] or 0


def _without_glossary_echo(segments: list[dict]) -> list[dict]:
    """`segments` without the runs of them that only recite the glossary."""
    if not getattr(_glossary, "echo", None):
        return segments
    counts = [_glossary_terms_only(seg.get("text", "")) for seg in segments]
    kept: list[dict] = []
    i = 0
    while i < len(segments):
        j = i
        while j < len(segments) and counts[j]:
            j += 1
        if j == i:                                  # ordinary text
            kept.append(segments[i])
            i += 1
            continue
        if sum(counts[i:j]) < _ECHO_MIN_TERMS:      # one term, once
            kept.extend(segments[i:j])
        i = j
    if len(kept) != len(segments):
        logger.warning("Dropped %d segment(s) that only recite the glossary",
                       len(segments) - len(kept))
    return kept


# With speech regions, app/language.py listens to the whole recording. This is
# for when there are none - a recording under a minute has no VAD - or when that
# fails: one probe, from a window in the MIDDLE of the recording, not the
# first 30s that mlx-whisper would use by default. Openings are often greetings
# ("Hi", "hey", "good morning") that skew auto-detect to the wrong language — and
# with language unset for the whole-file pass, one wrong guess makes Whisper
# transcribe (really: translate) the entire German recording into English.
_LANG_PROBE_S = 30.0
# With less speech than this in it, the window moves to where there is more: a
# probe over a pause gives an arbitrary language, usually English.
_LANG_PROBE_MIN_SPEECH_S = 10.0

# ── Layer 1: VAD-gated decode span ───────────────────────────────────────────
_CLIP_PAD_S   = 1.0    # run-up kept before the first / after the last word
_MIN_TRIM_S   = 30.0   # only trim an end carrying at least this much dead air
_MIN_SPEECH_S = 5.0    # a shorter total span than this is a VAD artifact
# ...and neither is a span that is a negligible fraction of the recording. VAD
# under-detection (music/singing, a badly degraded phone leg) can return one
# plausible-looking short region on a 27-minute file; clipping to it would throw
# the whole recording away silently. The clip is an optimization, never
# load-bearing, so an implausibly small one is refused outright.
_MIN_SPEECH_FRACTION = 0.10

# ── Layer 2: silence-seeded repetition repair ────────────────────────────────
_REPEAT_MIN_SEGMENTS = 6      # consecutive segments drawn from <= 2 texts
_REPEAT_MIN_SECONDS  = 20.0   # ...and spanning at least this much audio
_REPEAT_MAX_CHARS    = 60     # loops are short stock phrases, not sentences
_REPEAT_MAX_DISTINCT = 2      # covers "A A A A" and "A B A B" cycles
_MIN_SEED_SILENCE_S  = 10.0   # dead air at the run's head to call it seeded
_RESUME_BACKOFF_S    = 1.0    # re-decode a beat before the recovered speech
_MAX_REPAIRS         = 2      # bounded: at most this many runs repaired

# ── Layer 3: coverage guard ──────────────────────────────────────────────────
# The numbers come from replaying real recordings and re-decoding every stretch
# of detected speech that had come back without words (about 60 of them):
#  - from 3 s of speech upward a re-decode regularly brought back a sentence
#    that fits between its neighbours; below that, holes are mostly laughter,
#    breathing and timing slack between Whisper's word times and VAD's.
#  - Pauses inside one skipped stretch were up to 5 s long, while the isolated
#    blips VAD reports inside long silences lay 29 s or more apart.
#  - Re-decodes that recovered speech had 6 or more words at 1.5 to 3.8 words
#    per second of speech. The ones that were hallucinations over noise were
#    the two-word stock phrase ("Vielen Dank.") at up to 0.65 words per second.
#    The floors below sit between the two groups.
_COVER_MIN_SPEECH_S  = 3.0    # detected speech, with no words, to re-decode a span
_COVER_BRIDGE_S      = 5.0    # speech regions closer than this are one span
_COVER_PAD_S         = 0.5    # run-up / run-out around the speech, inside the hole
_COVER_MIN_WORDS     = 5      # a re-decode must bring at least this many words
_COVER_MIN_RATE      = 1.0    # ...and this many per second of speech in the span
# Cost bound. A re-decode of a short span takes about half a second; the limits
# are there for the file where the first pass went badly wrong.
_COVER_MAX_REDECODES = 12
_COVER_MAX_SHARE     = 0.15   # of the first pass's audio, re-decoded at most
_COVER_MIN_BUDGET_S  = 90.0   # ...but always enough for a few 30 s windows

# ── The end of a stretch ─────────────────────────────────────────────────────
# mlx_whisper decodes a clip to its very end: what is left behind the last word
# becomes a window of its own, a second or two padded with silence, and the
# decoder likes to fill it with the sentence before or a stock phrase. At the
# end of a file that is rare enough; with several stretches there is such an
# end at every change of language. Seen on real ones: the last sentence once
# more, nine words over half a second of speech; and two windows in a row, of
# random syllables and "Vielen Dank.", in the last 0.4 s. Nobody talks that
# fast, so more words than this for the speech in such a remainder were not said.
_REMAINDER_S = 5.0          # a last window shorter than this is a remainder
_MIN_SPEECH_PER_WORD_S = 0.1
_REPEATED_WORDS = 4         # ...nor is it said if it repeats this much or more word for word

# ── Progress ─────────────────────────────────────────────────────────────────
# Share of the caller's 0..1 progress given to the main pass. The rest is held
# back for the re-decodes of layers 2 and 3, whose size is only known once the
# main pass is over; without the reserve the bar would reach the end and then
# sit there while they run.
_PROGRESS_LISTEN = 0.08   # finding the languages, when it has to be done
_PROGRESS_MAIN   = 0.90
_PROGRESS_REPAIR = 0.95   # layer 2 ends here, layer 3 takes it to 1.0
_FRAMES_PER_SECOND = 100  # mel frames; the unit mlx_whisper's progress bar counts

_NON_WORD = re.compile(r"[^\w]+", re.UNICODE)


# ── Decode progress ──────────────────────────────────────────────────────────
# mlx_whisper offers no progress callback, but it advances a tqdm bar by the
# mel frames each 30 s window consumed. While a decode is being watched, the
# name `tqdm` in mlx_whisper.transcribe's globals points at a shim instead of
# the tqdm module. Three things keep that from leaking:
#   - only that one module's global is touched, never the tqdm package itself,
#     so every other tqdm user (huggingface_hub downloads, pyannote) is
#     unaffected;
#   - the shim hands out a counting bar only on a thread that asked for one -
#     the listener lives in a thread-local - so two jobs decoding at the same
#     time each see their own frames, and any other caller of
#     mlx_whisper.transcribe gets a real tqdm bar exactly as before;
#   - the shim is installed when the first watched decode starts and removed
#     when the last one ends.
_frame_listener = threading.local()
_shim_lock = threading.Lock()
_shim_users = 0


class _FrameBar:
    """What mlx_whisper drives in place of a tqdm bar during a watched decode."""

    def __init__(self, listener: Callable[[int], None]) -> None:
        self._listener = listener

    def __enter__(self) -> "_FrameBar":
        return self

    def __exit__(self, *exc) -> bool:
        return False

    def update(self, n: int = 1) -> None:
        self._listener(n)

    def close(self) -> None:
        pass


class _TqdmShim:
    """Stands in for the `tqdm` module inside mlx_whisper.transcribe."""

    def __init__(self, real) -> None:
        self.real = real

    def tqdm(self, *args, **kwargs):
        listener = getattr(_frame_listener, "fn", None)
        if listener is None:
            return self.real.tqdm(*args, **kwargs)
        return _FrameBar(listener)

    def __getattr__(self, name: str):
        return getattr(self.real, name)


@contextmanager
def _frames_reported_to(listener: Callable[[int], None]) -> Iterator[None]:
    """Send the frame counts of mlx_whisper decodes on THIS thread to `listener`."""
    global _shim_users
    if not hasattr(_mw_module, "tqdm"):   # a different mlx_whisper: no progress, no harm
        yield
        return
    with _shim_lock:
        if _shim_users == 0:
            _mw_module.tqdm = _TqdmShim(_mw_module.tqdm)
        _shim_users += 1
    previous = getattr(_frame_listener, "fn", None)
    _frame_listener.fn = listener
    try:
        yield
    finally:
        _frame_listener.fn = previous
        with _shim_lock:
            _shim_users -= 1
            if _shim_users == 0:
                _mw_module.tqdm = _mw_module.tqdm.real


class _Progress:
    """Turns decoded frames into one 0..1 fraction that only ever grows."""

    def __init__(self, callback: Optional[Callable[[float], None]]) -> None:
        self._callback = callback
        self._fraction = 0.0
        self.bounds = (0.0, 1.0)

    @contextmanager
    def share(self, lo: float, hi: float) -> Iterator[None]:
        """What is reported inside as 0..1 is the stretch from lo to hi outside."""
        previous = self.bounds
        self.bounds = (lo, hi)
        try:
            yield
        finally:
            self.bounds = previous

    def at(self, fraction: float) -> None:
        lo, hi = self.bounds
        fraction = lo + (hi - lo) * min(fraction, 1.0)
        if self._callback is None or fraction <= self._fraction:
            return
        self._fraction = fraction
        try:
            self._callback(fraction)
        except Exception:
            # Progress is cosmetic: a listener that breaks must not cost the
            # decode it is watching.
            logger.debug("Progress callback failed", exc_info=True)

    @contextmanager
    def decode(self, lo: float, hi: float, seconds: float) -> Iterator[None]:
        """Report a decode of `seconds` of audio as the stretch from lo to hi."""
        if self._callback is None:
            yield
            return
        total = max(seconds * _FRAMES_PER_SECOND, 1.0)
        done = 0

        def listener(frames: int) -> None:
            nonlocal done
            done += frames
            self.at(lo + (hi - lo) * min(done / total, 1.0))

        with _frames_reported_to(listener):
            yield
        self.at(hi)


def _clip_timestamps(
    regions: Optional[list[tuple[float, float]]], duration: float
) -> Optional[list[float]]:
    """ONE clip spanning the detected speech, or None to decode the whole file.

    One clip only. mlx_whisper honours `seek_clips[0][0]` (transcribe.py L248)
    and the clip end (L286, L290), but the loop at L285 binds seek_clip_start
    without ever reading it and never advances clip_idx, so every LATER clip
    start is ignored and the gaps between clips are decoded anyway. Multi-clip
    gap-skipping would look like it worked while doing nothing.
    """
    if not regions or duration <= 0.0:
        return None
    start = max(0.0, min(regions[0][0], duration) - _CLIP_PAD_S)
    end = min(duration, max(regions[-1][1], 0.0) + _CLIP_PAD_S)
    if end - start < max(_MIN_SPEECH_S, _MIN_SPEECH_FRACTION * duration):
        return None                      # distrust VAD; decode everything
    if start < _MIN_TRIM_S:
        start = 0.0                      # not enough dead air to be worth it
    if duration - end < _MIN_TRIM_S:
        end = duration
    if start <= 0.0 and end >= duration:
        return None                      # nothing to trim — pass no clip at all
    return [start, end]


def _key(seg: dict) -> str:
    """Normalized comparison key: 'Vielen Dank.' == 'vielen dank!' == ' Vielen  Dank '."""
    return _NON_WORD.sub(" ", seg.get("text", "").lower()).strip()


def _repetition_run(
    segments: list[dict], declined: frozenset[float] = frozenset()
) -> Optional[tuple[int, int]]:
    """Longest maximal run of consecutive segments that is a repetition loop.

    Returns a half-open [i, j) index range, or None. A run qualifies when it is
    at least _REPEAT_MIN_SEGMENTS long, spans at least _REPEAT_MIN_SECONDS,
    draws on at most _REPEAT_MAX_DISTINCT distinct short keys, and actually
    repeats (fewer distinct keys than segments).

    `declined` holds the segment start times of runs the repair has already
    given up on. A declined segment is skipped together with its same-text
    neighbours: walking past only the first one would re-find the very same
    loop starting one segment later and burn the repair budget on it.
    """
    keys = [_key(s) for s in segments]
    best = None
    i, n = 0, len(keys)
    while i < n:
        if segments[i]["start"] in declined:
            declined_key = keys[i]
            i += 1
            while i < n and keys[i] == declined_key:
                i += 1
            continue
        if not keys[i] or len(keys[i]) > _REPEAT_MAX_CHARS:
            i += 1
            continue
        distinct, j = {keys[i]}, i + 1
        while (j < n and keys[j] and len(keys[j]) <= _REPEAT_MAX_CHARS
               and segments[j]["start"] not in declined
               and len(distinct | {keys[j]}) <= _REPEAT_MAX_DISTINCT):
            distinct.add(keys[j])
            j += 1
        span = segments[j - 1]["end"] - segments[i]["start"]
        if (j - i >= _REPEAT_MIN_SEGMENTS and len(distinct) < j - i
                and span >= _REPEAT_MIN_SECONDS
                and (best is None or j - i > best[1] - best[0])):
            best = (i, j)
        i = max(j, i + 1)
    return best


def _resume_after_silence(
    regions: list[tuple[float, float]], loop_start: float, loop_end: float
) -> Optional[float]:
    """When real speech resumes inside a repetition run, or None.

    The answer is the start of the speech region that follows the WIDEST stretch
    of dead air inside the run — NOT simply the first region at/after
    `loop_start`. The loop is seeded by dead air but does not stop when speech
    returns, so the run routinely opens with something VAD calls speech: a
    single spurious blip inside the boosted-noise intro, or a real "test, test"
    before the meeting starts. Anchoring on the first region would read those as
    "the run sits on speech" and abandon the repair on exactly the files it
    exists for.

    None means the run contains no long enough silence anywhere — the audio
    genuinely repeats (a chant, a repeated PA announcement, a stuck
    backchannel) and pass 1 was right. This one check replaces a whole
    speculative unconditioned probe pass: it is cheaper, and it is a stronger
    signal than re-decoding and hoping the repetition fails to reproduce.

    `regions` is sorted and merged (vad.detect_speech uses Timeline.support()).
    """
    best_start, best_gap = None, 0.0
    cursor = loop_start                  # end of the speech seen so far
    for s, e in regions:
        if e <= loop_start:
            continue
        if s >= loop_end:
            break                        # past the run — sorted, so we're done
        if s - cursor > best_gap:
            best_gap, best_start = s - cursor, s
        cursor = max(cursor, e)
    if best_start is None or best_gap < _MIN_SEED_SILENCE_S:
        return None                      # the run sits on continuous speech
    return best_start


def _overlaps_speech(seg: dict, regions: list[tuple[float, float]]) -> bool:
    """True if VAD calls any part of this segment's span speech."""
    return any(e > seg["start"] and s < seg["end"] for s, e in regions)


def _repair_repetition_loops(
    audio, decode_end: float, model: str, language: Optional[str],
    segments: list[dict], regions: Optional[list[tuple[float, float]]],
    decode_kwargs: dict, report: Optional[_Progress] = None,
) -> list[dict]:
    """Replace silence-seeded repetition loops with a clean re-decode.

    Never deletes real speech. Every failure path returns the pass-1 segments
    unchanged, so the worst case is the status quo for that file; and on the
    success path the only pass-1 segments dropped are the ones the re-decode
    covers plus, ahead of it, the ones VAD says sit on dead air. A run can open
    on a short REAL utterance (_REPEAT_MAX_DISTINCT allows one distinct short
    key beside the loop key), so the head of the run is filtered, not assumed
    to be hallucination. `decode_kwargs` carries
    condition_on_previous_text=True and word_timestamps=True — the repair span
    is decoded as ONE continuous conditioned clip, not per window. The only
    context it lacks is context from before `resume`, which is silence and
    hallucination: worthless context.
    """
    if not regions:
        return segments                   # no VAD -> no locator, no guard
    report = report or _Progress(None)
    share = (_PROGRESS_REPAIR - _PROGRESS_MAIN) / _MAX_REPAIRS
    declined: set[float] = set()

    def _decline(run_segments: list[dict]) -> None:
        # Decline the WHOLE run, not just its first segment, so the next
        # _repetition_run call cannot hand back the same loop shifted by one.
        declined.update(seg["start"] for seg in run_segments)

    for attempt in range(_MAX_REPAIRS):
        run = _repetition_run(segments, frozenset(declined))
        if run is None:
            return segments
        i, j = run
        loop_start, loop_end = segments[i]["start"], segments[j - 1]["end"]
        resume = _resume_after_silence(regions, loop_start, loop_end)
        if resume is None:
            logger.info(
                "Repetition run %.1f-%.1fs sits on detected speech - keeping it",
                loop_start, loop_end)
            _decline(segments[i:j])
            continue
        start = max(loop_start, resume - _RESUME_BACKOFF_S)
        # Snap the clip end to an existing pass-1 segment boundary (a pause), so
        # pad_or_trim's mel zero-padding on the clip's last window lands in a
        # gap rather than mid-sentence. `decode_end` is Layer 1's clip end, not
        # the file duration: a run reaching the last pass-1 segment must not
        # send the re-decode back through the tail dead air Layer 1 excluded.
        end = segments[j]["start"] if j < len(segments) else decode_end
        if end - start < _MIN_SPEECH_S:
            _decline(segments[i:j])
            continue
        logger.warning(
            "Repetition loop: %d segments, %.1f-%.1fs (%r) - re-decoding %.1f-%.1fs",
            j - i, loop_start, loop_end,
            segments[i].get("text", "").strip(), start, end)
        try:
            with report.decode(_PROGRESS_MAIN + attempt * share,
                               _PROGRESS_MAIN + (attempt + 1) * share, end - start):
                fixed = mlx_whisper.transcribe(
                    audio, path_or_hf_repo=model, language=language,
                    clip_timestamps=[start, end], **decode_kwargs,
                )
        except Exception:
            # A usable pass-1 transcript already exists; a failed repair of it
            # must not fail the job.
            logger.warning("Re-decode of %.1f-%.1fs failed - keeping the original",
                           start, end, exc_info=True)
            _decline(segments[i:j])
            continue
        kept = [s for s in fixed.get("segments", [])
                if _keep_segment(s) and s["start"] < end]
        if not kept or _repetition_run(kept) is not None:
            logger.warning(
                "Re-decode of %.1f-%.1fs did not recover - keeping the original",
                start, end)
            _decline(segments[i:j])
            continue
        # The re-decode only covers [start, end). Anything in the run that ends
        # before `start` is either hallucination over dead air (dropped) or real
        # speech VAD confirms (kept) — never silently deleted.
        head = [s for s in segments[i:j]
                if s["end"] <= start and _overlaps_speech(s, regions)]
        logger.info("Recovered %.1f-%.1fs: %d segments replace %d repetitions"
                    " (%d kept ahead of the re-decode)",
                    start, kept[-1]["end"], len(kept), j - i, len(head))
        segments = segments[:i] + head + kept + segments[j:]
    return segments


def _probe_centre(regions: list[tuple[float, float]]) -> float:
    """Where to take the language probe: the midpoint of the speech span, or,
    when that falls into a pause, the nearest window with enough speech. If no
    window has enough, the one with the most."""
    half = _LANG_PROBE_S / 2

    def speech(centre: float) -> float:
        return sum(max(0.0, min(end, centre + half) - max(start, centre - half))
                   for start, end in regions)

    middle = (regions[0][0] + regions[-1][1]) / 2
    if speech(middle) >= _LANG_PROBE_MIN_SPEECH_S:
        return middle
    # A window with the most speech starts where a region starts or ends where
    # one ends, so only those need a look.
    centres = [c for start, end in regions for c in (start + half, end - half)]
    return min([middle, *centres],
               key=lambda c: (-min(speech(c), _LANG_PROBE_MIN_SPEECH_S), abs(c - middle)))


def _detect_language(
    audio, model: str, regions: Optional[list[tuple[float, float]]] = None
) -> Optional[str]:
    """Probe the middle of the SPEECH, not the middle of the file.

    On a recording that opens (or ends) with minutes of dead air, the file
    midpoint is systematically pushed into that dead air; the midpoint of the
    first-speech-to-last-speech interval is not. That interval has gaps of its
    own, and a probe over silence just returns whatever mlx_whisper guesses, so
    a midpoint without speech gives way to the nearest window that has some
    (_probe_centre). Without `regions` the file midpoint is all there is.
    Note that mlx_whisper's own auto-detect (transcribe.py L160-166) always uses pad_or_trim(mel,
    N_FRAMES) — the first 30 s — and ignores clip_timestamps entirely, so
    passing an explicit language here is what keeps a silent intro from
    deciding the language of the whole file. Do not remove this.
    """
    half = int(_LANG_PROBE_S * SAMPLE_RATE / 2)
    if regions:
        mid = int(_probe_centre(regions) * SAMPLE_RATE)
    else:
        mid = len(audio) // 2
    mid = min(max(mid, 0), len(audio))
    clip = audio[max(0, mid - half): mid + half]
    if len(clip) == 0:
        return None
    result = mlx_whisper.transcribe(
        clip, path_or_hf_repo=model, word_timestamps=False,
        condition_on_previous_text=False,
    )
    return result.get("language")


def _keep_segment(seg: dict) -> bool:
    if seg.get("no_speech_prob", 0.0) > _MAX_NO_SPEECH_PROB:
        return False
    if seg.get("compression_ratio", 0.0) > _MAX_COMPRESSION_RATIO:
        return False
    if seg.get("avg_logprob", 0.0) < _MIN_AVG_LOGPROB:
        return False
    return bool(seg.get("text", "").strip())


class _Starved(NamedTuple):
    """A stretch VAD calls speech for which the transcript has no words."""
    start: float      # the clip to re-decode: the speech, padded, inside the hole
    end: float
    speech: float     # seconds of detected speech in it


def _word_spans(segments: list[dict]) -> list[list[float]]:
    """Sorted, merged [start, end] stretches the transcript has words for.

    Word timings, not segment timings: a segment can span a long hole between
    two of its words. A segment that carries no word list counts as covered
    from its start to its end.
    """
    spans = []
    for seg in segments:
        words = seg.get("words")
        if words:
            spans.extend((w["start"], w["end"]) for w in words)
        else:
            spans.append((seg["start"], seg["end"]))
    merged: list[list[float]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def _speech_seconds(regions: list[tuple[float, float]], start: float, end: float) -> float:
    return sum(max(0.0, min(e, end) - max(s, start)) for s, e in regions)


def _starved_spans(
    segments: list[dict], regions: list[tuple[float, float]], lo: float, hi: float,
) -> list[_Starved]:
    """Speech the transcript has no words for, between `lo` and `hi`, in order.

    Every hole between two transcribed words is searched for detected speech.
    Speech regions less than _COVER_BRIDGE_S apart are taken together (people
    pause), and such a group qualifies with _COVER_MIN_SPEECH_S of speech.
    That covers both ways words go missing: the decoder skipped the audio, or
    it produced something the confidence filter dropped - either way the
    transcript has a hole where VAD has speech.

    The clip returned never reaches outside its hole, so a re-decode of it
    cannot re-transcribe audio that already has words.

    `regions` is sorted and merged (vad.detect_speech).
    """
    found: list[_Starved] = []

    def consider(group: list[tuple[float, float]], hole_start: float, hole_end: float) -> None:
        speech = sum(e - s for s, e in group)
        if speech >= _COVER_MIN_SPEECH_S:
            found.append(_Starved(max(hole_start, group[0][0] - _COVER_PAD_S),
                                  min(hole_end, group[-1][1] + _COVER_PAD_S), speech))

    cursor = lo
    for covered_start, covered_end in _word_spans(segments) + [[hi, hi]]:
        hole_start, hole_end = cursor, min(covered_start, hi)
        cursor = max(cursor, covered_end)
        if hole_end - hole_start < _COVER_MIN_SPEECH_S:
            continue
        group: list[tuple[float, float]] = []
        for s, e in regions:
            s, e = max(s, hole_start), min(e, hole_end)
            if e <= s:
                continue
            if group and s - group[-1][1] > _COVER_BRIDGE_S:
                consider(group, hole_start, hole_end)
                group = []
            group.append((s, e))
        if group:
            consider(group, hole_start, hole_end)
    return found


def _word_key(word: dict) -> str:
    return _NON_WORD.sub("", word.get("word", "").lower())


def _flat_words(segments: list[dict]) -> list[dict]:
    return [w for seg in segments for w in seg.get("words") or []]


def _with_words(seg: dict, words: list[dict]) -> dict:
    """`seg` cut down to `words`, with its text and bounds following them."""
    return {**seg, "start": words[0]["start"], "end": words[-1]["end"],
            "text": "".join(w["word"] for w in words), "words": words}


def _looks_looped(segments: list[dict]) -> bool:
    """A re-decode that mostly repeats itself is a hallucination, not speech.

    _repetition_run needs six segments and 20 s, which a short re-decode never
    has; three "Vielen Dank." in a row are just as wrong there.
    """
    if _repetition_run(segments) is not None:
        return True
    keys = [_key(seg) for seg in segments]
    return len(keys) >= 3 and len(set(keys)) <= len(keys) / 2


def _fitted(redecoded: list[dict], span: _Starved, segments: list[dict]) -> list[dict]:
    """The re-decoded segments, cut to what may go into the hole.

    Timestamps stay on the file's axis (the re-decode is a clip of the whole
    file, not a slice). Words are held inside the clip, so they cannot overlap
    the transcript on either side, and words at the two edges that merely
    repeat their neighbours are dropped: word timings are only good to a few
    tenths of a second, so the clip can catch the tail of the word before the
    hole or the head of the one after it.
    """
    entries: list[tuple[int, dict]] = []      # (segment index, word)
    whole: dict[int, dict] = {}               # segments that carry no word list
    for index, seg in enumerate(redecoded):
        words = seg.get("words")
        if not words:
            if seg["start"] >= span.start and seg["end"] <= span.end:
                whole[index] = seg
            continue
        for word in words:
            if word["end"] <= span.start or word["start"] >= span.end:
                continue
            start, end = max(word["start"], span.start), min(word["end"], span.end)
            if (start, end) != (word["start"], word["end"]):
                word = {**word, "start": start, "end": end}
            entries.append((index, word))

    existing = _flat_words(segments)
    before = [_word_key(w) for w in existing if w["end"] <= span.start]
    after = [_word_key(w) for w in existing if w["start"] >= span.end]
    keys = [_word_key(w) for _, w in entries]
    for k in range(min(len(keys), len(before)), 0, -1):
        if before[-k:] == keys[:k]:
            entries, keys = entries[k:], keys[k:]
            break
    for k in range(min(len(keys), len(after)), 0, -1):
        if after[:k] == keys[-k:]:
            entries = entries[:-k]
            break

    fitted: list[dict] = []
    for index, seg in enumerate(redecoded):
        if index in whole:
            fitted.append(seg)
            continue
        words = [w for i, w in entries if i == index]
        if words:
            # Always rebuilt: the bounds Whisper gives a segment come from its
            # timestamp tokens and can reach past the segment's own words,
            # and so past the clip.
            fitted.append(_with_words(seg, words))
    return fitted


def _count_words(segments: list[dict]) -> int:
    return sum(len(seg["words"]) if seg.get("words") else len(seg.get("text", "").split())
               for seg in segments)


def _insert(segments: list[dict], new: list[dict], start: float, end: float) -> list[dict]:
    """`segments` with `new` placed in the wordless stretch from start to end.

    Nothing is removed. A segment whose words lie on both sides of the stretch
    is split there, and a neighbour whose nominal bounds reach into the stretch
    (Whisper's segment bounds can run past the segment's words) has them pulled
    back to its edge, so the result is in time order and free of overlaps.
    """
    out: list[dict] = []
    placed = False

    def place() -> None:
        nonlocal placed
        if not placed:
            out.extend(new)
            placed = True

    for seg in segments:
        words = seg.get("words")
        if not words:
            if seg["start"] >= end:
                place()
            out.append(seg)
            continue
        left = [w for w in words if w["end"] <= start]
        right = [w for w in words if w["start"] >= end]
        if len(left) == len(words):
            out.append(seg if seg["end"] <= start else {**seg, "end": start})
        elif len(right) == len(words):
            place()
            out.append(seg if seg["start"] >= end else {**seg, "start": end})
        elif len(left) + len(right) == len(words):
            out.append(_with_words(seg, left))
            place()
            out.append(_with_words(seg, right))
        else:
            # A word inside the stretch: it is not wordless after all. Cannot
            # happen for a span from _starved_spans; keep the segment whole.
            out.append(seg)
    place()
    return out


def _fill_starved_spans(
    audio, lo: float, hi: float, model: str, language: Optional[str],
    segments: list[dict], regions: Optional[list[tuple[float, float]]],
    decode_kwargs: dict, report: Optional[_Progress] = None,
) -> list[dict]:
    """Re-decode speech the transcript has no words for and insert the result.

    Only ever adds. The clip handed to the decoder lies inside a stretch that
    has no words, and what comes back is inserted there only if it is a clear
    improvement: its segments pass the confidence filter (which also turns
    away the decoder's last resort), it is not a repetition loop, and it
    has enough words for the speech in the span - a re-decode that is still
    nearly empty is the same failure again, or a stock phrase hallucinated
    over noise. In every other case the transcript is left exactly as it was.

    The re-decode starts without the text that precedes it: that text is what
    the decoder was conditioned on when it skipped the span. Measured on 20
    skipped spans: with the preceding text as prompt the speech was lost again
    on two of them (4 words where a fresh decode gave 106) and two more fell
    into temperature fallback; without it all 20 came back, at 1.8 or more
    words per second of speech.

    Largest loss first, and bounded: at most _COVER_MAX_REDECODES re-decodes,
    which together cover no more than a fixed share of the first pass's audio.
    A span that was tried and not inserted is not tried again; one that was
    inserted may leave a smaller hole behind (a window inside the re-decode can
    fail too), and that is found on the next round like any other.
    """
    if not regions:
        return segments                   # no VAD -> nothing to measure against
    report = report or _Progress(None)
    budget = allowance = max(_COVER_MIN_BUDGET_S, _COVER_MAX_SHARE * (hi - lo))
    declined: list[_Starved] = []

    for _ in range(_COVER_MAX_REDECODES):
        open_spans = [
            sp for sp in _starved_spans(segments, regions, lo, hi)
            if not any(d.start <= sp.start and sp.end <= d.end for d in declined)
        ]
        if not open_spans:
            break
        if budget < _COVER_MIN_SPEECH_S:
            logger.warning("Coverage guard: re-decode budget used up, %d span(s) "
                           "of speech stay without words", len(open_spans))
            break
        span = max(open_spans, key=lambda sp: sp.speech)
        end = min(span.end, span.start + budget)      # a huge hole is filled in part
        span = _Starved(span.start, end, _speech_seconds(regions, span.start, end))
        spent = allowance - budget
        budget -= span.end - span.start
        try:
            with report.decode(
                _PROGRESS_REPAIR + (1.0 - _PROGRESS_REPAIR) * spent / allowance,
                _PROGRESS_REPAIR + (1.0 - _PROGRESS_REPAIR) * (allowance - budget) / allowance,
                span.end - span.start,
            ):
                result = mlx_whisper.transcribe(
                    audio, path_or_hf_repo=model, language=language,
                    clip_timestamps=[span.start, span.end], **decode_kwargs,
                )
        except Exception:
            # The transcript is usable as it is; a failed attempt to add to it
            # must not fail the job.
            logger.warning("Coverage guard: re-decode of %.1f-%.1fs failed",
                           span.start, span.end, exc_info=True)
            declined.append(span)
            continue
        new = _fitted(_without_glossary_echo(
            [s for s in result.get("segments", []) if _keep_segment(s)]), span, segments)
        words = _count_words(new)
        if (words < max(_COVER_MIN_WORDS, _COVER_MIN_RATE * span.speech)
                or _looks_looped(new)):
            logger.info("Coverage guard: %.1f-%.1fs (%.1fs of speech, no words) - "
                        "re-decode gave %d usable word(s), nothing inserted",
                        span.start, span.end, span.speech, words)
            declined.append(span)
            continue
        logger.info("Coverage guard: %.1f-%.1fs (%.1fs of speech, no words) - "
                    "inserted %d word(s)", span.start, span.end, span.speech, words)
        segments = _insert(segments, new, span.start, span.end)
    return segments


def transcribe(
    audio_path: str,
    model: str = DEFAULT_MODEL,
    language: Optional[str] = None,
    initial_prompt: Optional[str] = None,
    speech_regions: Optional[list[tuple[float, float]]] = None,
    progress: Optional[Callable[[float], None]] = None,
    glossary: Optional[Sequence[str]] = None,
) -> dict:
    """Transcribe the whole file and return kept segments: in one continuous
    pass, or one for every stretch in another language.

    `speech_regions` is optional VAD output (see app/vad.py). With it, the decode
    skips long dead air at the ends, changes of language are found, a
    silence-seeded repetition loop can be repaired and speech that came back
    without words is re-decoded; without it there is just the one pass.

    `language` skips all detection: everything is decoded in that language. The
    returned "language" is the one with the most speech.

    `progress`, if given, is called with a fraction from 0 to 1 as the decode
    advances - from the thread transcribe() runs on, so it must be thread-safe.

    `glossary` is a list of terms to expect (names, products, jargon). They
    are shown to the decoder with every window, in the order given and up to
    a token budget (see _GLOSSARY_MAX_TOKENS). None or an empty list changes
    nothing about the decode.
    """
    _sampling.key = mx.random.key(_SEED)
    try:
        return _transcribe(audio_path, model, language, initial_prompt,
                           speech_regions, _Progress(progress), glossary)
    finally:
        _sampling.key = None    # the pool thread goes back to other work
        _glossary.terms = None
        _glossary.echo = None


def _transcribe(
    audio_path: str, model: str, language: Optional[str],
    initial_prompt: Optional[str],
    speech_regions: Optional[list[tuple[float, float]]], report: _Progress,
    glossary: Optional[Sequence[str]] = None,
) -> dict:
    audio = load_audio(audio_path)          # loaded ONCE and reused
    duration = len(audio) / SAMPLE_RATE

    clip = _clip_timestamps(speech_regions, duration)
    if clip is not None:
        logger.info("VAD: decoding %.1f-%.1fs of %.1fs", clip[0], clip[1], duration)
    decode_start, decode_end = clip if clip else (0.0, duration)

    stretches: list[Stretch] = []
    listened = 0.0
    if language is None and speech_regions:
        stretches = _spoken_stretches(audio, model, speech_regions, decode_start, decode_end, report)
        language = spoken_language.main_language(stretches, speech_regions)
        listened = _PROGRESS_LISTEN if stretches else 0.0
    if language is None:
        language = _detect_language(audio, model, speech_regions)

    # From here on every window decoded on this thread - the first pass and
    # the re-decodes of the two guards - has the glossary in its prompt. Set
    # after the language probe: that one only listens for the language.
    terms = tuple(t for t in (glossary or ()) if isinstance(t, str) and t.strip())
    _glossary.lead = {}
    _glossary.terms = terms or None
    # Only what is in the prompt can come back as an echo.
    sent = terms[:glossary_fit(terms)["sent"]] if terms else ()
    _glossary.echo = frozenset(filter(None, map(_echo_words, sent))) or None

    decode_kwargs = dict(_DECODE)
    if initial_prompt:
        decode_kwargs["initial_prompt"] = initial_prompt

    def decode(start: float, end: float, code: Optional[str]) -> dict:
        return _decode_stretch(audio, model, code, start, end, duration,
                               speech_regions, decode_kwargs, report)

    with report.share(listened, 1.0):
        if len(stretches) > 1:
            segments = _transcribe_stretches(stretches, language, speech_regions, decode, report)
        else:
            result = decode(decode_start, decode_end, language)
            segments, language = result["segments"], result["language"]
        report.at(1.0)
    return {"segments": segments, "language": language}


def _spoken_stretches(
    audio, model: str, regions: list[tuple[float, float]],
    start: float, end: float, report: _Progress,
) -> list[Stretch]:
    """app/language.py's answer, or [] if it has none. Never fails a job."""
    try:
        with report.share(0.0, _PROGRESS_LISTEN):
            return spoken_language.spoken(audio, model, regions, start, end, report.at)
    except Exception:
        logger.warning("Could not find out where the language changes - "
                       "decoding in one language", exc_info=True)
        return []


def _decode_stretch(
    audio, model: str, language: Optional[str], start: float, end: float, duration: float,
    regions: Optional[list[tuple[float, float]]], decode_kwargs: dict, report: _Progress,
) -> dict:
    """One continuous pass from `start` to `end` in one language, with the guards."""
    first_pass = dict(decode_kwargs)
    if start > 0.0 or end < duration:
        first_pass["clip_timestamps"] = [start, end]
    with report.decode(0.0, _PROGRESS_MAIN, end - start):
        result = mlx_whisper.transcribe(
            audio, path_or_hf_repo=model, language=language, **first_pass
        )
    segments = [seg for seg in result.get("segments", []) if _keep_segment(seg)]
    segments = _repair_repetition_loops(
        audio, end, model, language,
        segments, regions, decode_kwargs, report
    )
    # After guard 2, not before it: recitals over dead air can form the very
    # loop guard 2 exists to repair, and it has to see them to do so.
    segments = _without_glossary_echo(segments)
    segments = _fill_starved_spans(
        audio, start, end, model, language,
        segments, regions, decode_kwargs, report
    )
    return {"segments": segments, "language": result.get("language", language)}


def _transcribe_stretches(
    stretches: list[Stretch], main: str, regions: list[tuple[float, float]],
    decode: Callable[[float, float, Optional[str]], dict], report: _Progress,
) -> list[dict]:
    """Decode every stretch in its own language and put the results together.

    The stretches that are not in the main language go first, because each has
    to prove itself. Over murmur and noise the model is as sure of a language
    as over speech, and the language is usually English: 27 s of chatter after
    an interview were "English" at over 90 %, and decoded as such they were
    "Ch Ch Ch". A stretch without enough words for the speech in it is given
    back to the main language, and its neighbours then run through it as if it
    had never been there. If that happens to all of them, the recording gets
    the one continuous pass it would have had anyway.
    """
    total = sum(s.end - s.start for s in stretches)
    done = 0.0
    decoded: dict[Stretch, list[dict]] = {}

    def run(stretch: Stretch, whole: bool = False) -> list[dict]:
        nonlocal done
        length = stretch.end - stretch.start
        start, end = _without_dead_air(stretch, regions)
        # Every pass draws from the start, so that none depends on what was
        # decoded, and perhaps thrown away, before it.
        _sampling.key = mx.random.key(_SEED)
        lo, hi = report.bounds
        with report.share(lo + (hi - lo) * done / total, lo + (hi - lo) * min(1.0, (done + length) / total)):
            segments = decode(start, end, stretch.language)["segments"]
        done += length
        if whole:
            return segments
        return _inside(_without_made_up_end(segments, end, regions), start, end)

    settled: list[Stretch] = []
    for stretch in stretches:
        if stretch.language != main:
            segments = run(stretch)
            speech = _speech_seconds(regions, stretch.start, stretch.end)
            if _count_words(segments) >= max(_COVER_MIN_WORDS, _COVER_MIN_RATE * speech):
                decoded[stretch] = segments
            else:
                logger.info("%.1f-%.1fs does not decode as %r: %d word(s) for %.1fs of speech",
                            stretch.start, stretch.end, stretch.language, _count_words(segments), speech)
                total += stretch.end - stretch.start       # it is decoded once more
                stretch = stretch._replace(language=main)
        if settled and settled[-1].language == stretch.language:
            settled[-1] = settled[-1]._replace(end=stretch.end)
        else:
            settled.append(stretch)
    if len(settled) == 1:       # one language after all: nothing to join, nothing to touch
        return run(settled[0], whole=True)
    return [seg for stretch in settled
            for seg in (decoded[stretch] if stretch in decoded else run(stretch))]


def _without_made_up_end(
    segments: list[dict], end: float, regions: list[tuple[float, float]]
) -> list[dict]:
    """`segments` without the last windows that were too short to say what they
    say. There can be several, each decoding what the one before left over."""
    while segments and segments[-1].get("seek") is not None:
        seek = segments[-1]["seek"]
        begins = seek / _FRAMES_PER_SECOND
        remainder = [seg for seg in segments if seg.get("seek") == seek]
        too_fast = (_count_words(remainder) * _MIN_SPEECH_PER_WORD_S
                    > _speech_seconds(regions, begins, end))
        said = "".join(seg["text"] for seg in remainder).split()
        before = "".join(seg["text"] for seg in segments if seg.get("seek") != seek).split()
        repeated = len(said) >= _REPEATED_WORDS and before[-len(said):] == said
        if end - begins >= _REMAINDER_S or not (too_fast or repeated):
            break
        logger.info("Dropped the made-up end of a stretch at %.1fs: %r", begins,
                    "".join(seg["text"] for seg in remainder).strip())
        segments = [seg for seg in segments if seg.get("seek") != seek]
    return segments


def _without_dead_air(stretch: Stretch, regions: list[tuple[float, float]]) -> tuple[float, float]:
    """Where to start and end the decode of a stretch: as with the whole
    recording (_clip_timestamps), an end with a lot of dead air is trimmed."""
    start, end = stretch.start, stretch.end
    heard = [(s, e) for s, e in regions if e > start and s < end]
    if heard:
        if heard[0][0] - start >= _MIN_TRIM_S:
            start = heard[0][0] - _CLIP_PAD_S
        if end - heard[-1][1] >= _MIN_TRIM_S:
            end = heard[-1][1] + _CLIP_PAD_S
    return start, end


def _inside(segments: list[dict], start: float, end: float) -> list[dict]:
    """`segments` with their times held between `start` and `end`. Word times
    are estimates and can run a little past the audio that was decoded, which
    here would put them on top of the next stretch."""
    def held(item: dict) -> dict:
        return {**item, "start": min(max(item["start"], start), end), "end": min(max(item["end"], start), end)}

    return [{**held(seg), "words": [held(w) for w in seg["words"]]} if seg.get("words") else held(seg)
            for seg in segments]
