"""Whisper words + diarization turns -> speaker turns.

Three steps:

1. Every word gets the speaker whose diarization turn overlaps it most.
2. A sentence pass takes back speaker flips inside one person's sentence.
3. Consecutive words of one speaker become one segment (a speaker turn).

Why step 2 exists. Measured on the archive this app produced: of the speaker
turns that are only one or two words long, about six in ten are not turns at
all but single words of a running sentence that landed on the other speaker.
They sit where two people talk at once: the diarization this app uses gives
every instant to exactly one speaker, so a listener's "mhm" claims the word
the talker was saying at that moment. Step 1 cannot see that; it looks at one
word at a time. A sentence can: when all but a word or two of it belong to one
speaker, those words almost certainly do too.

What step 2 must not do is swallow the short turns that are real - an answer,
a backchannel, a "Ja, okay." - so it is deliberately narrow (see
_settle_sentences). Two wider text-only rules were tried on the same
recordings and dropped: moving a speaker change onto the nearest sentence end
was wrong more often than right, and absorbing any short stretch between two
turns of one speaker swallowed a self-introduction.
"""
from __future__ import annotations

import re

# A word that ends a sentence, as Whisper punctuates: terminal mark, possibly
# followed by a closing quote or bracket.
_SENTENCE_END = re.compile(r"[.!?…][\"'”“)]*$")

# Whisper leaves out punctuation on about one word in eight of the archive,
# sometimes for minutes. A "sentence" that long says nothing about who speaks,
# so past this many words it is cut at the pauses instead. (Where Whisper does
# punctuate, 1 sentence in 40 is longer than this; cutting those too only makes
# the pass more careful.)
_MAX_SENTENCE_WORDS = 40
_SENTENCE_PAUSE_S = 0.5

# The sentence pass. A stretch of other-speaker words inside a sentence goes to
# the sentence's main speaker only when it is at most this long - longer ones
# are someone actually speaking - and only when the main speaker holds at least
# this share of the sentence. Measured against the next tighter and next looser
# setting (2 words / 0.6 s and 5 words / 1.5 s) on 19 recordings: tighter moves
# a third fewer words, looser moves more but an independent diarizer disagrees
# with a larger share of them.
_FLIP_MAX_WORDS = 3
_FLIP_MAX_S = 1.0
_MAIN_SPEAKER_SHARE = 0.6

# Words people say without taking the floor or to answer in a word: listener
# signals, one-word answers, greetings, thanks (German and English). A sentence
# made only of these is somebody's own short utterance and is never given to
# another speaker, however short it is.
_SHORT_UTTERANCE_WORDS = frozenset("""
ja jaja jap jo jep nee nein ne nö doch hm mhm hmm mm aha ah oh okay ok genau
gut klar super cool stimmt richtig eben bitte danke gerne toll schön perfekt
krass echt wow ach so achso oha sicher absolut definitiv natürlich verstehe
verstanden spannend interessant sehr alles tschüss ciao hallo hi hey moin
servus na und yeah yes yep no nope right sure great exactly uh huh uhhuh
thanks thank you nice alright i see of course vielen dank wirklich gar nicht
total voll auch bis dann ebenso ebenfalls
""".split())

_NOT_A_LETTER = re.compile(r"[^\w]", re.UNICODE)


def ends_sentence(word: str) -> bool:
    return bool(_SENTENCE_END.search(word.strip()))


def plain_words(text: str) -> list[str]:
    """The words of `text`, lower-cased and without punctuation."""
    return [w for w in (_NOT_A_LETTER.sub("", t.lower()) for t in text.split()) if w]


def is_short_utterance(text: str) -> bool:
    """True if `text` is made only of listener signals and one-word answers."""
    words = plain_words(text)
    return bool(words) and all(w in _SHORT_UTTERANCE_WORDS for w in words)


def merge(
    whisper_result: dict,
    diarization_turns: list[dict],
    overlap_turns: list[dict] | None = None,
) -> list[dict]:
    """Speaker turns for a transcript: one segment per run of one speaker.

    `diarization_turns` gives every instant to at most one speaker.
    `overlap_turns`, if the diarizer has it, is the same recording with
    overlapping speech kept: where two people talk at once, both have a turn.
    It is only used to hold the sentence pass back (see _settle_sentences).
    """
    words = [
        {"word": w["word"], "start": w["start"], "end": w["end"], "speaker": None}
        for seg in whisper_result.get("segments", [])
        for w in seg.get("words", [])
    ]

    if not words:
        return []

    speakers = [_find_speaker(w["start"], w["end"], diarization_turns) for w in words]
    speakers = _settle_sentences(words, speakers, overlap_turns)
    for word, speaker in zip(words, speakers):
        word["speaker"] = speaker

    return _group_by_speaker(words)


def _find_speaker(start: float, end: float, turns: list[dict]) -> str:
    """Speaker whose turn overlaps the word the most.

    Maximum-overlap beats midpoint-in-turn for words that straddle a speaker
    change, where the midpoint can land on the wrong side of the boundary.
    """
    if not turns:
        return "SPEAKER_00"

    best_speaker = None
    best_overlap = 0.0
    for turn in turns:
        overlap = min(end, turn["end"]) - max(start, turn["start"])
        if overlap > best_overlap:
            best_overlap = overlap
            best_speaker = turn["speaker"]
    if best_speaker is not None:
        return best_speaker

    # No overlap (word sits in a gap) → nearest turn by edge distance.
    midpoint = (start + end) / 2
    nearest = min(turns, key=lambda t: min(abs(midpoint - t["start"]), abs(midpoint - t["end"])))
    return nearest["speaker"]


def sentences(words: list[dict], max_words: int = _MAX_SENTENCE_WORDS) -> list[tuple[int, int]]:
    """`words` cut into sentences, as (first, one past last) index pairs.

    A sentence ends at Whisper's terminal punctuation. Where Whisper wrote
    none for more than `max_words` words, the stretch is cut at pauses of
    _SENTENCE_PAUSE_S or more instead.
    """
    punctuated: list[tuple[int, int]] = []
    first = 0
    for k, word in enumerate(words):
        if ends_sentence(word["word"]) or k + 1 == len(words):
            punctuated.append((first, k + 1))
            first = k + 1

    out: list[tuple[int, int]] = []
    for a, b in punctuated:
        if b - a <= max_words:
            out.append((a, b))
            continue
        first = a
        for k in range(a, b - 1):
            if words[k + 1]["start"] - words[k]["end"] >= _SENTENCE_PAUSE_S:
                out.append((first, k + 1))
                first = k + 1
        out.append((first, b))
    return out


def _heard(speaker: str, start: float, end: float, turns: list[dict]) -> bool:
    return any(
        t["speaker"] == speaker and min(end, t["end"]) - max(start, t["start"]) > 0
        for t in turns
    )


# How far around a disputed stretch the main speaker may be heard and still
# count as talking through it.
_HEARD_WITHIN_S = 0.25


def _settle_sentences(
    words: list[dict],
    speakers: list[str],
    overlap_turns: list[dict] | None = None,
) -> list[str]:
    """One speaker per sentence, unless the evidence says otherwise.

    In a sentence whose main speaker holds at least _MAIN_SPEAKER_SHARE of
    the words, a stretch of other-speaker words of at most _FLIP_MAX_WORDS
    words and under _FLIP_MAX_S seconds is given to the main speaker.

    Left alone, on purpose:
    * a sentence made only of short-utterance words ("Ja, okay.") - that is a
      turn of its own, whoever the neighbours are;
    * a sentence without a clear main speaker - two people sharing it is then
      as likely as an error;
    * a longer stretch - someone is really speaking there;
    * with `overlap_turns`: a stretch during which the diarizer does not hear
      the main speaker at all. The flips this pass is after happen where both
      talk at once; if only the other person is audible, the words are theirs
      (an interjection Whisper wrote without punctuation, a handover).

    Returns a new list; `speakers` is not modified.
    """
    speakers = list(speakers)
    for a, b in sentences(words):
        if len(set(speakers[a:b])) < 2:
            continue
        if is_short_utterance("".join(w["word"] for w in words[a:b])):
            continue
        counts: dict[str, int] = {}
        for s in speakers[a:b]:
            counts[s] = counts.get(s, 0) + 1
        main = max(counts, key=counts.get)
        if counts[main] / (b - a) < _MAIN_SPEAKER_SHARE:
            continue

        k = a
        while k < b:
            if speakers[k] == main:
                k += 1
                continue
            e = k
            while e < b and speakers[e] != main:
                e += 1
            start, end = words[k]["start"], words[e - 1]["end"]
            if e - k <= _FLIP_MAX_WORDS and end - start < _FLIP_MAX_S and (
                overlap_turns is None
                or _heard(main, start - _HEARD_WITHIN_S, end + _HEARD_WITHIN_S, overlap_turns)
            ):
                speakers[k:e] = [main] * (e - k)
            k = e
    return speakers


def _group_by_speaker(words: list[dict]) -> list[dict]:
    segments = []
    current_speaker = words[0]["speaker"]
    current_words = [words[0]]

    for word in words[1:]:
        if word["speaker"] == current_speaker:
            current_words.append(word)
        else:
            segments.append(_make_segment(current_speaker, current_words))
            current_speaker = word["speaker"]
            current_words = [word]

    segments.append(_make_segment(current_speaker, current_words))
    return segments


def _make_segment(speaker: str, words: list[dict]) -> dict:
    return {
        "speaker": speaker,
        "start": words[0]["start"],
        "end": words[-1]["end"],
        "text": "".join(w["word"] for w in words).strip(),
        "words": words,
    }
