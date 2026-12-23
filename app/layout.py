"""How a transcript is laid out for reading: blocks, paragraphs, interjections.

What is stored for a transcript is a list of speaker turns in time order, each
with its timed words (app/merge.py). That list says who said what and when,
and nothing here changes it. But read as it is, it has two problems, measured
on the archive: a monologue is one block (the longest turn of a transcript
has a median of about 290 words, the longest of all 1111), and a listener's
"mhm" in the middle of it cuts it into three.

So the reading layout is derived from the stored turns, every time a
transcript is shown or exported:

* a BLOCK is what one speaker says while they hold the floor;
* a block is split into PARAGRAPHS at sentence ends, preferably at a pause;
* a short listener signal by someone else ("Mhm.", "Ja, genau.") inside the
  block stays where it was said, attributed to who said it, as an INLINE run
  of the paragraph - instead of ending the block and starting two new ones.

Deriving instead of storing is deliberate. The turns keep one meaning for
everything that works on them (search index, glossary replace and undo,
speaker count, `python -m app.eval`), entries archived before this existed are
laid out by the same code with nothing rewritten, and the rules below can
change without a migration. The cost is one pass over the words per request:
about 3 ms for an hour-long recording of 8000 words.

The result refers to the stored words by position instead of copying them:

    [{"speaker": "SPEAKER_00", "start": 12.3, "end": 80.1,
      "paragraphs": [
          {"start": 12.3, "end": 40.2,
           "runs": [{"segment": 0, "from": 0,  "to": 57, "speaker": "SPEAKER_00"},
                    {"segment": 1, "from": 0,  "to": 1,  "speaker": "SPEAKER_01"},
                    {"segment": 2, "from": 0,  "to": 12, "speaker": "SPEAKER_00"}]},
          {"start": 41.9, "end": 80.1,
           "runs": [{"segment": 2, "from": 12, "to": 70, "speaker": "SPEAKER_00"}]}]}]

A run is words[from:to] of segments[segment]; a run whose speaker is not the
block's is an interjection. A segment without a word list (possible in old or
hand-made data) is one run with from == to == 0 and stands for its whole text.
"""
from __future__ import annotations

import re

from .merge import ends_sentence, plain_words, sentences

# ── Paragraphs ───────────────────────────────────────────────────────────────
# A paragraph ends at a sentence end followed by a pause, once it has a
# sentence or two; without such a pause, at the first sentence end past the
# upper limit. No paragraph of a block that has several is shorter than the
# minimum: a shorter rest is joined to the paragraph before, so no "Ja." is
# left standing alone at the end of a monologue.
#
# Measured on the 19 distinct recordings of the archive these values give a
# median paragraph of 28 words (39 within blocks that have more than one), 9
# in 10 under 70 words and 99 in 100 under 100.
_PARAGRAPH_PAUSE_S = 0.8
_PARAGRAPH_MIN_WORDS = 15
_PARAGRAPH_MAX_WORDS = 60
# A paragraph never ends inside a sentence Whisper punctuated. But Whisper
# sometimes writes no full stop for minutes (about one word in six of the
# archive sits in such a stretch), and then pauses are all there is to go by.
# A span without a sentence end counts as unpunctuated past this many words:
# in the recordings that are punctuated throughout, 1 sentence in 200 is
# longer.
_UNPUNCTUATED_WORDS = 60
# "19." as in "am 19. August": a date or an ordinal as often as a sentence end.
_ORDINAL = re.compile(r"\d{1,2}\.")

# ── Interjections ────────────────────────────────────────────────────────────
# Signals of listening or agreeing (German and English). Narrower on purpose
# than merge._SHORT_UTTERANCE_WORDS: a "no", a "thanks", a greeting is a
# contribution of its own and stays a turn.
_LISTENER_WORDS = frozenset("""
ja jaja jap jo jep mhm hm hmm mm aha ah oh okay ok genau klar stimmt richtig
eben gut super cool krass echt wow achso oha absolut definitiv natürlich
sicher verstehe verstanden spannend interessant schön toll perfekt
yeah yes yep right sure exactly uh huh uhhuh nice alright great
""".split())
_INTERJECTION_MAX_WORDS = 3
# "Inside someone's turn" means that person goes on for more than a short
# utterance's worth of words on both sides. Without this a quick exchange of
# "Okay." - "Ja." - "Gut." would be folded into whoever happened to start.
_HOST_MIN_WORDS = _INTERJECTION_MAX_WORDS + 1


def _unit_words(seg: dict) -> list[str]:
    """The text of each unit of a segment: its words, or its whole text."""
    words = seg.get("words")
    if words:
        return [w.get("word", "") or "" for w in words]
    return [seg.get("text", "") or ""]


def _word_count(seg: dict) -> int:
    words = seg.get("words")
    return len(words) if words else len((seg.get("text", "") or "").split())


def _is_interjection(segments: list[dict], i: int, host: str, host_words_so_far: int) -> bool:
    """Is segments[i] a listener signal inside `host`'s running turn?

    Conservative on purpose - when in doubt it stays a turn of its own:
    * someone else speaks, for at most _INTERJECTION_MAX_WORDS words, all of
      them listener signals;
    * the host speaks again right after, and has said and goes on to say more
      than a short utterance (_HOST_MIN_WORDS);
    * it does not follow a question: "Passt das?" - "Ja." is an answer.
    """
    seg = segments[i]
    if seg.get("speaker") == host or i + 1 >= len(segments) or i == 0:
        return False
    after = segments[i + 1]
    if after.get("speaker") != host:
        return False
    if _word_count(seg) > _INTERJECTION_MAX_WORDS:
        return False
    said = plain_words("".join(_unit_words(seg)))
    if not said or not all(w in _LISTENER_WORDS for w in said):
        return False
    if host_words_so_far < _HOST_MIN_WORDS or _word_count(after) < _HOST_MIN_WORDS:
        return False
    before = _unit_words(segments[i - 1])[-1].strip().rstrip("\"'”“)")
    return not before.endswith("?")


def _units(segments: list[dict], index: int) -> list[dict]:
    """One unit per word of segments[index] (or one for a wordless segment)."""
    seg = segments[index]
    words = seg.get("words")
    if not words:
        text = seg.get("text", "") or ""
        return [{"segment": index, "at": None, "text": text, "count": len(text.split()),
                 "start": seg.get("start"), "end": seg.get("end")}]
    return [
        {"segment": index, "at": k, "text": w.get("word", "") or "", "count": 1,
         "start": w.get("start"), "end": w.get("end")}
        for k, w in enumerate(words)
    ]


def _sentence_goes_on(word: str, following: str, pause: float) -> bool:
    """A full stop that does not end the sentence.

    Whisper starts a sentence with a capital, so a small letter after the
    mark means it goes on: "bzw. das", "etc. und", a hesitation written "den...
    den". A number with a full stop only ends a sentence if a pause follows.
    """
    if not ends_sentence(word):
        return False                  # a pause in unpunctuated speech
    return following.strip()[:1].islower() or (
        pause < _PARAGRAPH_PAUSE_S and bool(_ORDINAL.fullmatch(word.strip())))


def _split_paragraphs(host_units: list[dict]) -> list[int]:
    """Where paragraphs end: indices into `host_units` after which to break.

    Only ever at the end of a sentence as merge.sentences() sees them: at
    Whisper's punctuation, and where it wrote none for more than
    _UNPUNCTUATED_WORDS words, at a pause. So a paragraph never ends inside
    a sentence Whisper punctuated, short of that length.
    """
    timed = [{"word": u["text"], "start": u["start"] or 0.0, "end": u["end"] or 0.0}
             for u in host_units]
    sentence_ends = {b - 1 for _, b in sentences(timed, _UNPUNCTUATED_WORDS)}

    breaks: list[int] = []
    count = 0
    for k, unit in enumerate(host_units[:-1]):
        count += unit["count"]
        if k not in sentence_ends:
            continue
        pause = timed[k + 1]["start"] - timed[k]["end"]
        # The upper limit doubled is where doubt stops counting: a transcript
        # written in small letters throughout must not become one block.
        if count < 2 * _PARAGRAPH_MAX_WORDS \
                and _sentence_goes_on(unit["text"], host_units[k + 1]["text"], pause):
            continue
        if (count >= _PARAGRAPH_MIN_WORDS and pause >= _PARAGRAPH_PAUSE_S) \
                or count >= _PARAGRAPH_MAX_WORDS:
            breaks.append(k)
            count = 0
    if breaks:
        rest = sum(u["count"] for u in host_units[breaks[-1] + 1:])
        if rest < _PARAGRAPH_MIN_WORDS:
            breaks.pop()
    return breaks


def _runs(units: list[dict], segments: list[dict]) -> list[dict]:
    runs: list[dict] = []
    for unit in units:
        at = unit["at"]
        last = runs[-1] if runs else None
        if at is not None and last is not None and last["segment"] == unit["segment"] and last["to"] == at:
            last["to"] = at + 1
            continue
        runs.append({
            "segment": unit["segment"],
            "from": at or 0,
            "to": 0 if at is None else at + 1,
            "speaker": segments[unit["segment"]].get("speaker"),
        })
    return runs


def _first(values):
    return next((v for v in values if v is not None), None)


def blocks(segments: list[dict]) -> list[dict]:
    """The reading layout of a transcript (see the module docstring).

    Pure and deterministic: the same segments always give the same layout.
    Every word of every segment appears in exactly one run, in stored order.
    """
    out: list[dict] = []
    i = 0
    while i < len(segments):
        host = segments[i].get("speaker")
        # (units, is host's own speech) in stored order
        parts: list[tuple[list[dict], bool]] = [(_units(segments, i), True)]
        host_words = _word_count(segments[i])
        i += 1
        while i < len(segments):
            if segments[i].get("speaker") == host:
                parts.append((_units(segments, i), True))
                host_words += _word_count(segments[i])
                i += 1
            elif _is_interjection(segments, i, host, host_words):
                parts.append((_units(segments, i), False))
                i += 1
            else:
                break

        host_units = [u for units, own in parts if own for u in units]
        breaks = set(_split_paragraphs(host_units))

        paragraphs: list[list[dict]] = [[]]
        seen = 0                      # host units placed so far
        pending_break = False
        for units, own in parts:
            if not own:
                # An interjection stays with what it reacts to: the paragraph
                # that was being said, even if that paragraph ends right there.
                paragraphs[-1].extend(units)
                continue
            for unit in units:
                if pending_break:
                    paragraphs.append([])
                    pending_break = False
                paragraphs[-1].append(unit)
                pending_break = seen in breaks
                seen += 1

        block_paragraphs = []
        for units in paragraphs:
            own = [u for u in units if segments[u["segment"]].get("speaker") == host]
            block_paragraphs.append({
                "start": _first(u["start"] for u in own),
                "end": _first(u["end"] for u in reversed(own)),
                "runs": _runs(units, segments),
            })
        out.append({
            "speaker": host,
            "start": block_paragraphs[0]["start"],
            "end": block_paragraphs[-1]["end"],
            "paragraphs": block_paragraphs,
        })
    return out


def run_text(segments: list[dict], run: dict) -> str:
    """The text of one run, not stripped: words keep their leading space."""
    seg = segments[run["segment"]]
    words = seg.get("words")
    if not words:
        return seg.get("text", "") or ""
    return "".join(w.get("word", "") or "" for w in words[run["from"]:run["to"]])


def run_times(segments: list[dict], run: dict) -> tuple[float | None, float | None]:
    seg = segments[run["segment"]]
    words = (seg.get("words") or [])[run["from"]:run["to"]]
    if not words:
        return seg.get("start"), seg.get("end")
    return words[0].get("start"), words[-1].get("end")
