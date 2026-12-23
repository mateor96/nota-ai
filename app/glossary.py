"""The owner's glossary: terms the recogniser keeps getting wrong.

An entry is a canonical term (a name, a product, a piece of jargon) plus the
wrong forms it is known to come out as. It is used in two ways, and they are
kept apart on purpose:

* The canonical terms are given to Whisper as context for every decode window
  (app/transcribe.py), so new transcriptions get them right more often.
* A wrong form found in a finished transcript can be replaced by its term -
  but only when the user asks for it, after seeing how often it occurs.
  Nothing in this module is ever applied on its own: letting a language model
  correct words automatically was measured and rejected, because a wrong
  "correction" reads as plausibly as a right one and nobody re-checks it.

This module is the pure part: validating entries, and finding, replacing and
restoring wrong forms in a transcript's segments. Storage is in app/db.py.

How a replacement is recorded
-----------------------------
The transcript is a list of speaker turns, each with its text and the list of
timed words the text is made of. A wrong form is looked for in a turn's words
joined together, so a form of several words is found across word tokens and
punctuation attached to a word does not hide it. The run of words a match
touches becomes ONE word that starts where the first began and ends where the
last ended, and carries what it replaced:

    {"word": " Zephyrine.", "start": 4.1, "end": 4.9, "speaker": "SPEAKER_00",
     "original": [{"word": " Sefirin.", "start": 4.1, "end": 4.9, ...}],
     "replacement": 7}

`replacement` is the id of the replace operation, `original` the untouched
word objects. Undoing operation 7 puts exactly those back, so undo restores
the transcript word for word and timing for timing, and it is independent of
other replacements made before or after it elsewhere in the transcript.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Iterable, NamedTuple

MAX_TERM_CHARS = 80
MAX_WRONG_FORMS = 20
MAX_ENTRIES = 500

_SPACE = re.compile(r"\s+", re.UNICODE)
_HAS_WORD_CHAR = re.compile(r"\w", re.UNICODE)
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
# Whisper writes a compound sometimes with a hyphen and sometimes without, so
# between the words of a form either is accepted.
_FORM_SPLIT = re.compile(r"[\s\-\u2010\u2011]+", re.UNICODE)
_FORM_JOIN = r"[\s\-\u2010\u2011]+"

_ORIGINAL = "original"
_REPLACEMENT = "replacement"
_CONTEXT_CHARS = 40


class GlossaryError(ValueError):
    """An entry that cannot be stored; the message is meant for the user."""


# ── Validation ───────────────────────────────────────────────────────────────

def _clean(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise GlossaryError(f"{what} must be text.")
    # Composed characters, as Whisper writes them. Text copied from a macOS
    # file name is decomposed ("u" + combining dots for "ü"): stored that way
    # a wrong form would never match a transcript, and the same term could be
    # entered twice.
    value = unicodedata.normalize("NFC", value)
    if _CONTROL.search(value.replace("\t", " ").replace("\n", " ").replace("\r", " ")):
        raise GlossaryError(f"{what} contains control characters.")
    text = _SPACE.sub(" ", value).strip()
    if not text:
        raise GlossaryError(f"{what} is empty.")
    if len(text) > MAX_TERM_CHARS:
        raise GlossaryError(f"{what} is longer than {MAX_TERM_CHARS} characters.")
    if not _HAS_WORD_CHAR.search(text):
        raise GlossaryError(f"{what} needs at least one letter or digit.")
    return text


def clean_entry(body: object) -> tuple[str, list[str]]:
    """(term, wrong forms) from a request body, or GlossaryError.

    Whitespace is collapsed. Wrong forms that only repeat one another (in any
    letter case) are dropped; one that IS the term, letter for letter, is
    refused, since replacing it would change nothing. A wrong form that
    differs from the term only in case is fine - that is how a capitalisation
    is fixed.
    """
    if not isinstance(body, dict):
        raise GlossaryError("Expected an object with 'term' and 'wrong_forms'.")
    term = _clean(body.get("term"), "The term")
    raw = body.get("wrong_forms", [])
    if raw is None:
        raw = []
    if not isinstance(raw, list):
        raise GlossaryError("'wrong_forms' must be a list.")
    forms: list[str] = []
    seen: set[str] = set()
    for item in raw:
        form = _clean(item, "A wrong form")
        if form == term:
            raise GlossaryError(f"The wrong form “{form}” is the term itself.")
        if form.casefold() in seen:
            continue
        seen.add(form.casefold())
        forms.append(form)
    if len(forms) > MAX_WRONG_FORMS:
        raise GlossaryError(f"At most {MAX_WRONG_FORMS} wrong forms per term.")
    return term, forms


# ── Finding ──────────────────────────────────────────────────────────────────

def _form_pattern(form: str) -> re.Pattern:
    """Whole-word, case-insensitive; the words of the form may be separated by
    any run of whitespace or hyphens. (?<!\\w) / (?!\\w) rather than \\b so a
    form that begins or ends with a symbol ("C++", ".NET") still works."""
    parts = [re.escape(p) for p in _FORM_SPLIT.split(form.strip()) if p]
    return re.compile(r"(?<!\w)" + _FORM_JOIN.join(parts) + r"(?!\w)",
                      re.IGNORECASE | re.UNICODE)


def _term_pattern(term: str) -> re.Pattern:
    return re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)", re.UNICODE)


class _Matcher(NamedTuple):
    form: re.Pattern
    term: re.Pattern

    def spans(self, text: str) -> list[tuple[int, int]]:
        """Where the wrong form stands in `text`, left to right.

        A match that lies inside an exact occurrence of the term is not a
        wrong form: with the pair "qvx" -> "QVX" the text "QVX" is already
        right, and with "Kor" -> "Zephyrine Kor" the second word of a correct
        "Zephyrine Kor" must not be replaced again.
        """
        correct = [m.span() for m in self.term.finditer(text)]
        return [
            m.span() for m in self.form.finditer(text)
            if not any(a <= m.start() and m.end() <= b for a, b in correct)
        ]


def matcher(form: str, term: str) -> _Matcher:
    return _Matcher(_form_pattern(form), _term_pattern(term))


def _tokens(seg: dict) -> tuple[list[dict], bool]:
    """The segment's word tokens, and whether they are real timed words.

    A segment without a word list (old archive entries) is handled as one
    token holding the whole text, whose replacement record lives on the
    segment itself.
    """
    words = seg.get("words")
    if words:
        return words, True
    token = {"word": seg.get("text", "") or ""}
    for key in (_ORIGINAL, _REPLACEMENT):
        if key in seg:
            token[key] = seg[key]
    return [token], False


def _joined(tokens: list[dict]) -> str:
    return "".join(t.get("word", "") or "" for t in tokens)


def count(segments: Iterable[dict], m: _Matcher) -> int:
    return sum(len(m.spans(_joined(_tokens(seg)[0]))) for seg in segments)


def plain_text(segments: Iterable[dict]) -> str:
    """Everything a match could be found in, one turn per line."""
    return "\n".join(_joined(_tokens(seg)[0]) for seg in segments)


def might_contain(text: str, m: _Matcher) -> bool:
    """Cheap first look at plain_text() of a transcript. Never misses a match:
    joining the turns can only add candidates, not hide one."""
    return m.form.search(text) is not None


def examples(segments: Iterable[dict], m: _Matcher, limit: int = 3) -> list[dict]:
    """The first few matches with the text around them, for the confirm step."""
    found: list[dict] = []
    for seg in segments:
        text = _joined(_tokens(seg)[0])
        for a, b in m.spans(text):
            if len(found) >= limit:
                return found
            before = text[max(0, a - _CONTEXT_CHARS):a]
            after = text[b:b + _CONTEXT_CHARS]
            # Cut context starts and ends at a word, not in the middle of one.
            if a > _CONTEXT_CHARS:
                _, space, rest = before.partition(" ")
                before = "…" + (rest if space else before)
            if b + _CONTEXT_CHARS < len(text):
                kept, space, _ = after.rpartition(" ")
                after = (kept if space else after).rstrip() + "…"
            found.append({
                "before": before.lstrip(),
                "match":  text[a:b],
                "after":  after.rstrip(),
                "start":  seg.get("start"),
            })
    return found


# ── Replacing ────────────────────────────────────────────────────────────────

def _replace_in_tokens(
    tokens: list[dict], m: _Matcher, term: str, replacement_id: int,
) -> tuple[list[dict], int]:
    text = _joined(tokens)
    spans = m.spans(text)
    if not spans:
        return tokens, 0

    # Which token each character belongs to.
    owner: list[int] = []
    bounds: list[tuple[int, int]] = []
    for index, token in enumerate(tokens):
        start = len(owner)
        owner.extend([index] * len(token.get("word", "") or ""))
        bounds.append((start, len(owner)))

    # Matches that touch a common token are rewritten together.
    groups: list[list] = []          # [first token, last token, [spans]]
    for a, b in spans:
        first, last = owner[a], owner[b - 1]
        if groups and first <= groups[-1][1]:
            groups[-1][1] = max(groups[-1][1], last)
            groups[-1][2].append((a, b))
        else:
            groups.append([first, last, [(a, b)]])

    out: list[dict] = []
    cursor = 0
    for first, last, group_spans in groups:
        out.extend(tokens[cursor:first])
        pieces, at = [], bounds[first][0]
        for a, b in group_spans:
            pieces += [text[at:a], term]
            at = b
        pieces.append(text[at:bounds[last][1]])
        merged = {k: v for k, v in tokens[first].items() if k not in (_ORIGINAL, _REPLACEMENT)}
        merged["word"] = "".join(pieces)
        if "end" in tokens[last]:
            merged["end"] = tokens[last]["end"]
        merged[_ORIGINAL] = [dict(t) for t in tokens[first:last + 1]]
        merged[_REPLACEMENT] = replacement_id
        out.append(merged)
        cursor = last + 1
    out.extend(tokens[cursor:])
    return out, len(spans)


def _with_tokens(seg: dict, tokens: list[dict], timed: bool) -> dict:
    seg = dict(seg)
    if timed:
        seg["words"] = tokens
        # Same rule as merge._make_segment: the text IS the words, joined.
        seg["text"] = _joined(tokens).strip()
        return seg
    token = tokens[0] if tokens else {"word": ""}
    seg["text"] = token.get("word", "")
    for key in (_ORIGINAL, _REPLACEMENT):
        if key in token:
            seg[key] = token[key]
        else:
            seg.pop(key, None)
    return seg


def replace(
    segments: list[dict], m: _Matcher, term: str, replacement_id: int,
) -> tuple[list[dict], int]:
    """`segments` with every match replaced by `term`, and how many there were.

    The input is not modified; segments without a match are returned as they
    are. A form is only looked for inside one speaker turn.
    """
    out: list[dict] = []
    total = 0
    for seg in segments:
        tokens, timed = _tokens(seg)
        new_tokens, n = _replace_in_tokens(tokens, m, term, replacement_id)
        total += n
        out.append(_with_tokens(seg, new_tokens, timed) if n else seg)
    return out, total


# ── Restoring ────────────────────────────────────────────────────────────────

def _restored(token: dict, replacement_id: int) -> list[dict] | None:
    """What `token` was before replacement `replacement_id`, or None if that
    replacement had no part in it.

    A later replacement can sit on top of an earlier one (its `original`
    holds the earlier one's word). Undoing the earlier one then takes the
    later one off that spot as well: what it matched no longer exists.
    """
    originals = token.get(_ORIGINAL)
    if not isinstance(originals, list):
        return None
    if token.get(_REPLACEMENT) == replacement_id:
        return [dict(t) for t in originals]
    inner = [_restored(t, replacement_id) for t in originals]
    if all(r is None for r in inner):
        return None
    out: list[dict] = []
    for original, restored in zip(originals, inner):
        out.extend(restored if restored is not None else [dict(original)])
    return out


def undo(segments: list[dict], replacement_id: int) -> tuple[list[dict], int]:
    """`segments` with replacement `replacement_id` taken back, and in how
    many places. The input is not modified."""
    out: list[dict] = []
    total = 0
    for seg in segments:
        tokens, timed = _tokens(seg)
        new_tokens: list[dict] = []
        changed = 0
        for token in tokens:
            restored = _restored(token, replacement_id)
            if restored is None:
                new_tokens.append(token)
            else:
                new_tokens.extend(restored)
                changed += 1
        total += changed
        out.append(_with_tokens(seg, new_tokens, timed) if changed else seg)
    return out, total
