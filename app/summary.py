"""What a summary is: its structure, how a model's answer becomes one, and how
it is written as text.

The built-in styles ask the model for JSON (the prompts are in
app/summarize.py). Nothing in that answer is taken on trust. A quote is looked
up in the transcript; what is kept is not the model's wording but the words
found there, with the speaker who said them and the time they were said at. An
item whose quote is not in the transcript stays, but without a quote and
marked "verified": false.

A structured summary is a dict:

    {"format": "nota-summary", "version": 1, "style": "meeting",
     "language": "de" | None, "title": "Zusammenfassung",
     "overview": "...", "incomplete": False, "parts": 1,
     "sections": [{"key": "decisions", "heading": "Entscheidungen",
                   "items": [{"label": "", "text": "...", "due": "",
                              "quote": "...", "speaker": "SPEAKER_00",
                              "start": 83.4, "verified": True}]}]}

"label" is what an item is about: the topic of a point, the owner of a task.
A custom prompt gives free text, and so did every style before; those
summaries are plain strings. The archive has one TEXT column for both (see
dumps/loads).

Speakers without a name appear as their label (SPEAKER_00) in the text as
well. The page puts names in their place, so a name given after the summary
was written still reaches it.
"""
from __future__ import annotations

import difflib
import json
import re
import unicodedata

from .merge import ends_sentence

FORMAT = "nota-summary"
VERSION = 1

# ── Styles ───────────────────────────────────────────────────────────────────

# Section -> the fields of its items besides "t" and "quote".
_FIELDS = {
    "points":         ("topic", "text"),
    "decisions":      ("text",),
    "tasks":          ("owner", "text", "due"),
    "open_questions": ("text",),
    "participants":   ("speaker", "text"),
    "quotes":         ("text",),
    "examples":       ("text",),
    "takeaways":      ("text",),
}

STYLE_SECTIONS = {
    "meeting":   ("points", "decisions", "tasks", "open_questions", "participants"),
    "call":      ("points", "tasks", "open_questions"),
    "interview": ("points", "quotes"),
    "lecture":   ("points", "examples", "takeaways"),
}

# The headings belong to the summary, not to the page: they go into exports
# and are in its language where that is one of these, in English otherwise.
_HEADINGS = {
    "en": {"title": "Summary", "transcript": "Transcript", "points": "Key points",
           "decisions": "Decisions", "tasks": "Action items", "open_questions": "Open questions",
           "participants": "Participants", "quotes": "Notable quotes",
           "examples": "Examples and evidence", "takeaways": "Takeaways"},
    "de": {"title": "Zusammenfassung", "transcript": "Transkript", "points": "Wichtige Punkte",
           "decisions": "Entscheidungen", "tasks": "Aufgaben", "open_questions": "Offene Fragen",
           "participants": "Teilnehmende", "quotes": "Zitate",
           "examples": "Beispiele und Belege", "takeaways": "Fazit"},
}


def schema_for(style: str) -> dict:
    """The JSON schema of a style's answer. Every property is required and no
    other allowed: the strict modes of the providers insist on both."""
    def obj(properties: dict) -> dict:
        return {"type": "object", "properties": properties,
                "required": list(properties), "additionalProperties": False}

    string = {"type": "string"}
    properties: dict = {"overview": string}
    for key in STYLE_SECTIONS[style]:
        item = {f: string for f in _FIELDS[key]}
        if "due" in item:
            item["due"] = {"type": ["string", "null"]}
        properties[key] = {"type": "array", "items": obj({**item, "t": string, "quote": string})}
    return obj(properties)


# ── Language ─────────────────────────────────────────────────────────────────

LANGUAGE_NAMES = {"de": "German", "en": "English", "fr": "French", "es": "Spanish",
                  "it": "Italian", "pt": "Portuguese", "nl": "Dutch"}

_STOP_WORDS = {lang: frozenset(words.split()) for lang, words in {
    "de": "und ich das ist nicht ein eine wir ja auch mit dass für auf aber dann noch oder wenn habe sind der die es du",
    "en": "the and to of a that is in it you we i for on with this but have are so was be not what they",
    "fr": "le la les et je est pas que un une des vous on dans pour c'est mais avec ce qui nous il elle du au",
    "es": "el la los y que es no un una en por con para pero lo como más yo se las muy del está hay",
    "it": "il la che e è non un una per con ma sono di si come anche questo io lo gli della ho perché più",
    "pt": "o a os que e é não um uma em por com para mas eu se como isso mais você do da na está",
    "nl": "de het een en ik is niet dat van we je ook maar op voor met zijn dan er heb als wel dit",
}.items()}
# Share of a text's words that are stop words of its language: 0.25 to 0.4 in
# the transcripts measured, and at most 0.14 for any other language. Below this
# the text is in a language not listed, or not speech at all.
_MIN_STOP_WORD_SHARE = 0.18
_MIN_WORDS = 15


def detect_language(segments: list[dict]) -> str | None:
    """The language most of the transcript is in, if it is one of those above
    and there is enough text to tell."""
    words = re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)?", " ".join(s.get("text") or "" for s in segments).lower())
    if len(words) < _MIN_WORDS:
        return None
    share = {lang: sum(w in stop for w in words) / len(words) for lang, stop in _STOP_WORDS.items()}
    best = max(share, key=share.get)
    return best if share[best] >= _MIN_STOP_WORD_SHARE else None


def language_name(code: str | None) -> str | None:
    """English name of a language code, as a model understands it best."""
    if not code or code in LANGUAGE_NAMES:
        return LANGUAGE_NAMES.get(code)
    try:
        # Whisper's own table: the code came from there.
        from mlx_whisper.tokenizer import LANGUAGES
    except Exception:
        return None
    name = LANGUAGES.get(code)
    return name.title() if name else None


# ── The transcript as the model reads it ─────────────────────────────────────

# A line ends with the first sentence that takes it past _LINE_MIN characters,
# or at _LINE_MAX. Speaker turns run for minutes; a time stamp is only of use
# if it is close to what it stands for.
_LINE_MIN = 60
_LINE_MAX = 280


def _words(segment: dict) -> list[tuple[float, str]]:
    """(start, text) of a turn's words, each text with its leading space. A
    turn stored without timed words gets its own start for all of them."""
    start = segment.get("start") or 0.0
    timed = [w for w in segment.get("words") or [] if w.get("word")]
    if not timed:
        return [(start, " " + w) for w in (segment.get("text") or "").split()]
    # Whisper's words carry their leading space. If none does although the text
    # has spaces, they come from somewhere else and would run together. (Text
    # without any is Chinese, say, which is written like that.)
    glue = "" if any(w["word"][0].isspace() for w in timed) \
        or not re.search(r"\s", (segment.get("text") or "").strip()) else " "
    return [(start if w.get("start") is None else w["start"], glue + w["word"]) for w in timed]


def transcript_lines(segments: list[dict]) -> list[tuple[float, str, str]]:
    """(start, speaker, text) for every line."""
    lines = []
    for segment in segments:
        speaker = segment.get("speaker") or "SPEAKER_00"
        text, start = "", None
        for at, word in _words(segment):
            start = at if start is None else start
            text += word
            if (len(text) >= _LINE_MIN and ends_sentence(word)) or len(text) >= _LINE_MAX:
                lines.append((start, speaker, text.strip()))
                text, start = "", None
        if text.strip():
            lines.append((start, speaker, text.strip()))
    return lines


def stamp(seconds: float) -> str:
    return f"{int(seconds) // 60:02d}:{int(seconds) % 60:02d}"


# ── Quotes ───────────────────────────────────────────────────────────────────

# Shorter quotes are found anywhere and prove nothing.
_MIN_QUOTE_WORDS = 3
# How alike a passage must be when there is no literal match. At this value it
# takes in a dropped or changed word in a quote of usual length.
_MIN_LIKENESS = 0.75
# Words of one speaker count as consecutive also when somebody else says
# "mhm" in between, but not when they are this far apart.
_MAX_QUOTE_SPAN_S = 30.0


# Thai to Burmese, Khmer, Japanese, Chinese: written without spaces between
# words, so there each character is a token. A whole clause would be one
# otherwise, and never equal to the words the transcript has it in.
_UNSPACED = "\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff"
_TOKEN = re.compile(rf"[{_UNSPACED}]|[^\W{_UNSPACED}]+")


def _normalize(text: str) -> list[str]:
    return _TOKEN.findall(unicodedata.normalize("NFKC", text).lower())


class Quotes:
    """Looks quotes up in a transcript, ignoring case and punctuation."""

    def __init__(self, segments: list[dict]) -> None:
        # Per speaker: the words as (start, text), and the normalized tokens
        # with the word each one belongs to ("3,5" is one word, two tokens).
        self._speakers = []
        by_speaker: dict[str, list[tuple[float, str]]] = {}
        for segment in segments:
            by_speaker.setdefault(segment.get("speaker") or "SPEAKER_00", []).extend(_words(segment))
        for speaker, words in by_speaker.items():
            tokens, owners = [], []
            for i, (_, text) in enumerate(words):
                for token in _normalize(text):
                    tokens.append(token)
                    owners.append(i)
            self._speakers.append((speaker, words, tokens, owners))

    def find(self, quote: str, near: float | None = None) -> dict | None:
        """{"quote", "speaker", "start"} of the passage that `quote` is, in the
        transcript's words. If it was said more than once: the one closest to
        `near` seconds. None if it was not said."""
        # A model asked for consecutive words sometimes joins two passages
        # with "...". The longer half is still a quote.
        halves = sorted(re.split(r"\.{3}|…", quote), key=len, reverse=True)
        for candidate in dict.fromkeys([quote, *halves]):
            wanted = _normalize(candidate)
            if len(wanted) >= _MIN_QUOTE_WORDS:
                hits = self._literal(wanted) or self._alike(wanted)
                if hits:
                    return min(hits, key=lambda h: abs(h["start"] - near) if near is not None else 0)
        return None

    def _hit(self, speaker, words, owners, i: int, n: int) -> dict | None:
        passage = words[owners[i]:owners[i + n - 1] + 1]
        if passage[-1][0] - passage[0][0] > _MAX_QUOTE_SPAN_S:
            return None
        return {"quote": "".join(text for _, text in passage).strip(),
                "speaker": speaker, "start": passage[0][0]}

    def _literal(self, wanted: list[str]) -> list[dict]:
        n, hits = len(wanted), []
        for speaker, words, tokens, owners in self._speakers:
            for i in range(len(tokens) - n + 1):
                if tokens[i] == wanted[0] and tokens[i:i + n] == wanted:
                    hits.append(self._hit(speaker, words, owners, i, n))
        return [h for h in hits if h]

    def _alike(self, wanted: list[str]) -> list[dict]:
        n, unique = len(wanted), set(wanted)
        best, hits = _MIN_LIKENESS, []
        for speaker, words, tokens, owners in self._speakers:
            for i in range(len(tokens) - n + 1):
                window = tokens[i:i + n]
                # Cheap test first: the comparison below is slow.
                if len(unique.intersection(window)) < 0.6 * len(unique):
                    continue
                likeness = difflib.SequenceMatcher(None, window, wanted, autojunk=False).ratio()
                if likeness < best:
                    continue
                hit = self._hit(speaker, words, owners, i, n)
                if hit:
                    hits = hits + [hit] if likeness == best else [hit]
                    best = likeness
        return hits


def _seconds(value) -> float | None:
    """The time in "[12:34]", "12:34" or "1:02:03"."""
    m = re.search(r"(?:(\d+):)?(\d+):(\d\d)", value) if isinstance(value, str) else None
    return int(m[1] or 0) * 3600 + int(m[2]) * 60 + int(m[3]) if m else None


# ── From the model's answer to a summary ─────────────────────────────────────

def strip_thinking(text: str) -> str:
    """Without the <think> block some local models write into their answer."""
    return re.sub(r"^\s*(?:<think>)?.*?</think>\s*", "", text, count=1, flags=re.DOTALL).strip()


def _closed_versions(text: str):
    """`text`, a JSON object that breaks off somewhere, cut back to ever
    earlier points and closed there: the longest version first."""
    ends, stack, in_string, escaped = [], [], False, False
    for i, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
                ends.append((i, "".join(reversed(stack))))
        elif ch == '"':
            in_string = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]" and stack:
            stack.pop()
            ends.append((i, "".join(reversed(stack))))
    for i, closing in reversed(ends[-200:]):
        yield text[:i + 1] + closing


_AFTER_STRING = re.compile(r"\s*(?:[,:}\]]|$)")


def _escape_inner_quotes(text: str) -> str:
    """JSON whose strings contain quotation marks nobody escaped, repaired: a
    mark ends a string only if a comma, colon or bracket comes next."""
    out, in_string, i = [], False, 0
    while i < len(text):
        ch = text[i]
        if ch == "\\" and in_string:
            out.append(text[i:i + 2])
            i += 2
            continue
        if ch == '"':
            if in_string and not _AFTER_STRING.match(text, i + 1):
                ch = '\\"'
            else:
                in_string = not in_string
        out.append(ch)
        i += 1
    return "".join(out)


def parse_answer(answer: str, style: str) -> tuple[dict, bool] | None:
    """The JSON object in a model's answer, and whether it was whole.

    Takes text around it (a code fence, a sentence of introduction), commas
    too many, quotation marks inside a string, and an object that breaks off. None if there is no object with
    any of the style's fields to be had.
    """
    answer = strip_thinking(answer)
    expected = {"overview", *STYLE_SECTIONS[style]}

    def usable(data) -> bool:
        return isinstance(data, dict) and not expected.isdisjoint(data)

    # strict=False: line breaks inside strings, which JSON does not allow.
    decoder = json.JSONDecoder(strict=False)
    start = answer.find("{")
    no_extra_commas = re.sub(r",(\s*[}\]])", r"\1", answer)
    # Changes nothing in JSON that is merely broken off.
    escaped = _escape_inner_quotes(re.sub(r",(\s*[}\]])", r"\1", answer[start:])) if start >= 0 else ""
    for text in (answer, no_extra_commas, escaped):
        for m in list(re.finditer(r"\{", text))[:20]:
            try:
                data, _ = decoder.raw_decode(text, m.start())
            except ValueError:
                continue
            if usable(data):
                return data, True
    for text in _closed_versions(escaped):
        try:
            data = decoder.decode(text)
        except ValueError:
            continue
        if usable(data):
            return data, False
    return None


def _text(value) -> str:
    """A field as one line of text; "" for anything that is not text."""
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return ""
    text = " ".join(str(value).split())
    # Models vary the label of a speaker without a name ("Speaker 01"). In its
    # stored form the page and the exports can put a name in its place.
    return re.sub(r"\bspeaker[ _-]?(\d\d)\b", r"SPEAKER_\1", text, flags=re.IGNORECASE)


def build(data: dict, style: str, language: str | None, quotes: Quotes,
          incomplete: bool = False) -> dict | None:
    """The summary for a parsed answer. None if there is nothing in it."""
    headings = _HEADINGS.get(language, _HEADINGS["en"])
    sections = []
    for key in STYLE_SECTIONS[style]:
        items = []
        for raw in data[key] if isinstance(data.get(key), list) else []:
            if isinstance(raw, str):
                # From a model or server that does not follow the schema.
                raw = {"text": raw}
            if not isinstance(raw, dict) or not _text(raw.get("text")):
                continue
            claimed = raw.get("quote")
            hit = quotes.find(claimed, _seconds(raw.get("t"))) if isinstance(claimed, str) else None
            if key == "quotes" and not hit:
                continue   # nothing is left of a notable quote that nobody said
            items.append({
                "label": _text(raw.get("topic") or raw.get("owner") or raw.get("speaker")),
                "text": _text(raw["text"]),
                "due": _text(raw.get("due")),
                "quote": hit["quote"] if hit else "",
                "speaker": hit["speaker"] if hit else None,
                "start": hit["start"] if hit else None,
                "verified": hit is not None,
            })
        if items:
            sections.append({"key": key, "heading": headings[key], "items": items})
    overview = _text(data.get("overview"))
    if not overview and not sections:
        return None
    return {"format": FORMAT, "version": VERSION, "style": style, "language": language,
            "title": headings["title"], "overview": overview, "incomplete": incomplete,
            "parts": 1, "sections": sections}


def join(parts: list[dict], overview: str) -> dict:
    """One summary from those of consecutive parts of a recording."""
    sections = []
    for key in STYLE_SECTIONS[parts[0]["style"]]:
        found = [s for part in parts for s in part["sections"] if s["key"] == key]
        items, seen = [], set()
        for item in (i for s in found for i in s["items"]):
            # People take part in every part; other items only repeat literally.
            same = (item["label"] if key == "participants" else (item["label"], item["text"]))
            if same not in seen:
                seen.add(same)
                items.append(item)
        if items:
            sections.append({**found[0], "items": items})
    return {**parts[0], "overview": overview, "sections": sections, "parts": len(parts),
            "incomplete": any(part["incomplete"] for part in parts)}


# ── Storing and writing ──────────────────────────────────────────────────────

def dumps(summary: str | dict) -> str:
    return summary if isinstance(summary, str) else json.dumps(summary, ensure_ascii=False)


def loads(stored: str | None) -> str | dict | None:
    """What dumps() wrote; also any text stored before there was a structure."""
    if stored and stored.startswith("{"):
        try:
            data = json.loads(stored)
        except ValueError:
            return stored
        if isinstance(data, dict) and data.get("format") == FORMAT and isinstance(data.get("sections"), list):
            return data
    return stored


INCOMPLETE_NOTE = "The model's answer was cut off; this summary is incomplete."
UNVERIFIED_NOTE = "no matching passage in the transcript"


def summary_heading(summary: str | dict, key: str) -> str:
    """"title" or "transcript" in the language of the summary, for exports."""
    language = summary.get("language") if isinstance(summary, dict) else None
    return _HEADINGS.get(language, _HEADINGS["en"])[key]


def to_text(summary: str | dict) -> str:
    """The summary for a text file, without its title."""
    if isinstance(summary, str):
        return summary.strip()
    out = [INCOMPLETE_NOTE] if summary.get("incomplete") else []
    if summary["overview"]:
        out.append(summary["overview"])
    for section in summary["sections"]:
        lines = [section["heading"]]
        for item in section["items"]:
            label = f"{item['label']}: " if item["label"] else ""
            due = f" ({item['due']})" if item["due"] else ""
            lines.append(f"- {label}{item['text']}{due}")
            lines.append(f"  \"{item['quote']}\" ({item['speaker']}, {stamp(item['start'])})"
                         if item["verified"] else f"  [{UNVERIFIED_NOTE}]")
        out.append("\n".join(lines))
    return "\n\n".join(out)


def to_markdown(summary: str | dict) -> str:
    """The summary for a Markdown file, without its title."""
    if isinstance(summary, str):
        return summary.strip()
    out = [f"*{INCOMPLETE_NOTE}*"] if summary.get("incomplete") else []
    if summary["overview"]:
        out.append(summary["overview"])
    for section in summary["sections"]:
        lines = []
        for item in section["items"]:
            label = f"**{item['label']}:** " if item["label"] else ""
            due = f" *({item['due']})*" if item["due"] else ""
            lines.append(f"- {label}{item['text']}{due}")
            # Two spaces: the quote belongs to the list item.
            lines.append(f"  > \"{item['quote']}\" — {item['speaker']} `{stamp(item['start'])}`"
                         if item["verified"] else f"  *({UNVERIFIED_NOTE})*")
        out.append(f"### {section['heading']}\n\n" + "\n".join(lines))
    return "\n\n".join(out)
