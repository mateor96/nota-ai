"""Asking a model for a summary: the prompts, and the run from transcript to
result.

One request with the whole transcript is the rule. Only a transcript that does
not fit the model's context window is summarized in parts and put together
again.

The approach for the built-in styles - no thinking, one pass, notes in the
transcript's language, a verbatim quote per item - was tried in eleven runs on
real recordings before it was built: the language was right every time, and
152 of 163 quotes were in the transcript word for word.
"""
from __future__ import annotations

import asyncio
import logging
from typing import AsyncGenerator

from .services.exceptions import ProviderModelError
from .services.tokens import estimate_tokens
from .summary import (
    STYLE_SECTIONS, Quotes, build, detect_language, join, language_name, parse_answer,
    schema_for, stamp, strip_thinking, to_text, transcript_lines,
)

logger = logging.getLogger(__name__)

# ── Prompts ──────────────────────────────────────────────────────────────────

_STYLE_INTRO = {
    "meeting":   ("a recorded meeting", "what the meeting was about and how it ended"),
    "call":      ("a recorded phone call", "what the call was about and how it ended"),
    "interview": ("a recorded interview", "who was interviewed about what, and the main insight"),
    "lecture":   ("a recorded lecture or talk", "the main thesis or topic, and where it leads"),
}

_POINTS = {
    "meeting": "the concrete information worth keeping (topics, facts, numbers, conditions, reasons)",
    "call": "the key information exchanged (facts, numbers, conditions, reasons)",
    "interview": "the topics covered and the most important answers and insights on each",
    "lecture": "the key points and arguments",
}

_SECTION_GUIDE = {
    "points": "{what}, in order, covering the whole recording from start to end. {count} "
              "topic is a heading of a few words, text one or two sentences.",
    "decisions": "only what was actually agreed or fixed. Empty list if nothing was.",
    "tasks": "only what someone said they or another person will do. owner is a name or speaker "
             "label. due only if a time was stated, else null. Empty list if there are none.",
    "open_questions": "questions raised and left unanswered. Not questions that were answered. "
                      "Empty list if there are none.",
    "participants": "one entry per speaker. speaker is the name or label the lines use for them, "
                    "text says in a few words who they are or what their part is. Cite a line that shows it.",
    "quotes": "up to 5 sentences worth quoting. text says in a few words what the quote is about.",
    "examples": "examples given or evidence cited. Empty list if there are none.",
    "takeaways": "the conclusions the speaker draws. Empty list if there are none.",
}

_COUNT_WHOLE = "Usually 6 to 14, fewer for a short recording."

_NOTES_PROMPT = """You turn {intro} into notes that its owner will use weeks later. Lines look like [MM:SS] SPEAKER: text. The transcript is automatic, so names and technical terms can be misheard.{part}

Write every text value in {language}. Keep quotes exactly as transcribed. Refer to speakers by the name or label the lines use. Only use what is in the transcript.

Answer with one JSON object with these fields:
- overview: 2 to 4 sentences: {overview}.
{sections}

Every item needs t (the [MM:SS] of the line it rests on) and quote (4 to 12 consecutive words copied exactly from that line). If no line supports an item, leave the item out.

TRANSCRIPT:
"""

_OVERVIEW_PROMPT = """Below are summaries of consecutive parts of {intro}, in order. Write one summary of the whole in 2 to 4 sentences: {overview}. Write it in {language}. Answer with these sentences only.

"""

_COMBINE_PROMPT = """One long recording was processed in parts, each with the same instructions. Below are the results in order. Merge them into a single result, as if the instructions had been applied to the whole recording at once: same format, same language, nothing said twice.

INSTRUCTIONS:
{instructions}

RESULTS:
"""

_SAME_LANGUAGE = "the language the transcript is in"


def notes_prompt(style: str, language: str | None, transcript: str,
                 part: tuple[int, int] | None = None) -> str:
    """The prompt for a built-in style. `part` is (number, of how many)."""
    intro, overview = _STYLE_INTRO[style]
    # The notes on all parts together should be about as long as notes on the
    # whole would have been.
    count = _COUNT_WHOLE if part is None else f"At most {max(3, round(14 / part[1]))}."
    sections = "\n".join(
        f"- {key}: " + _SECTION_GUIDE[key].replace("{what}", _POINTS[style]).replace("{count}", count)
        for key in STYLE_SECTIONS[style])
    head = _NOTES_PROMPT.format(
        intro=intro, overview=overview, sections=sections, language=language or _SAME_LANGUAGE,
        part="" if part is None else f" This is part {part[0]} of {part[1]} of the recording.")
    # Appended, never formatted in: a transcript may contain braces.
    return head + transcript


def custom_prompt_text(custom: str, transcript: str) -> str:
    """The owner's own prompt with the transcript in it."""
    if "{transcript}" not in custom:
        custom = custom.rstrip() + "\n\nTRANSCRIPT:\n{transcript}\n\nSUMMARY:"
    # Literal substitution, not str.format: a custom prompt is free text and
    # may contain braces of its own (a JSON example, "{name}"), which
    # str.format would try to resolve and fail on with KeyError/ValueError.
    return custom.replace("{transcript}", transcript)


def format_transcript(segments: list[dict], speaker_names: dict) -> list[str]:
    """The lines of the transcript for a prompt: "[MM:SS] Name: text".

    A speaker without a name keeps the stored label, which the page and the
    exports replace once there is a name (see app/summary.py).
    """
    return [f"[{stamp(start)}] {speaker_names.get(speaker) or speaker}: {text}"
            for start, speaker, text in transcript_lines(segments)]


# ── Fitting the context window ───────────────────────────────────────────────

# Room kept for the answer in the context window. Twice the longest answer
# measured; a small window gives up at most a third of itself.
_ANSWER_TOKENS = 4_096
# Below this a part holds too little talk to say anything about.
_MIN_PART_TOKENS = 500


def split_lines(lines: list[str], window: int | None, prompt_tokens: int) -> list[str]:
    """The transcript as one text, or as several if one would not fit `window`
    tokens together with the prompt around it and the answer."""
    text = "\n".join(lines)
    if window is None:
        return [text]   # unknown: try; the server says so if it is too long
    room = max(_MIN_PART_TOKENS, window - prompt_tokens - min(_ANSWER_TOKENS, window // 3))
    total = estimate_tokens(text)
    if total <= room:
        return [text]
    # Parts of about equal size, rather than full ones and a scrap at the end.
    target = min(room, 1.05 * total / -(-total // room))
    parts, current, size = [], [], 0
    for line in lines:
        tokens = estimate_tokens(line)
        if current and size + tokens > target:
            parts.append("\n".join(current))
            current, size = [], 0
        current.append(line)
        size += tokens
    return [*parts, "\n".join(current)]


# ── The run ──────────────────────────────────────────────────────────────────

def _stage(message: str) -> dict:
    return {"type": "stage", "message": message}


async def summarize(svc, entry: dict, style: str, custom_prompt: str) -> AsyncGenerator[dict, None]:
    """Summarize an archive entry with `svc`; yields events for the page.

    {"type": "stage", "message"}   what is going on
    {"type": "token", "text"}      a piece of the text (custom prompt only)
    {"type": "done", "summary"}    the result, structured or text

    Of a built-in style the page is not shown the answer while it is written:
    it is JSON, and its quotes are not checked yet. It is told how far the
    model has come instead. Raises ProviderError when there is no result.
    """
    segments = entry["segments"]
    lines = format_transcript(segments, entry.get("speaker_names") or {})
    if not lines:
        # A model asked to summarize nothing makes something up.
        raise ProviderModelError("There is no speech in this transcript to summarize.",
                                 provider=svc.provider_name())
    custom = custom_prompt if style == "custom" and custom_prompt.strip() else None
    if style not in STYLE_SECTIONS:
        style = "meeting"
    # The text itself decides; what Whisper detected covers the languages the
    # text check does not know.
    language = detect_language(segments) or entry.get("language")

    def prompt(transcript: str, part: tuple[int, int] | None = None) -> str:
        if custom:
            return custom_prompt_text(custom, transcript)
        return notes_prompt(style, language_name(language), transcript, part)

    yield _stage("Waiting for the model…")
    window = await svc.context_window()
    parts = split_lines(lines, window, estimate_tokens(prompt("", (1, 9))))
    if len(parts) > 1:
        larger = f" It could be loaded with up to {svc.max_context:,}." \
            if svc.max_context and svc.max_context > window else ""
        logger.info("Transcript does not fit %d tokens of context, summarizing in %d parts",
                    window, len(parts))
        yield _stage(f"The transcript does not fit the model's context window of {window:,} tokens."
                     f"{larger} Summarizing in {len(parts)} parts…")

    if custom:
        async for event in _free_text(svc, custom, prompt, parts):
            yield event
        return

    quotes = await asyncio.to_thread(Quotes, segments)
    schema = schema_for(style)
    results: list[dict | str] = []   # str: an answer that was not usable JSON
    for number, transcript in enumerate(parts, 1):
        prefix = f"Part {number} of {len(parts)}: " if len(parts) > 1 else ""
        yield _stage(f"{prefix}{'reading' if prefix else 'Reading'} the transcript…")
        answer, reported = "", None
        async for token in svc.stream_chat(
                prompt(transcript, (number, len(parts)) if len(parts) > 1 else None), schema=schema):
            answer += token
            items = answer.count('"quote"')
            if items != reported:
                reported = items
                so_far = f" {items} item{'s' if items != 1 else ''} so far" if items else ""
                yield _stage(f"{prefix}{'writing' if prefix else 'Writing'} the summary…{so_far}")
        parsed = parse_answer(answer, style)
        if parsed:
            # Looking up quotes that need the inexact search takes a moment.
            result = await asyncio.to_thread(
                build, parsed[0], style, language, quotes, svc.cut_off or not parsed[1])
            if not result:
                continue   # the empty form, filled in with nothing that says anything
        else:
            logger.warning("%s did not answer with usable JSON; keeping its text", svc.provider_name())
            result = strip_thinking(answer) or answer.strip()
        results.append(result)

    if not results:
        raise ProviderModelError(
            "The model found nothing to summarize in this transcript. Try again, or choose another "
            "model in Settings.", provider=svc.provider_name())
    if len(results) == 1:
        yield {"type": "done", "summary": results[0]}
        return
    if any(isinstance(r, str) for r in results):
        # Whatever the model wrote is better than nothing: all of it as text.
        yield {"type": "done", "summary": "\n\n".join(to_text(r) for r in results)}
        return

    # The items of all parts, with their checked quotes, are kept as they are.
    # Only the overview has to be written anew.
    yield _stage("Combining the parts…")
    intro, overview = _STYLE_INTRO[style]
    overviews = [r["overview"] for r in results if r["overview"]]
    request = _OVERVIEW_PROMPT.format(
        intro=intro, overview=overview,
        language=language_name(language) or "the language they are in") + "\n\n".join(overviews)
    combined = ""
    if overviews:
        try:
            async for token in svc.stream_chat(request):
                combined += token
        except Exception:
            # Whatever went wrong (a timeout, a lost connection), the notes on
            # all parts are done and must not be lost over two sentences.
            logger.warning("Could not combine the overviews of %d parts", len(results), exc_info=True)
            combined = ""
    combined = " ".join(strip_thinking(combined).split()) or " ".join(overviews)
    yield {"type": "done", "summary": join(results, combined)}


async def _free_text(svc, custom: str, prompt, parts: list[str]) -> AsyncGenerator[dict, None]:
    cut_off = False   # any of the answers, not only the last
    if len(parts) > 1:
        results = []
        for number, transcript in enumerate(parts, 1):
            yield _stage(f"Part {number} of {len(parts)}…")
            results.append("".join([token async for token in svc.stream_chat(prompt(transcript))]))
            cut_off = cut_off or svc.cut_off
        yield _stage("Combining the parts…")
        request = _COMBINE_PROMPT.replace(
            "{instructions}", custom.replace("{transcript}", "(the transcript)")
        ) + "\n\n".join(f"Part {i}:\n{strip_thinking(r)}" for i, r in enumerate(results, 1))
    else:
        yield _stage("Reading the transcript…")
        request = prompt(parts[0])
    text = ""
    async for token in svc.stream_chat(request):
        text += token
        yield {"type": "token", "text": token}
    text = strip_thinking(text) or text.strip()
    if svc.cut_off:
        text += "\n\n[The model's answer was cut off here.]"
    elif cut_off:
        text += "\n\n[The model's answer on a part of the recording was cut off; something may be missing.]"
    yield {"type": "done", "summary": text}
