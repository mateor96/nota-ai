"""Transcript exports.

The readable formats (TXT, Markdown, SRT) follow the reading layout of
app/layout.py, the same one the page shows: a speaker is named when the
speaker changes, a long turn comes as paragraphs, and a listener's "mhm"
inside it stays in place, marked with who said it. JSON carries the stored
speaker turns unchanged and the paragraphs next to them.

TXT, Markdown and JSON take the entry's summary, if it has one, and put it
before the transcript. SRT is timed text and has no place for it. Without a
summary the output is the transcript alone.

Speaker labels are written as stored (SPEAKER_00); the page puts the names
the user gave in their place when it saves a download.
"""
from __future__ import annotations

from .layout import blocks, run_text, run_times
from .merge import sentences
from .summary import summary_heading, to_markdown as summary_markdown, to_text as summary_text

# Subtitles shorter than this are joined to the sentence next to them, unless
# that is as far away as this. Whisper gives one word in a hundred no duration
# at all; a "Ja." of its own then makes a cue that no player ever shows.
_CUE_MIN_S = 1.0


def _pieces(segments: list[dict], block: dict, paragraph: dict) -> list[dict]:
    """A paragraph as stretches of one speaker, in the order they were said:
    the block's speaker, an interjection, the block's speaker again, ..."""
    pieces: list[dict] = []
    for run in paragraph["runs"]:
        text = run_text(segments, run).strip()
        if not text:
            continue
        start, end = run_times(segments, run)
        seg = segments[run["segment"]]
        words = (seg.get("words") or [])[run["from"]:run["to"]]
        last = pieces[-1] if pieces else None
        # Two runs of one speaker in a row are one stretch - unless one of them
        # is a segment without timed words, which cannot be cut into sentences
        # together with the other.
        if last and last["speaker"] == run["speaker"] and last["words"] and words:
            last["text"] += " " + text
            last["end"] = end
            last["words"] += words
        else:
            pieces.append({"speaker": run["speaker"], "start": start, "end": end,
                           "text": text, "words": list(words),
                           "inline": run["speaker"] != block["speaker"]})
    return pieces


def _paragraph_text(segments: list[dict], block: dict, paragraph: dict, inline) -> str:
    return " ".join(
        inline(p["speaker"], p["text"]) if p["inline"] else p["text"]
        for p in _pieces(segments, block, paragraph)
    )


def to_txt(segments: list[dict], summary: str | dict | None = None) -> str:
    """One paragraph per blank-line-separated block of text. A paragraph that
    starts with "SPEAKER_xx:" begins that speaker's turn; one without goes on
    with the same speaker. Interjections read [SPEAKER_xx: Mhm.]."""
    out = []
    for block in blocks(segments):
        for k, paragraph in enumerate(block["paragraphs"]):
            text = _paragraph_text(segments, block, paragraph, lambda who, said: f"[{who}: {said}]")
            out.append(f"{block['speaker']}: {text}" if k == 0 else text)
    if summary:
        titles = [summary_heading(summary, key).upper() for key in ("title", "transcript")]
        out = [titles[0], summary_text(summary), titles[1], *out]
    return "\n\n".join(out)


def to_json(segments: list[dict], summary: str | dict | None = None) -> dict:
    paragraphs = []
    for block in blocks(segments):
        for paragraph in block["paragraphs"]:
            pieces = _pieces(segments, block, paragraph)
            paragraphs.append({
                "speaker": block["speaker"],
                "start": paragraph["start"],
                "end": paragraph["end"],
                "text": " ".join(p["text"] for p in pieces if not p["inline"]),
                "interjections": [
                    {"speaker": p["speaker"], "start": p["start"], "end": p["end"], "text": p["text"]}
                    for p in pieces if p["inline"]
                ],
            })
    return {
        "speakers": sorted({s["speaker"] for s in segments}),
        # The speaker turns as stored: who said which word when.
        "segments": [
            {
                "speaker": s["speaker"],
                "start": s["start"],
                "end": s["end"],
                "text": s["text"],
                "words": s.get("words", []),
            }
            for s in segments
        ],
        # The same transcript as it is laid out for reading. Consecutive
        # paragraphs of one speaker belong to one turn.
        "paragraphs": paragraphs,
        # Text, or the structure described in app/summary.py.
        **({"summary": summary} if summary else {}),
    }


def _cue_spans(words: list[dict]) -> list[tuple[int, int]]:
    """The sentences of one stretch of speech, very short ones joined to a
    neighbour, as (first, one past last) index pairs."""
    def brief(a: int, b: int) -> bool:
        return words[b - 1]["end"] - words[a]["start"] < _CUE_MIN_S

    spans: list[tuple[int, int]] = []
    for a, b in sentences(words):
        if spans and (brief(*spans[-1]) or brief(a, b)) \
                and words[a]["start"] - words[a - 1]["end"] < _CUE_MIN_S:
            spans[-1] = (spans[-1][0], b)
        else:
            spans.append((a, b))
    return spans


def to_srt(segments: list[dict]) -> str:
    """One cue per sentence, each with its speaker; sentences too short to be
    read are joined to the one next to them. Subtitles are timed text, so an
    interjection is a cue of its own at its own time rather than a bracket
    inside someone else's cue."""
    cues: list[tuple[float, float, str]] = []
    for block in blocks(segments):
        for paragraph in block["paragraphs"]:
            for piece in _pieces(segments, block, paragraph):
                words = piece["words"]
                if not words:                      # a segment without timed words
                    cues.append((piece["start"], piece["end"], f"{piece['speaker']}: {piece['text']}"))
                    continue
                for a, b in _cue_spans(words):
                    text = "".join(w.get("word", "") or "" for w in words[a:b]).strip()
                    if text:
                        cues.append((words[a]["start"], words[b - 1]["end"], f"{piece['speaker']}: {text}"))
    lines = []
    for i, (start, end, text) in enumerate(cues, 1):
        if end <= start:       # Whisper gives some words no length; players skip such a cue
            following = min((s for s, _, _ in cues if s > start), default=start + _CUE_MIN_S)
            end = min(start + _CUE_MIN_S, following)
        lines += [str(i), f"{_srt_time(start)} --> {_srt_time(end)}", text, ""]
    return "\n".join(lines)


def to_markdown(segments: list[dict], summary: str | dict | None = None) -> str:
    """Like to_txt, with the time each paragraph starts at. Interjections
    read *(SPEAKER_xx: Mhm.)*."""
    out = []
    for block in blocks(segments):
        for k, paragraph in enumerate(block["paragraphs"]):
            text = _paragraph_text(segments, block, paragraph, lambda who, said: f"*({who}: {said})*")
            stamp = f"`{_ts(paragraph['start'])}`"
            out.append(f"**{block['speaker']}** {stamp}: {text}" if k == 0 else f"{stamp} {text}")
    if summary:
        out = [f"## {summary_heading(summary, 'title')}", summary_markdown(summary),
               f"## {summary_heading(summary, 'transcript')}", *out]
    return "\n\n".join(out)


def _srt_time(seconds: float) -> str:
    # Rounded once, as a whole: 3.32 is 3.3199999 in binary, and cutting it off
    # gave ,319.
    s, ms = divmod(round(seconds * 1000), 1000)
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _ts(seconds: float) -> str:
    m = int(seconds // 60)
    s = int(seconds % 60)
    return f"{m:02d}:{s:02d}"
