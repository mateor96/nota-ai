"""Tests for app.export — transcript format conversions."""
from __future__ import annotations

import pytest

from app.export import to_json, to_markdown, to_srt, to_txt
from app.export import _srt_time, _ts


SEGS = [
    {"speaker": "SPEAKER_00", "start": 0.0,    "end": 2.5,  "text": "Hello",
     "words": [{"word": "Hello", "start": 0.0, "end": 2.5}]},
    {"speaker": "SPEAKER_01", "start": 3.0,    "end": 5.5,  "text": "Hi back"},
    {"speaker": "SPEAKER_00", "start": 65.123, "end": 70.0, "text": "Bye"},
]


# ── to_txt ───────────────────────────────────────────────────────────────────

def test_to_txt_joins_speaker_text_blocks():
    out = to_txt(SEGS)
    assert "SPEAKER_00: Hello" in out
    assert "SPEAKER_01: Hi back" in out
    assert out.count("\n\n") == 2  # 3 segments → 2 separators


def test_to_txt_empty():
    assert to_txt([]) == ""


# ── to_json ──────────────────────────────────────────────────────────────────

def test_to_json_includes_sorted_speakers():
    out = to_json(SEGS)
    assert out["speakers"] == ["SPEAKER_00", "SPEAKER_01"]


def test_to_json_includes_all_segments():
    out = to_json(SEGS)
    assert len(out["segments"]) == 3
    assert out["segments"][0]["speaker"] == "SPEAKER_00"
    assert out["segments"][0]["text"]    == "Hello"


def test_to_json_words_default_empty_list():
    out = to_json(SEGS)
    assert out["segments"][1]["words"] == []  # no "words" key on input


def test_to_json_empty():
    assert to_json([]) == {"speakers": [], "segments": [], "paragraphs": []}


# ── to_srt ───────────────────────────────────────────────────────────────────

def test_to_srt_numbers_segments_from_1():
    out = to_srt(SEGS)
    lines = out.split("\n")
    assert lines[0] == "1"
    assert lines[4] == "2"
    assert lines[8] == "3"


def test_to_srt_uses_hh_mm_ss_comma_ms_format():
    out = to_srt(SEGS)
    assert "00:00:00,000 --> 00:00:02,500" in out
    assert "00:01:05,123 --> 00:01:10,000" in out


def test_srt_time_zero():
    assert _srt_time(0) == "00:00:00,000"


def test_srt_time_with_milliseconds():
    assert _srt_time(125.456) == "00:02:05,456"


@pytest.mark.parametrize("seconds, expected", [
    (3.32, "00:00:03,320"),            # 3.3199999... in binary
    (59.9996, "00:01:00,000"),         # rounding carries into the minute
])
def test_srt_time_is_rounded_not_cut_off(seconds, expected):
    assert _srt_time(seconds) == expected


@pytest.mark.parametrize("next_start, end", [(2.4, "00:00:02,400"), (9.0, "00:00:03,000")])
def test_to_srt_gives_a_word_without_length_a_cue_that_can_be_shown(next_start, end):
    def turn(speaker, start, stop, word):
        return {"speaker": speaker, "start": start, "end": stop, "text": word,
                "words": [{"word": f" {word}", "start": start, "end": stop, "speaker": speaker}]}
    out = to_srt([turn("SPEAKER_00", 2.0, 2.0, "Stop."), turn("SPEAKER_01", next_start, next_start + 2, "Warum?")])
    assert out.split("\n")[1] == f"00:00:02,000 --> {end}"


def test_srt_time_over_hour():
    assert _srt_time(3661.5) == "01:01:01,500"


# ── to_markdown ──────────────────────────────────────────────────────────────

def test_to_markdown_uses_bold_speaker_and_timestamp():
    out = to_markdown(SEGS)
    assert "**SPEAKER_00** `00:00`: Hello" in out
    assert "**SPEAKER_00** `01:05`: Bye" in out


def test_ts_format():
    assert _ts(0)     == "00:00"
    assert _ts(65)    == "01:05"
    assert _ts(3600)  == "60:00"


# ── The reading layout in the exports ────────────────────────────────────────
# A monologue of two paragraphs with a listener's "Mhm." in the first, then an
# answer. Synthetic; `_turn` builds a stored speaker turn.

def _turn(speaker, text, start, step=0.4, pauses=None):
    words, t = [], start
    for k, token in enumerate(text.split()):
        t += (pauses or {}).get(k, 0.0)
        words.append({"word": " " + token, "start": round(t, 3), "end": round(t + 0.3, 3), "speaker": speaker})
        t += step
    return {"speaker": speaker, "start": words[0]["start"], "end": words[-1]["end"],
            "text": "".join(w["word"] for w in words).strip(), "words": words}


def _sentence(n, tag):
    text = " ".join(f"{tag}{k}" for k in range(n)) + "."
    return text[0].upper() + text[1:]


_OPENING = _turn("SPEAKER_00", "Wir fangen jetzt an und", 0.0)
_SIGNAL = _turn("SPEAKER_01", "Mhm.", 2.1)
_REST = _turn("SPEAKER_00", _sentence(16, "a") + " " + _sentence(20, "b"), 2.6, pauses={16: 2.0})
_ANSWER = _turn("SPEAKER_01", "Das klingt gut. Machen wir so.", 20.0)
TALK = [_OPENING, _SIGNAL, _REST, _ANSWER]
_FIRST = "Wir fangen jetzt an und {} " + _sentence(16, "a")
_SECOND = _sentence(20, "b")


def test_to_txt_names_the_speaker_only_when_the_speaker_changes():
    assert to_txt(TALK).split("\n\n") == [
        "SPEAKER_00: " + _FIRST.format("[SPEAKER_01: Mhm.]"),
        _SECOND,
        "SPEAKER_01: Das klingt gut. Machen wir so.",
    ]


def test_to_markdown_gives_every_paragraph_its_time():
    second_start = _REST["words"][16]["start"]
    assert to_markdown(TALK).split("\n\n") == [
        "**SPEAKER_00** `00:00`: " + _FIRST.format("*(SPEAKER_01: Mhm.)*"),
        f"`{_ts(second_start)}` " + _SECOND,
        "**SPEAKER_01** `00:20`: Das klingt gut. Machen wir so.",
    ]


def test_to_srt_has_one_cue_per_sentence_and_interjections_as_their_own_cue():
    cues = [block.split("\n") for block in to_srt(TALK).strip().split("\n\n")]
    assert [c[0] for c in cues] == ["1", "2", "3", "4", "5", "6"]
    assert [c[2] for c in cues] == [
        "SPEAKER_00: Wir fangen jetzt an und",
        "SPEAKER_01: Mhm.",
        "SPEAKER_00: " + _sentence(16, "a"),
        "SPEAKER_00: " + _SECOND,
        "SPEAKER_01: Das klingt gut.",
        "SPEAKER_01: Machen wir so.",
    ]
    words = _REST["words"]
    assert cues[1][1] == f"{_srt_time(_SIGNAL['start'])} --> {_srt_time(_SIGNAL['end'])}"
    assert cues[2][1] == f"{_srt_time(words[0]['start'])} --> {_srt_time(words[15]['end'])}"
    assert cues[3][1] == f"{_srt_time(words[16]['start'])} --> {_srt_time(words[35]['end'])}"


def _cues(segments):
    return [tuple(block.split("\n")[1:]) for block in to_srt(segments).strip().split("\n\n")]


def test_to_srt_joins_a_sentence_too_short_to_be_read_to_its_neighbour():
    # Whisper gave "Ja." no duration at all. As a cue of its own it would
    # never be shown; it goes with the sentence after it.
    seg = _turn("SPEAKER_00", "Ja. Das machen wir gleich so.", 0.0)
    seg["words"][0]["end"] = seg["words"][0]["start"]
    assert _cues([seg]) == [(f"{_srt_time(0.0)} --> {_srt_time(seg['end'])}", "SPEAKER_00: Ja. Das machen wir gleich so.")]
    # ... or before it, at the end of a stretch.
    seg = _turn("SPEAKER_00", "Das machen wir gleich so. Genau.", 0.0)
    assert [text for _, text in _cues([seg])] == ["SPEAKER_00: Das machen wir gleich so. Genau."]


def test_to_srt_does_not_stretch_a_cue_across_a_silence():
    seg = _turn("SPEAKER_00", "Ja. Das machen wir gleich so.", 0.0, pauses={1: 8.0})
    assert [text for _, text in _cues([seg])] == ["SPEAKER_00: Ja.", "SPEAKER_00: Das machen wir gleich so."]


def test_to_json_keeps_the_stored_turns_and_adds_the_paragraphs():
    out = to_json(TALK)
    assert out["segments"] == TALK                    # who said which word when: unchanged
    assert out["speakers"] == ["SPEAKER_00", "SPEAKER_01"]
    words = _REST["words"]
    assert out["paragraphs"] == [
        {"speaker": "SPEAKER_00", "start": 0.0, "end": words[15]["end"],
         "text": "Wir fangen jetzt an und " + _sentence(16, "a"),
         "interjections": [{"speaker": "SPEAKER_01", "start": _SIGNAL["start"], "end": _SIGNAL["end"],
                            "text": "Mhm."}]},
        {"speaker": "SPEAKER_00", "start": words[16]["start"], "end": words[35]["end"],
         "text": _SECOND, "interjections": []},
        {"speaker": "SPEAKER_01", "start": 20.0, "end": _ANSWER["end"],
         "text": "Das klingt gut. Machen wir so.", "interjections": []},
    ]


def test_exports_contain_every_word_exactly_once():
    said = " ".join(seg["text"] for seg in TALK).split()
    for export in (to_txt, to_markdown, to_srt):
        text = export(TALK)
        for token in ("SPEAKER_00:", "SPEAKER_01:", "[", "]", "*(", ")*", "**SPEAKER_00**", "**SPEAKER_01**"):
            text = text.replace(token, " ")
        kept = [t for t in text.split() if not t.isdigit() and "-->" not in t
                and not (":" in t and t.replace(":", "").replace(",", "").replace("`", "").isdigit())]
        assert sorted(kept) == sorted(said), export.__name__


def test_exports_of_turns_without_word_timestamps():
    # The shape of hand-made or very old data: text only. One paragraph and
    # one subtitle cue per turn, as before.
    old = [
        {"speaker": "SPEAKER_00", "start": 0.0, "end": 2.5, "text": "Hello there. How are you?"},
        {"speaker": "SPEAKER_01", "start": 3.0, "end": 5.5, "text": "Fine."},
    ]
    assert to_txt(old) == "SPEAKER_00: Hello there. How are you?\n\nSPEAKER_01: Fine."
    assert to_markdown(old) == "**SPEAKER_00** `00:00`: Hello there. How are you?\n\n**SPEAKER_01** `00:03`: Fine."
    assert to_srt(old).split("\n") == [
        "1", "00:00:00,000 --> 00:00:02,500", "SPEAKER_00: Hello there. How are you?", "",
        "2", "00:00:03,000 --> 00:00:05,500", "SPEAKER_01: Fine.", "",
    ]
    assert [p["text"] for p in to_json(old)["paragraphs"]] == ["Hello there. How are you?", "Fine."]


def test_a_replaced_word_is_exported_as_its_replacement():
    from app import glossary

    segs = [_turn("SPEAKER_00", "Wir nutzen Sefirin jeden Tag.", 0.0)]
    replaced, _ = glossary.replace(segs, glossary.matcher("Sefirin", "Zephyrine"), "Zephyrine", 1)
    assert to_txt(replaced) == "SPEAKER_00: Wir nutzen Zephyrine jeden Tag."
    assert "SPEAKER_00: Wir nutzen Zephyrine jeden Tag." in to_srt(replaced)
    assert to_json(replaced)["paragraphs"][0]["text"] == "Wir nutzen Zephyrine jeden Tag."
    assert to_json(replaced)["segments"][0]["words"][2]["original"][0]["word"] == " Sefirin"


# ── With a summary ───────────────────────────────────────────────────────────

SUMMARY = {
    "format": "nota-summary", "version": 1, "style": "meeting", "language": "de", "title": "Zusammenfassung",
    "overview": "Kurz.", "incomplete": False, "parts": 1, "sections": [
        {"key": "points", "heading": "Wichtige Punkte", "items": [
            {"label": "Gruß", "text": "SPEAKER_01 grüßt.", "due": "", "quote": "Hi back",
             "speaker": "SPEAKER_01", "start": 3.0, "verified": True}]}]}


def test_summary_comes_before_the_transcript_in_its_own_language():
    assert to_txt(SEGS, SUMMARY) == (
        'ZUSAMMENFASSUNG\n\nKurz.\n\nWichtige Punkte\n- Gruß: SPEAKER_01 grüßt.\n  "Hi back" (SPEAKER_01, 00:03)'
        "\n\nTRANSKRIPT\n\n" + to_txt(SEGS))
    assert to_markdown(SEGS, SUMMARY) == (
        "## Zusammenfassung\n\nKurz.\n\n### Wichtige Punkte\n\n- **Gruß:** SPEAKER_01 grüßt.\n"
        '  > "Hi back" — SPEAKER_01 `00:03`\n\n## Transkript\n\n' + to_markdown(SEGS))
    assert to_json(SEGS, SUMMARY) == {**to_json(SEGS), "summary": SUMMARY}


def test_no_summary_leaves_the_exports_as_they_are():
    for empty in (None, ""):
        assert "TRANSCRIPT" not in to_txt(SEGS, empty)
        assert "##" not in to_markdown(SEGS, empty)
        assert "summary" not in to_json(SEGS, empty)
