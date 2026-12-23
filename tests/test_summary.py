"""Tests for app.summary — a model's answer becomes a checked summary."""
from __future__ import annotations

import json

import pytest

from app import summary as S
from app.summary import Quotes, build, detect_language, dumps, join, loads, parse_answer, schema_for


def turn(speaker: str, start: float, text: str, step: float = 0.5) -> dict:
    words = [{"word": " " + w, "start": start + i * step, "end": start + (i + 1) * step}
             for i, w in enumerate(text.split())]
    return {"speaker": speaker, "start": start, "end": words[-1]["end"], "text": text, "words": words}


SEGMENTS = [
    turn("SPEAKER_00", 0, "We ship the blue release on Friday, if the tests pass."),
    turn("SPEAKER_01", 10, "I will write the changelog tonight."),
    turn("SPEAKER_00", 20, "Good. So the budget is"),
    turn("SPEAKER_01", 23, "Mhm."),
    turn("SPEAKER_00", 24, "3,5 million for the whole year."),
    turn("SPEAKER_01", 90, "Remember: I will write the changelog tonight."),
]


# ── Transcript lines ─────────────────────────────────────────────────────────

def test_long_turns_are_split_at_sentence_ends_with_their_own_time():
    sentence = "This sentence has exactly ten words in it, I think."
    lines = S.transcript_lines([turn("SPEAKER_00", 5, " ".join([sentence] * 4), step=1)])
    assert [text for _, _, text in lines] == [f"{sentence} {sentence}"] * 2
    assert [start for start, _, _ in lines] == [5, 25]


def test_text_without_sentence_ends_is_split_too():
    lines = S.transcript_lines([turn("SPEAKER_00", 0, "word " * 300)])
    assert len(lines) > 4
    assert all(len(text) <= 285 for _, _, text in lines)


@pytest.mark.parametrize("segment, text", [
    ({"speaker": "SPEAKER_00", "start": 3, "end": 4, "text": "No timed words."}, "No timed words."),
    ({"speaker": "SPEAKER_00", "start": 3, "end": 4, "text": "a b",
      "words": [{"word": "a", "start": 3, "end": 3.5}, {"word": "b", "start": 3.5, "end": 4}]}, "a b"),
])
def test_words_without_times_or_spaces(segment, text):
    assert S.transcript_lines([segment]) == [(3, "SPEAKER_00", text)]


def test_segments_without_text_give_no_lines():
    assert S.transcript_lines([{"speaker": "SPEAKER_00", "start": 0, "end": 1, "text": "  "}]) == []


# ── Quotes ───────────────────────────────────────────────────────────────────

def test_quote_is_found_despite_case_and_punctuation_and_kept_as_transcribed():
    hit = Quotes(SEGMENTS).find("SHIP THE BLUE RELEASE ON FRIDAY")
    assert hit == {"quote": "ship the blue release on Friday,", "speaker": "SPEAKER_00", "start": 0.5}


@pytest.mark.parametrize("near, start", [(0, 10), (12, 10), (80, 90.5), (None, 10)])
def test_repeated_quote_is_placed_near_the_claimed_time(near, start):
    assert Quotes(SEGMENTS).find("I will write the changelog", near)["start"] == start


def test_nearly_literal_quote_is_replaced_by_what_was_said():
    hit = Quotes(SEGMENTS).find("We ship the blue version on Friday")
    assert hit["quote"] == "We ship the blue release on Friday,"


def test_quote_spans_a_listeners_interjection():
    assert Quotes(SEGMENTS).find("the budget is 3,5 million")["quote"] == "the budget is 3,5 million"


def test_quote_joined_with_dots_falls_back_to_its_longer_half():
    quote = "ship the blue release on Friday ... for the whole year"
    assert Quotes(SEGMENTS).find(quote)["quote"] == "ship the blue release on Friday,"


@pytest.mark.parametrize("quote", [
    "We cancel the red release on Monday",     # never said
    "the tests",                               # too short to prove anything
    "",
    "tests pass I will write",                 # two people
    "changelog tonight Remember I will",       # one person, 80 seconds apart
])
def test_what_was_not_said_is_not_found(quote):
    assert Quotes(SEGMENTS).find(quote) is None


@pytest.mark.parametrize("words, quote", [
    (["我们", "星期", "五", "发布", "新", "版本。"], "星期五发布新版本"),
    (["私", "たちは", "金曜日", "に", "公開", "します"], "金曜日に公開します"),
    (["เรา", "จะ", "ส่ง", "วัน", "ศุกร์"], "จะส่งวันศุกร์"),
])
def test_quotes_in_languages_written_without_spaces(words, quote):
    segment = {"speaker": "SPEAKER_00", "start": 0, "end": 6, "text": "".join(words),
               "words": [{"word": w, "start": i, "end": i + 1} for i, w in enumerate(words)]}
    assert S.transcript_lines([segment]) == [(0, "SPEAKER_00", "".join(words))]
    hit = Quotes([segment]).find(quote)
    assert hit["quote"].startswith(quote) and hit["start"] > 0


def test_quotes_in_an_empty_transcript():
    assert Quotes([]).find("anything at all here") is None


@pytest.mark.parametrize("value, seconds", [
    ("[12:34]", 754), ("12:34", 754), ("1:02:03", 3723), ("75:10", 4510), ("soon", None), (None, None), (12, None)])
def test_claimed_time(value, seconds):
    assert S._seconds(value) == seconds


# ── Parsing ──────────────────────────────────────────────────────────────────

ANSWER = {"overview": "All fine.", "points": [
    {"topic": "Release", "text": "Friday.", "t": "[00:00]", "quote": "We ship the blue release"},
    {"topic": "Budget", "text": "Set.", "t": "[00:24]", "quote": "million for the whole year"}]}
TEXT = json.dumps(ANSWER)


@pytest.mark.parametrize("answer", [
    TEXT,
    f"```json\n{TEXT}\n```",
    f"Here are {{your}} notes:\n{TEXT}\nAnything else?",
    f"<think>First, {{hm}}.</think>\n{TEXT}",
    TEXT.replace("}]}", "},]}"),                     # a comma too many
])
def test_whole_answers(answer):
    assert parse_answer(answer, "meeting") == (ANSWER, True)


def test_quotation_marks_nobody_escaped():
    answer = '{"overview": "He said "yes" to it.", "points": [{"topic": "A "big" one", "text": "x"}], "tasks": []}'
    data, whole = parse_answer(f"Notes:\n{answer}", "meeting")
    assert whole and data == {"overview": 'He said "yes" to it.', "points": [{"topic": 'A "big" one', "text": "x"}],
                              "tasks": []}


def test_line_break_inside_a_string():
    data, whole = parse_answer('{"overview": "two\nlines"}', "meeting")
    assert data == {"overview": "two\nlines"} and whole


@pytest.mark.parametrize("end", range(25, len(TEXT)))
def test_answer_broken_off_anywhere_keeps_what_was_complete(end):
    data, whole = parse_answer(TEXT[:end], "meeting")
    assert whole is False
    assert data["overview"] == "All fine."
    if end > TEXT.index('}, {"topic": "Budget"'):
        assert data["points"][0] == ANSWER["points"][0]


@pytest.mark.parametrize("answer", ["", "- just\n- text", "{", '{"other": 1}', "[1, 2]", '{"overview'])
def test_answers_without_usable_json(answer):
    assert parse_answer(answer, "meeting") is None


# ── Building ─────────────────────────────────────────────────────────────────

def make(data: dict, style="meeting", language="en", **kw):
    return build(data, style, language, Quotes(SEGMENTS), **kw)


def test_items_carry_the_checked_quote_its_time_and_speaker():
    summary = make(ANSWER)
    assert [s["key"] for s in summary["sections"]] == ["points"]
    assert summary["sections"][0]["items"][0] == {
        "label": "Release", "text": "Friday.", "due": "", "quote": "We ship the blue release",
        "speaker": "SPEAKER_00", "start": 0, "verified": True}


def test_item_with_an_invented_quote_is_marked_and_loses_the_quote():
    summary = make({"decisions": [{"text": "Stop.", "t": "[00:01]", "quote": "we stop everything right now"}]})
    item = summary["sections"][0]["items"][0]
    assert item["text"] == "Stop." and item["verified"] is False
    assert item["quote"] == "" and item["start"] is None
    assert "everything right now" not in json.dumps(summary)


def test_notable_quote_that_was_not_said_is_dropped():
    data = {"overview": "x", "quotes": [
        {"text": "Real", "t": "", "quote": "I will write the changelog"},
        {"text": "Invented", "t": "", "quote": "I never said a word of this"}]}
    items = make(data, "interview")["sections"][0]["items"]
    assert [i["text"] for i in items] == ["Real"]


def test_fields_of_the_wrong_type_do_no_harm():
    data = {"overview": 7, "points": "none", "decisions": [None, "x", {"text": ["a"]}, {"text": "ok", "quote": 3}],
            "tasks": {"text": "x"}, "invented": [{"text": "x"}]}
    summary = make(data)
    assert summary["overview"] == "7"
    assert [(s["key"], [i["text"] for i in s["items"]]) for s in summary["sections"]] == [("decisions", ["x", "ok"])]


@pytest.mark.parametrize("data", [{}, {"overview": ""}, {"overview": None, "points": []}])
def test_nothing_in_it(data):
    assert make(data) is None


def test_speaker_labels_get_their_stored_form():
    data = {"overview": "Speaker 01 and speaker_00 met.", "tasks": [
        {"owner": "SPEAKER 01", "text": "Write.", "due": None, "t": "", "quote": "write the changelog tonight"}]}
    summary = make(data)
    assert summary["overview"] == "SPEAKER_01 and SPEAKER_00 met."
    assert summary["sections"][0]["items"][0]["label"] == "SPEAKER_01"


def test_headings_follow_the_language():
    assert make(ANSWER, language="de")["sections"][0]["heading"] == "Wichtige Punkte"
    assert make(ANSWER, language="fr")["sections"][0]["heading"] == "Key points"
    assert make(ANSWER, language=None)["title"] == "Summary"


def test_join_keeps_order_and_drops_repetitions():
    def person(text):
        return {"speaker": "SPEAKER_00", "text": text, "t": "", "quote": "We ship the blue release"}
    a = make({**ANSWER, "participants": [person("Host")]})
    b = make({"overview": "More.", "points": [ANSWER["points"][1]], "decisions": [{"text": "Go.", "quote": ""}],
              "participants": [person("The host")]}, incomplete=True)
    whole = join([a, b], "Together.")
    assert whole["overview"] == "Together." and whole["parts"] == 2 and whole["incomplete"] is True
    assert [(s["key"], [i["text"] for i in s["items"]]) for s in whole["sections"]] == [
        ("points", ["Friday.", "Set."]), ("decisions", ["Go."]), ("participants", ["Host"])]


@pytest.mark.parametrize("style", S.STYLE_SECTIONS)
def test_schema_is_strict_all_the_way_down(style):
    """What OpenAI and Anthropic demand of a schema, or answer with a 400."""
    def check(node):
        if node["type"] == "object":
            assert node["additionalProperties"] is False
            assert node["required"] == list(node["properties"])
            for child in node["properties"].values():
                check(child)
        elif node["type"] == "array":
            check(node["items"])
    schema = schema_for(style)
    check(schema)
    assert list(schema["properties"]) == ["overview", *S.STYLE_SECTIONS[style]]


# ── Language ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("language, text", [
    ("de", "Also ich glaube, das ist nicht so schwer, wir haben das ja auch schon einmal mit den anderen gemacht."),
    ("en", "So I think that is not so hard, we have done it with the others and it was fine for all of them."),
    ("fr", "Je pense que ce n'est pas si difficile, nous avons fait la même chose avec les autres et c'est bien."),
    ("es", "Creo que no es tan difícil, lo hemos hecho con los otros y para mí está muy bien, pero hay que ver."),
    ("it", "Penso che non sia così difficile, lo abbiamo fatto con gli altri e per me è una cosa che va bene."),
    ("pt", "Eu acho que não é tão difícil, a gente fez isso com os outros e para mim está bem, mas você decide."),
    ("nl", "Ik denk dat het niet zo moeilijk is, we hebben het met de anderen gedaan en het was voor mij goed."),
    (None, "Myślę, że to nie jest takie trudne, zrobiliśmy to już z innymi i dla mnie wszystko było w porządku."),
    (None, "Strong " * 200),        # what Whisper makes of noise
    (None, "Ja, hallo."),           # too little to tell
])
def test_detect_language(language, text):
    assert detect_language([{"text": text}]) == language


def test_language_names():
    assert S.language_name("de") == "German"
    assert S.language_name("pl") == "Polish"       # known to Whisper only
    assert S.language_name("xx") is None and S.language_name(None) is None


# ── Storing and writing ──────────────────────────────────────────────────────

def test_storage_round_trip():
    summary = make(ANSWER, language="de")
    assert loads(dumps(summary)) == summary


@pytest.mark.parametrize("text", ["- old\n- bullets", '{"a": 1}', "{broken", '{"format": "nota-summary"}', "", None])
def test_anything_else_in_the_column_stays_text(text):
    assert loads(text) == text


def written(**kw):
    return make({"overview": "All fine.", "tasks": [
        {"owner": "SPEAKER_01", "text": "Write it.", "due": "tonight", "quote": "write the changelog tonight"}],
        "decisions": [{"text": "Stop.", "quote": "never said at all"}]}, **kw)


def test_to_text():
    assert S.to_text(written()) == (
        "All fine.\n\n"
        "Decisions\n- Stop.\n  [no matching passage in the transcript]\n\n"
        "Action items\n- SPEAKER_01: Write it. (tonight)\n"
        '  "write the changelog tonight." (SPEAKER_01, 00:11)')


def test_to_markdown():
    assert S.to_markdown(written(incomplete=True)) == (
        "*The model's answer was cut off; this summary is incomplete.*\n\nAll fine.\n\n"
        "### Decisions\n\n- Stop.\n  *(no matching passage in the transcript)*\n\n"
        "### Action items\n\n- **SPEAKER_01:** Write it. *(tonight)*\n"
        '  > "write the changelog tonight." — SPEAKER_01 `00:11`')


def test_plain_text_summaries_are_written_as_they_are():
    assert S.to_text("- a\n- b\n") == S.to_markdown("- a\n- b\n") == "- a\n- b"
