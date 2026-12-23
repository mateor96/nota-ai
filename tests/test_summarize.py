"""Tests for app.summarize — prompts, fitting the context window, and the run."""
from __future__ import annotations

import json

import pytest

from app.services.exceptions import ProviderError, ProviderModelError, ProviderUnavailableError
from app.services.tokens import estimate_tokens
from app.summarize import custom_prompt_text, format_transcript, notes_prompt, split_lines, summarize
from app.summary import STYLE_SECTIONS

GERMAN = "Also ich glaube, das ist nicht so schwer, und wir haben das ja auch schon einmal gemacht."


def seg(i: int, text: str = GERMAN) -> dict:
    return {"speaker": f"SPEAKER_0{i % 2}", "start": i * 10.0, "end": i * 10.0 + 9, "text": text, "words": []}


def entry(n: int = 2, **kw) -> dict:
    return {"segments": [seg(i) for i in range(n)], "speaker_names": {}, "language": None, **kw}


def notes(overview="Kurz.", quote="das ist nicht so schwer", t="[00:00]", text="Punkt") -> str:
    return json.dumps({"overview": overview, "points": [{"topic": "T", "text": text, "t": t, "quote": quote}]})


class Model:
    """A provider that answers from a list, one answer per request."""

    def __init__(self, *answers, window=None, cut_off=False, max_context=None):
        self.answers = list(answers)
        self.window, self.cut_off, self.max_context = window, cut_off, max_context
        self.prompts: list[str] = []
        self.schemas: list = []

    def provider_name(self):
        return "fake/model"

    async def context_window(self):
        return self.window

    async def stream_chat(self, prompt, schema=None):
        self.prompts.append(prompt)
        self.schemas.append(schema)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        for i in range(0, len(answer), 20):
            yield answer[i:i + 20]


async def run(model, item=None, style="meeting", custom="") -> list[dict]:
    return [e async for e in summarize(model, item or entry(), style, custom)]


def stages(events) -> list[str]:
    return [e["message"] for e in events if e["type"] == "stage"]


# ── Transcript in the prompt ─────────────────────────────────────────────────

def test_format_transcript_names_and_times():
    segments = [
        {"speaker": "SPEAKER_00", "start": 65.7, "end": 66, "text": "A"},
        {"speaker": "SPEAKER_01", "start": 3601.4, "end": 3602, "text": "B"},   # minutes go past 60
        {"speaker": "SPEAKER_01", "start": 3603, "end": 3604, "text": "  "},
        {"text": "C"},                                                          # malformed
    ]
    assert format_transcript(segments, {"SPEAKER_00": "Alex", "SPEAKER_01": None}) == [
        "[01:05] Alex: A", "[60:01] SPEAKER_01: B", "[00:00] Alex: C"]
    assert format_transcript([], {}) == []


# ── Prompts ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("style, words", [
    ("meeting", "recorded meeting"), ("call", "phone call"), ("interview", "interview"), ("lecture", "lecture")])
def test_every_style_asks_for_its_sections_in_the_language(style, words):
    prompt = notes_prompt(style, "German", "THE TRANSCRIPT")
    assert words in prompt and "in German" in prompt
    assert prompt.endswith("TRANSCRIPT:\nTHE TRANSCRIPT")
    for key in ("overview", *STYLE_SECTIONS[style]):
        assert f"- {key}: " in prompt
    assert "{" not in prompt


def test_unknown_language_is_the_transcripts():
    assert "in the language the transcript is in" in notes_prompt("call", None, "x")


@pytest.mark.parametrize("custom", [
    'Answer as JSON like {"topics": [], "actions": []}.\n\n{transcript}',   # named field → KeyError
    "Fill in the blanks: {} and {0}.\n{transcript}",                         # positional → IndexError
    "Use {curly} names and a lone { brace.\n{transcript}",                   # unbalanced → ValueError
    "Literal {{braces}} stay.\n{transcript}",
    'No placeholder at all, but braces: {"a": 1}',
])
def test_custom_prompt_with_braces_is_taken_literally(custom):
    """A custom prompt is free text: its own braces are not format fields."""
    out = custom_prompt_text(custom, "THE WORDS")
    assert "THE WORDS" in out and "{transcript}" not in out
    for part in custom.split("{transcript}"):
        assert part.rstrip() in out


def test_transcript_with_braces_is_inserted_verbatim_and_once():
    transcript = '[00:01] A: the config is {"a": {"b": 1}} and {transcript} and {0}'
    for out in (custom_prompt_text("Go:\n{transcript}\nEnd.", transcript), notes_prompt("meeting", None, transcript)):
        assert out.count(transcript) == 1
        assert out.count("{transcript}") == 1   # the one inside the transcript


# ── Fitting the context window ───────────────────────────────────────────────

LINES = [f"[{i:02d}:00] SPEAKER_00: " + "word " * 40 for i in range(100)]


@pytest.mark.parametrize("window", [None, 32_000, 200_000])
def test_one_part_if_it_fits_or_nobody_knows(window):
    assert split_lines(LINES, window, 500) == ["\n".join(LINES)]


@pytest.mark.parametrize("window", [2_048, 4_096, 8_192])
def test_parts_fit_the_window_with_prompt_and_answer(window):
    parts = split_lines(LINES, window, 500)
    assert len(parts) > 1
    assert "\n".join(parts) == "\n".join(LINES)           # nothing lost, no line cut
    sizes = [estimate_tokens(p) for p in parts]
    assert max(sizes) + 500 + window // 3 <= window
    assert min(sizes) > max(sizes) / 3                     # no scrap at the end


def test_estimate_errs_on_the_high_side():
    # Measured with the tokenizer of a current model: 3.0 to 3.3 characters each.
    assert estimate_tokens(GERMAN * 100) >= len(GERMAN * 100) / 3.0
    assert estimate_tokens("日本語" * 100) >= 300


# ── The run ──────────────────────────────────────────────────────────────────

async def test_one_request_with_the_whole_transcript():
    model = Model(notes(), window=100_000)
    events = await run(model, entry(400))                   # over 30,000 characters
    assert len(model.prompts) == 1
    assert model.prompts[0].count("[") > 400
    assert model.schemas[0]["properties"].keys() == {"overview", *STYLE_SECTIONS["meeting"]}
    assert events[-1]["summary"]["parts"] == 1


async def test_progress_is_told_without_showing_the_answer():
    events = await run(Model(notes()))
    assert {e["type"] for e in events} == {"stage", "done"}
    assert stages(events) == ["Waiting for the model…", "Reading the transcript…", "Writing the summary…",
                              "Writing the summary… 1 item so far"]


@pytest.mark.parametrize("item, name", [
    (entry(), "German"),
    (entry(language="en"), "German"),       # the text decides, not what Whisper took it for
    ({**entry(), "segments": [seg(0, "Myślę, że to nie jest trudne.")], "language": "pl"}, "Polish"),
    ({**entry(), "segments": [seg(0, "Myślę, że to nie jest trudne.")]}, "the language the transcript is in"),
])
async def test_language(item, name):
    model = Model(notes())
    await run(model, item)
    assert f"Write every text value in {name}." in model.prompts[0]


async def test_known_names_are_used_and_unknown_speakers_keep_their_label():
    model = Model(notes())
    await run(model, entry(speaker_names={"SPEAKER_00": "Alex"}))
    assert "] Alex: " in model.prompts[0] and "] SPEAKER_01: " in model.prompts[0]


async def test_unusable_answer_is_kept_as_text():
    events = await run(Model("<think>hm</think>- a point\n- another"))
    assert events[-1] == {"type": "done", "summary": "- a point\n- another"}


@pytest.mark.parametrize("answer", [
    '{"overview": "", "points": [], "decisions": []}',
    '{"overview": " ", "points": [{"topic": "T", "text": "", "t": "", "quote": ""}]}',
])
async def test_an_empty_form_is_not_a_summary(answer):
    with pytest.raises(ProviderModelError, match="nothing to summarize"):
        await run(Model(answer))


async def test_answer_that_was_cut_off_is_marked():
    assert (await run(Model(notes(), cut_off=True)))[-1]["summary"]["incomplete"] is True
    broken = (await run(Model(notes()[:-1])))[-1]["summary"]
    assert broken["incomplete"] is True and broken["sections"][0]["items"][0]["verified"] is True


@pytest.mark.parametrize("style, custom", [("nonsense", ""), ("custom", "  ")])
async def test_unknown_style_and_empty_custom_prompt_mean_meeting(style, custom):
    assert (await run(Model(notes()), style=style, custom=custom))[-1]["summary"]["style"] == "meeting"


async def test_nothing_is_asked_about_a_transcript_without_speech():
    model = Model()
    with pytest.raises(ProviderModelError, match="no speech"):
        await run(model, entry(0))
    assert model.prompts == []


async def test_provider_errors_reach_the_caller():
    with pytest.raises(ProviderError, match="broken"):
        await run(Model(ProviderModelError("broken")))


# ── Transcripts larger than the window ───────────────────────────────────────

async def test_parts_are_joined_and_only_the_overview_is_written_anew():
    n = len(split_lines(format_transcript(entry(150)["segments"], {}), 4_096, 650))
    model = Model(*[notes(f"Teil {i}.", t=f"[{i * 5:02d}:00]", text=f"Punkt {i}") for i in range(n)],
                  "Alles\nzusammen.", window=4_096, max_context=65_536)
    events = await run(model, entry(150))
    summary = events[-1]["summary"]

    assert len(model.prompts) == n + 1
    assert f"This is part 2 of {n} of the recording." in model.prompts[1]
    assert model.schemas[-1] is None and "Teil 0.\n\nTeil 1." in model.prompts[-1]
    assert summary["overview"] == "Alles zusammen." and summary["parts"] == n
    items = summary["sections"][0]["items"]
    assert [i["text"] for i in items] == [f"Punkt {i}" for i in range(n)]
    # Quotes are placed in the whole recording, not in the part.
    assert [i["start"] for i in items] == [i * 300 for i in range(n)]
    assert any("4,096 tokens. It could be loaded with up to 65,536." in s for s in stages(events))


@pytest.mark.parametrize("error", [
    ProviderModelError("no"), ProviderUnavailableError("timed out"), OSError("connection lost")])
async def test_overviews_are_strung_together_if_they_cannot_be_combined(error):
    model = Model(*[notes(f"Teil {i}.") for i in range(20)], window=4_096)
    n = len(split_lines(format_transcript(entry(150)["segments"], {}), 4_096, 650))
    model.answers[n] = error
    summary = (await run(model, entry(150)))[-1]["summary"]
    assert summary["overview"] == " ".join(f"Teil {i}." for i in range(n))


async def test_one_unusable_part_does_not_cost_the_others():
    n = len(split_lines(format_transcript(entry(150)["segments"], {}), 4_096, 650))
    model = Model(notes("Teil 0."), "just text", *[notes("Rest.") for _ in range(n - 2)], window=4_096)
    summary = (await run(model, entry(150)))[-1]["summary"]
    assert isinstance(summary, str)
    assert summary.index("Teil 0.") < summary.index("just text") < summary.index("Rest.")


# ── Custom prompt ────────────────────────────────────────────────────────────

async def test_custom_prompt_streams_plain_text():
    model = Model("Eins zwei drei vier fünf sechs")
    events = await run(model, style="custom", custom="Kurz:\n{transcript}")
    assert model.prompts[0].startswith("Kurz:\n[00:00] SPEAKER_00: ")
    assert model.schemas == [None]
    assert "".join(e["text"] for e in events if e["type"] == "token") == events[-1]["summary"]


async def test_custom_answer_that_was_cut_off_says_so():
    events = await run(Model("half", cut_off=True), style="custom", custom="Go")
    assert events[-1]["summary"].startswith("half\n\n[") and "cut off" in events[-1]["summary"]


async def test_custom_answer_on_a_part_that_was_cut_off_says_so():
    model = Model(window=4_096)

    async def stream_chat(prompt, schema=None):
        model.prompts.append(prompt)
        model.cut_off = len(model.prompts) == 1      # the first part, not the final answer
        yield "text"
    model.stream_chat = stream_chat
    events = await run(model, entry(150), style="custom", custom="Go")
    assert len(model.prompts) > 2
    assert events[-1]["summary"].startswith("text\n\n[") and "part of the recording was cut off" in events[-1]["summary"]


async def test_custom_prompt_on_a_long_transcript_streams_only_the_combined_text():
    model = Model(*["Teil"] * 30, window=4_096)
    model.stream_chat = _tagging(model)
    events = await run(model, entry(150), style="custom", custom="Als {json}: {transcript}")
    assert "Merge them into a single result" in model.prompts[-1]
    assert "Als {json}: (the transcript)" in model.prompts[-1]
    assert events[-1]["summary"] == f"answer {len(model.prompts)}"
    assert [e["text"] for e in events if e["type"] == "token"] == [f"answer {len(model.prompts)}"]


def _tagging(model):
    async def stream_chat(prompt, schema=None):
        model.prompts.append(prompt)
        yield f"answer {len(model.prompts)}"
    return stream_chat
