"""The transcript as it is laid out for reading: a speaker is named where the
speaker changes, a long turn comes as paragraphs, and a listener's "Mhm."
stands inside the paragraph it was said in - still attributed, clickable and
highlighted with the audio.

The conversation is invented. It is stored the way the app stores every
transcript, as speaker turns; the layout is derived when the entry is opened.
"""
from __future__ import annotations

import copy

import pytest

pytest.importorskip("playwright.sync_api")

from .conftest import open_entry  # noqa: E402

A = "aaaaaaaa-0000-4000-8000-0000000000a1"
B = "bbbbbbbb-0000-4000-8000-0000000000b2"
S0, S1 = "SPEAKER_00", "SPEAKER_01"


def _turn(speaker: str, start: float, text: str, pause_before: dict[int, float] | None = None) -> dict:
    words, t = [], start
    for k, token in enumerate(text.split()):
        t += (pause_before or {}).get(k, 0.0)
        words.append({"word": " " + token, "start": round(t, 2), "end": round(t + 0.15, 2), "speaker": speaker})
        t += 0.2
    return {"speaker": speaker, "start": words[0]["start"], "end": words[-1]["end"],
            "text": text, "words": words}


def _sentence(n: int, tag: str) -> str:
    text = " ".join(f"{tag}{k}" for k in range(n)) + "."
    return text[0].upper() + text[1:]


# One turn of S0 with a pause in the middle and S1's "Mhm." early on, then a
# question, its one-word answer, and a last remark.
_OPENING = _turn(S0, 0.1, "Wir fangen jetzt an und")                        # 0.1 - 1.05
_SIGNAL = _turn(S1, 1.2, "Mhm.")                                            # 1.2
_BODY = _turn(S0, 1.5, _sentence(16, "a") + " " + _sentence(20, "b"), {16: 1.0})
_QUESTION = _turn(S0, 10.6, "Passt das so?")
TALK = [
    _OPENING, _SIGNAL, _BODY,
    _turn(S1, 9.8, "Das klingt gut."),
    _QUESTION,
    _turn(S1, 11.4, "Ja."),
    _turn(S0, 11.8, "Gut, dann machen wir weiter."),
]
SECOND_PARAGRAPH_AT = _BODY["words"][16]["start"]
FIRST_PARAGRAPH = "Wir fangen jetzt an und {} " + _sentence(16, "a")


@pytest.fixture
def talk(page, server, tone):
    server.seed(A, "talk.wav", audio=tone("talk.wav", seconds=14.0), segments=copy.deepcopy(TALK))
    open_entry(page, "talk.wav")
    page.wait_for_function("audioPlayer.readyState >= 1")
    return page


def _rows(page) -> list[dict]:
    return page.evaluate("""[...document.querySelectorAll('#transcript .turn')].map(row => ({
        speaker: row.querySelector('.turn-speaker')?.textContent ?? null,
        time: row.querySelector('.turn-time').textContent,
        start: parseFloat(row.dataset.start),
        continued: row.classList.contains('same-speaker'),
    }))""")


class TestParagraphs:
    def test_the_speaker_is_named_where_the_speaker_changes(self, talk):
        rows = _rows(talk)
        # Seven stored turns: S0's three are one block of two paragraphs.
        assert [r["speaker"] for r in rows] == [
            "Speaker 00", None, "Speaker 01", "Speaker 00", "Speaker 01", "Speaker 00"]
        assert [r["continued"] for r in rows] == [False, True, False, False, False, False]
        # Every paragraph has its own time, and the second one starts after the pause.
        assert all(r["time"] for r in rows)
        assert rows[1]["start"] == SECOND_PARAGRAPH_AT
        assert talk.inner_text(".turn >> nth=1 >> .turn-text").strip() == _sentence(20, "b")

    def test_a_one_word_answer_keeps_its_own_row(self, talk):
        assert talk.inner_text(".turn >> nth=4 >> .turn-text").strip() == "Ja."
        assert talk.locator(".turn >> nth=4 >> .inline-turn").count() == 0

    def test_clicking_a_paragraphs_time_seeks_to_that_paragraph(self, talk):
        talk.click(".turn >> nth=1 >> .turn-meta")
        # Wait until playback has moved on from the seek target: pausing a
        # player that has not started yet is an error of its own. Three
        # seconds, so that merely playing there from the block's start (more
        # than five seconds away) does not pass for a seek.
        talk.wait_for_function(
            f"!audioPlayer.paused && audioPlayer.currentTime > {SECOND_PARAGRAPH_AT + 0.1}", timeout=3000)
        talk.evaluate("audioPlayer.pause()")
        assert talk.evaluate("audioPlayer.currentTime") < SECOND_PARAGRAPH_AT + 1.5

    def test_arrow_keys_step_through_paragraphs(self, talk):
        talk.evaluate("document.activeElement.blur()")
        talk.keyboard.press("ArrowDown")                 # from the first paragraph into the second
        talk.wait_for_function(
            f"!audioPlayer.paused && audioPlayer.currentTime > {SECOND_PARAGRAPH_AT + 0.1}"
            f" && audioPlayer.currentTime < {SECOND_PARAGRAPH_AT + 1.5}")
        talk.keyboard.press("ArrowUp")
        talk.wait_for_function(
            "!audioPlayer.paused && audioPlayer.currentTime > 0.2 && audioPlayer.currentTime < 1.0")
        talk.evaluate("audioPlayer.pause()")


class TestInterjection:
    def test_it_stands_inside_the_paragraph_with_its_speaker(self, talk):
        first = talk.locator(".turn >> nth=0")
        assert first.locator(".inline-turn").count() == 1
        assert first.locator(".inline-turn .inline-speaker").inner_text() == "SPEAKER 01"   # shown in capitals
        assert first.locator(".inline-turn .w").all_inner_texts() == [" Mhm."]
        # The words around it are the host's, in the order they were said.
        said = talk.evaluate("""[...document.querySelectorAll('.turn')][0].querySelector('.turn-text')
            .textContent.replace(/\\s+/g, ' ').trim()""")
        assert said == FIRST_PARAGRAPH.format("Speaker 01 Mhm.")

    def test_it_carries_its_own_speakers_colour(self, talk):
        colour = lambda selector: talk.evaluate("s => getComputedStyle(document.querySelector(s)).color", selector)
        host = colour(".turn.SPEAKER_00 .turn-speaker")
        other = colour(".turn.SPEAKER_01 .turn-speaker")
        assert host != other
        assert colour(".turn.SPEAKER_00 .inline-turn .inline-speaker") == other

    def test_the_legend_shows_each_speaker_in_the_colour_of_their_labels(self, page, server):
        # Whoever is numbered 01 may well speak first.
        server.seed(B, "second-first.wav", segments=[
            _turn(S1, 0.1, "Guten Morgen zusammen."), _turn(S0, 2.0, "Hallo, schön dich zu sehen.")])
        open_entry(page, "second-first.wav")
        chips = page.evaluate("""[...document.querySelectorAll('.speaker-chip')].map(chip => {
            const input = chip.querySelector('.chip-input');
            return { id: input.dataset.id, cut: input.scrollWidth > input.clientWidth,
                     dot: getComputedStyle(chip.querySelector('.chip-dot')).backgroundColor };
        })""")
        labels = page.evaluate("""Object.fromEntries([...document.querySelectorAll('.turn-speaker')]
            .map(el => [el.dataset.speaker, getComputedStyle(el).color]))""")
        assert [c["id"] for c in chips] == [S1, S0]
        assert {c["id"]: c["dot"] for c in chips} == labels
        # The default names differ only in their last digit: it must be visible.
        assert not any(c["cut"] for c in chips)

    def test_its_word_seeks_and_is_highlighted_like_any_other(self, talk):
        talk.click(".inline-turn .w")
        talk.wait_for_selector(".inline-turn .w.is-active")
        talk.wait_for_function(f"!audioPlayer.paused && audioPlayer.currentTime > {_SIGNAL['start'] + 0.1}")
        talk.evaluate("audioPlayer.pause()")
        assert talk.evaluate("audioPlayer.currentTime") < _SIGNAL["start"] + 1.5
        # Karaoke walks the words in the order they are on the page: that
        # order must be the order of time, interjection included.
        starts = talk.evaluate("[...document.querySelectorAll('#transcript .w')].map(w => parseFloat(w.dataset.start))")
        assert len(starts) == sum(len(s["words"]) for s in TALK)
        assert starts == sorted(starts)

    def test_renaming_reaches_the_interjection_and_only_that_speakers_labels(self, talk, server):
        talk.fill(".chip-input >> nth=1", "Bea")
        assert talk.locator(".inline-speaker").inner_text() == "BEA"
        labels = [r["speaker"] for r in _rows(talk)]
        assert labels == ["Speaker 00", None, "Bea", "Speaker 00", "Bea", "Speaker 00"]
        talk.fill(".chip-input >> nth=0", "Arno")
        assert talk.locator(".inline-speaker").inner_text() == "BEA"
        assert [r["speaker"] for r in _rows(talk)] == ["Arno", None, "Bea", "Arno", "Bea", "Arno"]
        # ... and the names are there again when the entry is opened afresh.
        talk.wait_for_timeout(900)
        assert server.entry(A)["speaker_names"] == {S0: "Arno", S1: "Bea"}
        talk.reload()
        open_entry(talk, "talk.wav")
        assert talk.locator(".inline-speaker").inner_text() == "BEA"
        assert _rows(talk)[0]["speaker"] == "Arno"


class TestExportsFromThePage:
    def test_copy_names_each_block_once_and_keeps_the_interjection_in_place(self, talk):
        talk.fill(".chip-input >> nth=1", "Bea")
        talk.click("#copy-btn")
        talk.wait_for_function("document.getElementById('copy-btn').textContent.includes('Copied')")
        copied = talk.evaluate("navigator.clipboard.readText()")
        assert copied.split("\n\n")[:3] == [
            "[Speaker 00 00:00]\n" + FIRST_PARAGRAPH.format("[Bea: Mhm.]"),
            _sentence(20, "b"),
            "[Bea 00:09]\nDas klingt gut.",
        ]

    def test_pdf_view_shows_the_same_layout(self, talk):
        with talk.expect_popup() as popup:
            talk.click("button.dl-btn:has-text('PDF')")
        view = popup.value
        view.evaluate("window.print = () => {}")          # no print dialog in the test
        assert view.locator(".turn").count() == 6
        assert view.locator(".spk").all_text_contents() == [
            "Speaker 00", "Speaker 01", "Speaker 00", "Speaker 01", "Speaker 00"]
        assert view.text_content(".turn >> nth=0 >> .txt") == FIRST_PARAGRAPH.format("[Speaker 01 Mhm.]")
        assert view.text_content(".turn >> nth=1 >> .txt") == _sentence(20, "b")
        view.close()

    def test_downloads_carry_names_in_the_interjection_too(self, talk):
        talk.fill(".chip-input >> nth=1", "Bea")
        with talk.expect_download() as download:
            talk.click("button.dl-btn:has-text('TXT')")
        text = open(download.value.path(), encoding="utf-8").read()
        assert text.split("\n\n")[:2] == [
            "SPEAKER_00: " + FIRST_PARAGRAPH.format("[Bea: Mhm.]"), _sentence(20, "b")]


class TestOlderEntries:
    """Entries archived before there was a layout hold the same kind of data -
    one stored turn per change of speaker - and are shown by the same code."""

    def test_a_long_stored_turn_is_shown_as_paragraphs_without_being_rewritten(self, page, server):
        # One turn of 90 words, as the old merge stored a monologue.
        text = " ".join(_sentence(18, f"s{k}x") for k in range(5))
        stored = [_turn(S0, 0.1, text, {36: 1.5, 72: 1.5}), _turn(S1, 30.0, "Verstanden, danke dir.")]
        server.seed(A, "old.wav", segments=copy.deepcopy(stored))
        open_entry(page, "old.wav")
        rows = _rows(page)
        assert [r["speaker"] for r in rows] == ["Speaker 00", None, None, "Speaker 01"]
        assert [len(t.split()) for t in page.locator(".turn-text").all_inner_texts()] == [36, 36, 18, 2 + 1]
        assert server.entry(A)["segments"] == stored

    def test_a_turn_without_word_timestamps_is_shown_as_text(self, page, server):
        stored = [
            {"speaker": S0, "start": 0.0, "end": 4.0, "text": "Ein Abschnitt ohne Wortzeiten & mit <b>Zeichen</b>."},
            _turn(S1, 5.0, "Und einer mit."),
        ]
        server.seed(B, "plain.wav", segments=copy.deepcopy(stored))
        open_entry(page, "plain.wav")
        assert page.inner_text(".turn >> nth=0 >> .turn-text") == "Ein Abschnitt ohne Wortzeiten & mit <b>Zeichen</b>."
        assert page.locator(".turn >> nth=0 >> .w").count() == 0
        assert page.locator(".turn >> nth=1 >> .w").count() == 3
        assert page.locator("#transcript b").count() == 0        # text, not markup

    def test_torn_one_word_turns_stay_with_the_speaker_they_were_stored_under(self, page, server):
        # What the old merge left behind: a word of S0's sentence stored as a
        # turn of S1. Showing the entry must not move it.
        stored = [_turn(S0, 0.1, "Wir bestellen die Etiketten"), _turn(S1, 1.0, "nach,"),
                  _turn(S0, 1.3, "weil die alten fast aufgebraucht sind.")]
        server.seed(A, "torn.wav", segments=copy.deepcopy(stored))
        open_entry(page, "torn.wav")
        assert [r["speaker"] for r in _rows(page)] == ["Speaker 00", "Speaker 01", "Speaker 00"]
        assert page.inner_text(".turn >> nth=1 >> .turn-text").strip() == "nach,"
        assert server.entry(A)["segments"] == stored
