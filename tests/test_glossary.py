"""Tests for app.glossary: validating entries, and finding, replacing and
restoring a known wrong form in a transcript's segments. Pure functions, no
storage. Every term here is invented."""
from __future__ import annotations

import copy

import pytest

from app import glossary
from app.glossary import GlossaryError, clean_entry, matcher


def _turn(speaker: str, start: float, *words: str) -> dict:
    """A speaker turn the way merge builds it: Whisper-style word tokens (a
    leading space, punctuation attached), 0.5 s apart."""
    timed = [{"word": w, "start": round(start + 0.5 * i, 2), "end": round(start + 0.5 * i + 0.4, 2),
              "speaker": speaker} for i, w in enumerate(words)]
    return {"speaker": speaker, "start": timed[0]["start"], "end": timed[-1]["end"],
            "text": "".join(words).strip(), "words": timed}


def _texts(segments: list[dict]) -> list[str]:
    return [s["text"] for s in segments]


# ── clean_entry ──────────────────────────────────────────────────────────────

def test_clean_entry_collapses_whitespace_and_drops_repeated_forms():
    term, forms = clean_entry({"term": "  Zephyrine   Core ", "wrong_forms": [" sefirin core", "Sefirin  Core", "Zefirine"]})
    assert term == "Zephyrine Core"
    assert forms == ["sefirin core", "Zefirine"]


def test_clean_entry_without_wrong_forms():
    assert clean_entry({"term": "Quorvex"}) == ("Quorvex", [])
    assert clean_entry({"term": "Quorvex", "wrong_forms": None}) == ("Quorvex", [])


def test_clean_entry_allows_a_form_that_differs_only_in_case():
    assert clean_entry({"term": "QVX", "wrong_forms": ["qvx"]}) == ("QVX", ["qvx"])


def test_clean_entry_composes_decomposed_characters():
    """Text copied from a macOS file name spells "ü" as "u" plus a combining
    mark. Whisper writes the single character, so the entry is stored that
    way: otherwise the wrong form never matches and the term can be added a
    second time."""
    term, forms = clean_entry({"term": "Qu\u0308rvex", "wrong_forms": ["Ko\u0308rvex", "K\u00f6rvex"]})
    assert (term, forms) == ("Q\u00fcrvex", ["K\u00f6rvex"])
    transcript = [_turn("SPEAKER_00", 0.0, " Der", " K\u00f6rvex", " ist", " da.")]
    assert glossary.count(transcript, matcher(forms[0], term)) == 1


@pytest.mark.parametrize("body", [
    None,
    [],
    "Quorvex",
    {},
    {"term": ""},
    {"term": "   "},
    {"term": 7},
    {"term": "…!?"},                                   # nothing to look for
    {"term": "x" * 81},
    {"term": "Quor\x00vex"},
    {"term": "Quorvex", "wrong_forms": "Korvex"},      # not a list
    {"term": "Quorvex", "wrong_forms": [3]},
    {"term": "Quorvex", "wrong_forms": [""]},
    {"term": "Quorvex", "wrong_forms": ["---"]},
    {"term": "Quorvex", "wrong_forms": ["Quorvex"]},   # the term itself
    {"term": "Quorvex", "wrong_forms": [f"form{i}" for i in range(21)]},
])
def test_clean_entry_refuses(body):
    with pytest.raises(GlossaryError):
        clean_entry(body)


# ── Finding ──────────────────────────────────────────────────────────────────

def test_whole_words_only():
    segs = [_turn("SPEAKER_00", 0.0, " Der", " Korvex", " und", " die", " Korvexe", " im", " Unkorvex.")]
    assert glossary.count(segs, matcher("Korvex", "Quorvex")) == 1


def test_case_is_ignored():
    segs = [_turn("SPEAKER_00", 0.0, " korvex", " KORVEX", " Körvex", " KÖRVEX")]
    assert glossary.count(segs, matcher("Korvex", "Quorvex")) == 2
    assert glossary.count(segs, matcher("körvex", "Quorvex")) == 2      # not ASCII-only


@pytest.mark.parametrize("word", [" Korvex,", " Korvex.", " (Korvex)", " „Korvex“", " Korvex?!", " Korvex's", " Korvex-Team"])
def test_attached_punctuation_does_not_hide_a_match(word):
    segs = [_turn("SPEAKER_00", 0.0, " Das", word, " hier")]
    assert glossary.count(segs, matcher("Korvex", "Quorvex")) == 1


def test_a_form_of_several_words_is_found_across_word_tokens():
    segs = [_turn("SPEAKER_00", 0.0, " Mit", " Sefirin", " Kor", " arbeiten", " wir.")]
    assert glossary.count(segs, matcher("sefirin kor", "Zephyrine Core")) == 1


def test_a_form_of_several_words_is_found_hyphenated_and_split_mid_token():
    # Whisper also emits a compound as one token, or as "Sefirin" + "-Kor".
    one_token = [_turn("SPEAKER_00", 0.0, " Der", " Sefirin-Kor", " läuft.")]
    split = [_turn("SPEAKER_00", 0.0, " Der", " Sefirin", "-Kor", " läuft.")]
    for segs in (one_token, split):
        assert glossary.count(segs, matcher("Sefirin Kor", "Zephyrine Core")) == 1
        assert glossary.count(segs, matcher("Sefirin-Kor", "Zephyrine Core")) == 1


def test_a_form_does_not_reach_across_a_sentence_end_or_a_speaker_turn():
    same_turn = [_turn("SPEAKER_00", 0.0, " Sefirin.", " Kor", " ist", " da.")]
    two_turns = [_turn("SPEAKER_00", 0.0, " Sefirin"), _turn("SPEAKER_01", 1.0, " Kor")]
    m = matcher("Sefirin Kor", "Zephyrine Core")
    assert glossary.count(same_turn, m) == 0
    assert glossary.count(two_turns, m) == 0


def test_a_form_with_symbols_at_its_edges():
    segs = [_turn("SPEAKER_00", 0.0, " In", " Q++,", " und", " XQ++", " und", " .QET,")]
    assert glossary.count(segs, matcher("Q++", "Qpp")) == 1                # not inside "XQ++"
    assert glossary.count(segs, matcher(".QET", "Dot-Qet")) == 1


def test_text_that_is_already_the_term_is_not_a_match():
    segs = [_turn("SPEAKER_00", 0.0, " QVX", " und", " qvx", " und", " Qvx.")]
    assert glossary.count(segs, matcher("qvx", "QVX")) == 2


def test_a_form_inside_a_correct_term_is_not_a_match():
    """"Kor" -> "Zephyrine Kor": the second word of an already correct term
    must not count, or every replacement would offer itself again."""
    segs = [_turn("SPEAKER_00", 0.0, " Der", " Zephyrine", " Kor", " und", " der", " Kor.")]
    assert glossary.count(segs, matcher("Kor", "Zephyrine Kor")) == 1


def test_examples_show_the_text_around_a_match():
    segs = [_turn("SPEAKER_01", 12.0, " Wir", " nehmen", " den", " Korvex,", " weil", " er", " passt.")]
    (ex,) = glossary.examples(segs, matcher("Korvex", "Quorvex"))
    assert ex == {"before": "Wir nehmen den ", "match": "Korvex", "after": ", weil er passt.", "start": 12.0}


def test_examples_cut_long_context_at_word_boundaries():
    words = [" eins", " zwei", " drei", " vier", " fuenf", " sechs", " sieben", " acht", " neun", " zehn"]
    segs = [_turn("SPEAKER_00", 0.0, *words, " Korvex", *words)]
    (ex,) = glossary.examples(segs, matcher("Korvex", "Quorvex"))
    assert ex["before"] == "…vier fuenf sechs sieben acht neun zehn "
    assert ex["after"] == " eins zwei drei vier fuenf sechs sieben…"
    assert len(ex["before"]) <= 42 and len(ex["after"]) <= 42


def test_examples_are_limited():
    segs = [_turn("SPEAKER_00", float(i), " Korvex") for i in range(10)]
    assert len(glossary.examples(segs, matcher("Korvex", "Quorvex"), limit=3)) == 3


# ── Replacing ────────────────────────────────────────────────────────────────

def test_replace_updates_text_and_word_and_keeps_the_timing():
    segs = [_turn("SPEAKER_00", 4.0, " Das", " Korvex,", " bitte.")]
    before = copy.deepcopy(segs)
    out, n = glossary.replace(segs, matcher("korvex", "Quorvex"), "Quorvex", 7)

    assert n == 1
    assert segs == before                                    # the input is not touched
    assert out[0]["text"] == "Das Quorvex, bitte."
    word = out[0]["words"][1]
    assert word["word"] == " Quorvex,"                       # space and comma stay
    assert (word["start"], word["end"], word["speaker"]) == (4.5, 4.9, "SPEAKER_00")
    assert word["original"] == [before[0]["words"][1]]
    assert word["replacement"] == 7
    assert out[0]["words"][0] == before[0]["words"][0]       # neighbours untouched
    assert (out[0]["start"], out[0]["end"]) == (before[0]["start"], before[0]["end"])


def test_replace_merges_the_words_of_a_longer_form_into_one_timed_word():
    segs = [_turn("SPEAKER_00", 10.0, " Mit", " Sefirin", " Kor.", " Ja.")]
    before = copy.deepcopy(segs)
    out, n = glossary.replace(segs, matcher("sefirin kor", "Zephyrine Core"), "Zephyrine Core", 3)

    assert n == 1
    assert out[0]["text"] == "Mit Zephyrine Core. Ja."
    assert [w["word"] for w in out[0]["words"]] == [" Mit", " Zephyrine Core.", " Ja."]
    merged = out[0]["words"][1]
    assert (merged["start"], merged["end"]) == (10.5, 11.4)  # first word's start, last word's end
    assert merged["original"] == before[0]["words"][1:3]


def test_replace_inside_a_compound_keeps_the_rest_of_the_token():
    segs = [_turn("SPEAKER_00", 0.0, " Der", " Korvex-Bot", " hilft.")]
    out, n = glossary.replace(segs, matcher("Korvex", "Quorvex"), "Quorvex", 1)
    assert n == 1
    assert out[0]["text"] == "Der Quorvex-Bot hilft."


def test_replace_counts_every_match_also_two_in_one_token():
    segs = [_turn("SPEAKER_00", 0.0, " Korvex/Korvex", " und", " Korvex.")]
    out, n = glossary.replace(segs, matcher("Korvex", "Quorvex"), "Quorvex", 1)
    assert n == 3
    assert out[0]["text"] == "Quorvex/Quorvex und Quorvex."
    assert len(out[0]["words"]) == 3


def test_replace_leaves_segments_without_a_match_as_the_same_objects():
    segs = [_turn("SPEAKER_00", 0.0, " Hallo."), _turn("SPEAKER_01", 1.0, " Korvex.")]
    out, _ = glossary.replace(segs, matcher("Korvex", "Quorvex"), "Quorvex", 1)
    assert out[0] is segs[0]
    assert out[1] is not segs[1]


def test_replace_without_a_match_changes_nothing():
    segs = [_turn("SPEAKER_00", 0.0, " Hallo", " Welt.")]
    out, n = glossary.replace(segs, matcher("Korvex", "Quorvex"), "Quorvex", 1)
    assert n == 0 and out == segs


def test_replace_works_on_a_segment_without_a_word_list():
    """Old archive entries have text only."""
    segs = [{"speaker": "SPEAKER_00", "start": 0.0, "end": 2.0, "text": "Der Korvex und der Korvex.", "words": []}]
    out, n = glossary.replace(segs, matcher("Korvex", "Quorvex"), "Quorvex", 5)
    assert n == 2
    assert out[0]["text"] == "Der Quorvex und der Quorvex."
    assert out[0]["words"] == []
    assert out[0]["replacement"] == 5
    assert glossary.count(out, matcher("Korvex", "Quorvex")) == 0


def test_replacing_twice_finds_nothing_the_second_time():
    segs = [_turn("SPEAKER_00", 0.0, " Der", " Kor", " läuft.")]
    m = matcher("Kor", "Zephyrine Kor")
    once, n1 = glossary.replace(segs, m, "Zephyrine Kor", 1)
    twice, n2 = glossary.replace(once, m, "Zephyrine Kor", 2)
    assert (n1, n2) == (1, 0)
    assert twice == once


# ── Restoring ────────────────────────────────────────────────────────────────

def _story() -> list[dict]:
    return [
        _turn("SPEAKER_00", 0.0, " Der", " Korvex", " und", " Sefirin", " Kor,", " ja."),
        _turn("SPEAKER_01", 5.0, " Genau,", " (Korvex)", " eben."),
        {"speaker": "SPEAKER_00", "start": 9.0, "end": 11.0, "text": "Alt: Korvex.", "words": []},
        _turn("SPEAKER_01", 12.0, " Nichts", " davon."),
    ]


def test_undo_restores_the_transcript_exactly():
    segs = _story()
    replaced, n = glossary.replace(segs, matcher("Korvex", "Quorvex"), "Quorvex", 1)
    assert n == 3 and replaced != segs
    restored, places = glossary.undo(replaced, 1)
    assert places == 3
    assert restored == segs


def test_undo_of_one_replacement_leaves_another_alone():
    segs = _story()
    a, _ = glossary.replace(segs, matcher("Korvex", "Quorvex"), "Quorvex", 1)
    b, _ = glossary.replace(a, matcher("sefirin kor", "Zephyrine Core"), "Zephyrine Core", 2)

    only_b, _ = glossary.replace(segs, matcher("sefirin kor", "Zephyrine Core"), "Zephyrine Core", 2)
    undone_a, places = glossary.undo(b, 1)
    assert places == 3
    assert undone_a == only_b                 # in either order of undoing…
    assert glossary.undo(undone_a, 2)[0] == segs
    undone_b, _ = glossary.undo(b, 2)
    assert undone_b == a
    assert glossary.undo(undone_b, 1)[0] == segs


def test_undo_of_an_unknown_replacement_changes_nothing():
    replaced, _ = glossary.replace(_story(), matcher("Korvex", "Quorvex"), "Quorvex", 1)
    out, places = glossary.undo(replaced, 99)
    assert places == 0 and out == replaced


def test_undo_reaches_under_a_later_replacement_on_the_same_word():
    """Replacement 2 was made on the word replacement 1 produced. Taking 1
    back restores the original word; 2 no longer applies there."""
    segs = [_turn("SPEAKER_00", 0.0, " Der", " Korvex", " Bot.")]
    a, _ = glossary.replace(segs, matcher("Korvex", "Quorvex"), "Quorvex", 1)
    b, n = glossary.replace(a, matcher("Quorvex Bot", "Quorvex-Bot"), "Quorvex-Bot", 2)
    assert n == 1 and b[0]["text"] == "Der Quorvex-Bot."

    out, places = glossary.undo(b, 1)
    assert places == 1
    assert out == segs
    # …while taking 2 back first gives the state after 1.
    assert glossary.undo(b, 2)[0] == a


def test_undo_on_a_segment_without_a_word_list():
    segs = [{"speaker": "SPEAKER_00", "start": 0.0, "end": 2.0, "text": "Der Korvex.", "words": []}]
    replaced, _ = glossary.replace(segs, matcher("Korvex", "Quorvex"), "Quorvex", 4)
    restored, places = glossary.undo(replaced, 4)
    assert places == 1
    assert restored == segs
