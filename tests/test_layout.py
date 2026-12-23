"""Tests for app.layout - the reading layout derived from the stored turns:
blocks, paragraphs, and listener signals shown inside the turn they fall in.

Everything here is synthetic. `turn` builds a speaker turn the way
app/merge.py stores one; `sentence` makes filler sentences of a given length.
"""
from __future__ import annotations

import copy
import random

from app import glossary
from app.layout import blocks, run_text, run_times

A, B, C = "SPEAKER_00", "SPEAKER_01", "SPEAKER_02"


def turn(speaker: str, text: str, start: float, step: float = 0.4, pauses: dict[int, float] | None = None) -> dict:
    """A stored speaker turn. `pauses` maps a word index to extra silence
    before that word."""
    words, t = [], start
    for k, token in enumerate(text.split()):
        t += (pauses or {}).get(k, 0.0)
        words.append({"word": " " + token, "start": round(t, 3), "end": round(t + 0.3, 3), "speaker": speaker})
        t += step
    return {
        "speaker": speaker, "start": words[0]["start"], "end": words[-1]["end"],
        "text": "".join(w["word"] for w in words).strip(), "words": words,
    }


def sentence(n: int, tag: str = "w") -> str:
    """A sentence of n words, starting with a capital as Whisper writes it:
    'W0 w1 ... w<n-1>.'"""
    text = " ".join(f"{tag}{k}" for k in range(n)) + "."
    return text[0].upper() + text[1:]


def texts(segments: list[dict], block: dict) -> list[list[tuple[str, str]]]:
    """Each paragraph of a block as [(speaker, text), ...] per run."""
    return [[(r["speaker"], run_text(segments, r).strip()) for r in p["runs"]] for p in block["paragraphs"]]


def covered(segments: list[dict], layout: list[dict]) -> list[tuple[int, int]]:
    return [(r["segment"], k) for b in layout for p in b["paragraphs"] for r in p["runs"]
            for k in range(r["from"], r["to"])]


def every_word(segments: list[dict]) -> list[tuple[int, int]]:
    return [(i, k) for i, s in enumerate(segments) for k in range(len(s.get("words") or []))]


# ── Blocks ───────────────────────────────────────────────────────────────────

def test_empty_transcript_has_no_blocks():
    assert blocks([]) == []


def test_one_block_per_change_of_speaker():
    segs = [turn(A, "Guten Morgen zusammen.", 0.0), turn(B, "Hallo, schön dich zu sehen.", 2.0),
            turn(A, "Fangen wir an.", 5.0)]
    layout = blocks(segs)
    assert [b["speaker"] for b in layout] == [A, B, A]
    assert [(b["start"], b["end"]) for b in layout] == [(s["start"], s["end"]) for s in segs]
    assert all(len(b["paragraphs"]) == 1 for b in layout)
    assert layout[1]["paragraphs"][0]["runs"] == [{"segment": 1, "from": 0, "to": 5, "speaker": B}]


def test_neighbouring_turns_of_one_speaker_are_one_block():
    segs = [turn(A, "Erster Teil.", 0.0), turn(A, "Zweiter Teil.", 1.0), turn(B, "Antwort darauf.", 2.0)]
    layout = blocks(segs)
    assert [b["speaker"] for b in layout] == [A, B]
    assert texts(segs, layout[0]) == [[(A, "Erster Teil."), (A, "Zweiter Teil.")]]


def test_layout_does_not_touch_the_segments():
    segs = [turn(A, sentence(40), 0.0), turn(B, "Mhm.", 17.0), turn(A, sentence(40), 18.0)]
    before = copy.deepcopy(segs)
    first = blocks(segs)
    assert segs == before
    assert blocks(segs) == first                      # and gives the same answer again


# ── Interjections ────────────────────────────────────────────────────────────

def test_a_listener_signal_inside_a_turn_is_shown_in_place():
    segs = [turn(A, "Wir haben das letzte Woche besprochen und", 0.0), turn(B, "Mhm.", 3.0),
            turn(A, "dann gleich am Montag umgesetzt.", 3.5)]
    layout = blocks(segs)
    assert len(layout) == 1 and layout[0]["speaker"] == A
    assert texts(segs, layout[0]) == [[
        (A, "Wir haben das letzte Woche besprochen und"), (B, "Mhm."), (A, "dann gleich am Montag umgesetzt."),
    ]]
    # The block is the host's: it starts and ends with the host's words.
    assert (layout[0]["start"], layout[0]["end"]) == (segs[0]["start"], segs[2]["end"])


def test_several_listener_signals_in_one_turn():
    segs = [turn(A, sentence(6), 0.0), turn(B, "Ja, genau.", 3.0), turn(A, sentence(6, "x"), 4.0),
            turn(C, "Okay.", 7.0), turn(A, sentence(6, "y"), 8.0)]
    layout = blocks(segs)
    assert [b["speaker"] for b in layout] == [A]
    assert [speaker for speaker, _ in texts(segs, layout[0])[0]] == [A, B, A, C, A]


def test_an_answer_to_a_question_stays_a_turn():
    segs = [turn(A, "Passt das so für dich?", 0.0), turn(B, "Ja.", 2.5),
            turn(A, "Gut, dann machen wir weiter.", 3.0)]
    assert [b["speaker"] for b in blocks(segs)] == [A, B, A]


def test_an_answer_to_a_quoted_question_stays_a_turn():
    segs = [turn(A, 'Er fragte: "Passt das so für dich?"', 0.0), turn(B, "Ja.", 3.0),
            turn(A, "Gut, dann machen wir weiter.", 3.5)]
    assert [b["speaker"] for b in blocks(segs)] == [A, B, A]


def test_a_no_or_a_thanks_stays_a_turn():
    for said in ("Nein.", "Danke.", "Hallo.", "Morgen."):
        segs = [turn(A, sentence(8), 0.0), turn(B, said, 4.0), turn(A, sentence(8, "x"), 5.0)]
        assert [b["speaker"] for b in blocks(segs)] == [A, B, A], said


def test_more_than_three_words_stay_a_turn():
    segs = [turn(A, sentence(8), 0.0), turn(B, "Ja, ja, okay, genau.", 4.0), turn(A, sentence(8, "x"), 6.0)]
    assert [b["speaker"] for b in blocks(segs)] == [A, B, A]
    segs[1] = turn(B, "Ja, okay, genau.", 4.0)
    assert [b["speaker"] for b in blocks(segs)] == [A]


def test_a_quick_exchange_of_short_utterances_is_not_folded_into_one_speaker():
    segs = [turn(A, "Okay.", 0.0), turn(B, "Ja.", 0.6), turn(A, "Gut.", 1.2), turn(B, "Genau.", 1.8),
            turn(A, "Dann bis morgen.", 2.4)]
    assert [b["speaker"] for b in blocks(segs)] == [A, B, A, B, A]


def test_the_host_must_go_on_for_more_than_a_short_utterance():
    long, short = sentence(8), "Ja gut."
    after_short = [turn(A, long, 0.0), turn(B, "Mhm.", 4.0), turn(A, short, 5.0), turn(B, sentence(5, "b"), 6.0)]
    assert [b["speaker"] for b in blocks(after_short)] == [A, B, A, B]
    before_short = [turn(A, short, 0.0), turn(B, "Mhm.", 1.0), turn(A, long, 2.0)]
    assert [b["speaker"] for b in blocks(before_short)] == [A, B, A]
    # What counts before the signal is everything the host has said in the
    # block, not just the stored turn right before it.
    grown = [turn(A, long, 0.0), turn(A, short, 4.0), turn(B, "Mhm.", 5.0), turn(A, long, 6.0)]
    assert [b["speaker"] for b in blocks(grown)] == [A]


def test_a_signal_before_someone_else_takes_over_stays_a_turn():
    segs = [turn(A, sentence(8), 0.0), turn(B, "Mhm.", 4.0), turn(C, sentence(8, "c"), 5.0)]
    assert [b["speaker"] for b in blocks(segs)] == [A, B, C]


def test_first_and_last_turn_are_never_interjections():
    segs = [turn(B, "Mhm.", 0.0), turn(A, sentence(8), 1.0), turn(B, "Ja.", 5.0)]
    assert [b["speaker"] for b in blocks(segs)] == [B, A, B]


# ── Paragraphs ───────────────────────────────────────────────────────────────

def _paragraph_sizes(segs: list[dict]) -> list[int]:
    return [sum(r["to"] - r["from"] for r in p["runs"]) for b in blocks(segs) for p in b["paragraphs"]]


def test_a_pause_after_a_sentence_starts_a_new_paragraph():
    # 20 words, a full second of silence, 20 words.
    text = sentence(20) + " " + sentence(20, "x")
    assert _paragraph_sizes([turn(A, text, 0.0, pauses={20: 1.0})]) == [20, 20]
    assert _paragraph_sizes([turn(A, text, 0.0)]) == [40]          # no pause, no break


def test_a_pause_inside_a_sentence_does_not_break_it():
    text = sentence(40)
    assert _paragraph_sizes([turn(A, text, 0.0, pauses={20: 3.0})]) == [40]


def test_a_short_start_is_not_cut_off():
    # A pause after 10 words is too early; the next sentence end with a pause
    # is the place.
    text = sentence(10) + " " + sentence(10, "x") + " " + sentence(20, "y")
    assert _paragraph_sizes([turn(A, text, 0.0, pauses={10: 1.5, 20: 1.5})]) == [20, 20]


def test_without_pauses_a_paragraph_ends_at_the_first_sentence_end_past_the_limit():
    text = " ".join(sentence(25, f"s{k}") for k in range(6))       # 150 words, no pauses
    assert _paragraph_sizes([turn(A, text, 0.0)]) == [75, 75]


def test_a_short_rest_is_joined_to_the_paragraph_before():
    # "Ja." after a long pause at the very end must not stand alone.
    text = sentence(30) + " Ja."
    assert _paragraph_sizes([turn(A, text, 0.0, pauses={30: 5.0})]) == [31]
    text = sentence(30) + " " + sentence(14, "x")
    assert _paragraph_sizes([turn(A, text, 0.0, pauses={30: 5.0})]) == [44]
    text = sentence(30) + " " + sentence(15, "x")
    assert _paragraph_sizes([turn(A, text, 0.0, pauses={30: 5.0})]) == [30, 15]


def test_no_paragraph_of_a_split_block_is_shorter_than_the_minimum():
    rng = random.Random(7)
    for _ in range(40):
        parts, pauses, at = [], {}, 0
        for k in range(rng.randint(2, 30)):
            n = rng.randint(1, 22)
            parts.append(sentence(n, f"s{k}x"))
            at += n
            if rng.random() < 0.5:
                pauses[at] = rng.choice([0.2, 0.9, 2.0])
        sizes = _paragraph_sizes([turn(A, " ".join(parts), 0.0, pauses=pauses)])
        assert sum(sizes) == at
        if len(sizes) > 1:
            assert min(sizes) >= 15, sizes


def test_paragraphs_never_end_inside_a_punctuated_sentence():
    rng = random.Random(11)
    for _ in range(40):
        parts, pauses, at = [], {}, 0
        for k in range(rng.randint(5, 40)):
            n = rng.randint(1, 30)
            parts.append(sentence(n, f"s{k}x"))
            for inside in range(1, n):
                if rng.random() < 0.1:
                    pauses[at + inside] = 2.5            # long pauses mid-sentence
            at += n
        segs = [turn(A, " ".join(parts), 0.0, pauses=pauses)]
        for block in blocks(segs):
            for paragraph in block["paragraphs"]:
                assert run_text(segs, paragraph["runs"][-1]).rstrip().endswith(".")


def test_a_full_stop_inside_a_sentence_is_not_a_paragraph_end():
    # An abbreviation, a hesitation, a date: a mark, and the sentence goes on.
    # Each sits past the upper limit, where the next sentence end is taken.
    for inside, pauses in (("bzw. das", {}), ("etc. und", {70: 2.0}), ("den... den", {70: 1.2}), ("19. August", {})):
        head = " ".join(f"w{k}" for k in range(69))
        text = f"{head} {inside} {sentence(9, 'e')[0].lower()}{sentence(9, 'e')[1:]} {sentence(20, 'x')}"
        assert _paragraph_sizes([turn(A, text, 0.0, pauses=pauses)]) == [80, 20], inside


def test_a_number_ends_a_paragraph_when_a_pause_follows():
    text = " ".join(f"w{k}" for k in range(19)) + " 40. " + sentence(20, "x")
    assert _paragraph_sizes([turn(A, text, 0.0, pauses={20: 1.0})]) == [20, 20]


def test_a_transcript_in_small_letters_is_still_split():
    # No capitals to go by at all: every sentence end is doubtful, and past
    # twice the limit one is taken anyway.
    text = " ".join(sentence(25, f"s{k}").lower() for k in range(12))      # 300 words
    assert _paragraph_sizes([turn(A, text, 0.0)]) == [125, 125, 50]


def test_unpunctuated_speech_is_split_at_pauses():
    # 200 words without a full stop: pauses are all there is.
    text = " ".join(f"w{k}" for k in range(200))
    sizes = _paragraph_sizes([turn(A, text, 0.0, pauses={50: 1.0, 100: 1.0, 150: 1.0})])
    assert sizes == [50, 50, 50, 50]
    # ... and with neither punctuation nor pauses there is nowhere to split.
    assert _paragraph_sizes([turn(A, text, 0.0)]) == [200]


def test_a_long_but_punctuated_sentence_is_not_treated_as_unpunctuated():
    # 55 words with a full stop at the end and a pause in the middle: still
    # one sentence, so the pause is not a paragraph end.
    text = sentence(55) + " " + sentence(20, "x")
    assert _paragraph_sizes([turn(A, text, 0.0, pauses={30: 2.0})]) == [75]
    assert _paragraph_sizes([turn(A, text, 0.0, pauses={30: 2.0, 55: 2.0})]) == [55, 20]


def test_paragraph_times_are_those_of_the_hosts_words():
    text = sentence(20) + " " + sentence(20, "x")
    segs = [turn(A, text, 10.0, pauses={20: 1.0})]
    first, second = blocks(segs)[0]["paragraphs"]
    words = segs[0]["words"]
    assert (first["start"], first["end"]) == (words[0]["start"], words[19]["end"])
    assert (second["start"], second["end"]) == (words[20]["start"], words[39]["end"])
    assert first["runs"] == [{"segment": 0, "from": 0, "to": 20, "speaker": A}]
    assert second["runs"] == [{"segment": 0, "from": 20, "to": 40, "speaker": A}]
    assert run_times(segs, second["runs"][0]) == (second["start"], second["end"])
    # The block runs from its first paragraph to its last.
    assert (blocks(segs)[0]["start"], blocks(segs)[0]["end"]) == (words[0]["start"], words[39]["end"])


def test_an_interjection_at_a_paragraph_end_stays_with_what_it_answers():
    first = turn(A, sentence(20), 0.0)
    signal = turn(B, "Mhm.", first["end"] + 0.4)
    second = turn(A, sentence(20, "x"), signal["end"] + 0.6)       # 1.3 s after A's last word
    segs = [first, signal, second]
    (block,) = blocks(segs)
    assert [[speaker for speaker, _ in paragraph] for paragraph in texts(segs, block)] == [[A, B], [A]]
    # The paragraph's times are the host's, not the interjection's.
    assert block["paragraphs"][0]["end"] == first["end"]
    assert block["paragraphs"][1]["start"] == second["start"]


def test_interjections_do_not_count_towards_paragraph_length():
    # 14 host words, then a pause: one word short of a paragraph that may
    # stand alone. The listener's three words in the pause must not tip it.
    first = turn(A, sentence(14), 0.0)
    signal = turn(B, "Ja, okay, genau.", first["end"] + 0.2)
    second = turn(A, sentence(34, "x"), signal["end"] + 1.0)
    segs = [first, signal, second]
    (block,) = blocks(segs)
    host_sizes = [sum(r["to"] - r["from"] for r in p["runs"] if r["speaker"] == A) for p in block["paragraphs"]]
    assert host_sizes == [48]
    # With one more word of the host's own it does stand alone.
    segs[0] = turn(A, sentence(15), 0.0)
    (block,) = blocks(segs)
    assert [[speaker for speaker, _ in p] for p in texts(segs, block)] == [[A, B], [A]]


# ── Every word, once, in order ───────────────────────────────────────────────

def test_every_word_appears_exactly_once_in_stored_order():
    rng = random.Random(3)
    signals = ["Mhm.", "Ja.", "Okay, genau.", "Nein.", "Ach was?", "Ja, ja, ja, ja."]
    for _ in range(60):
        segs, t = [], 0.0
        for k in range(rng.randint(1, 25)):
            speaker = rng.choice([A, B, C])
            text = rng.choice(signals) if rng.random() < 0.4 else " ".join(
                sentence(rng.randint(1, 30), f"t{k}s{j}x") for j in range(rng.randint(1, 8)))
            pauses = {i: rng.choice([0.9, 2.0]) for i in range(1, len(text.split())) if rng.random() < 0.05}
            seg = turn(speaker, text, t, pauses=pauses)
            segs.append(seg)
            t = seg["end"] + rng.choice([0.1, 0.5, 1.5])
        layout = blocks(segs)
        assert covered(segs, layout) == every_word(segs)
        # Consecutive blocks never have the same speaker, and each begins and
        # ends with its own speaker's words.
        assert all(x["speaker"] != y["speaker"] for x, y in zip(layout, layout[1:]))
        for block in layout:
            runs = [r for p in block["paragraphs"] for r in p["runs"]]
            assert runs[0]["speaker"] == block["speaker"] == runs[-1]["speaker"]
            assert all(p["runs"] and p["runs"][0]["speaker"] == block["speaker"] for p in block["paragraphs"])


# ── Entries without word timestamps ──────────────────────────────────────────

def test_a_segment_without_words_is_one_run_with_its_whole_text():
    segs = [
        {"speaker": A, "start": 0.0, "end": 4.0, "text": "Ganz ohne Wortzeiten."},
        {"speaker": B, "start": 4.5, "end": 6.0, "text": "Auch hier keine.", "words": []},
    ]
    layout = blocks(segs)
    assert [b["speaker"] for b in layout] == [A, B]
    run = layout[0]["paragraphs"][0]["runs"][0]
    assert run == {"segment": 0, "from": 0, "to": 0, "speaker": A}
    assert run_text(segs, run) == "Ganz ohne Wortzeiten."
    assert run_times(segs, run) == (0.0, 4.0)
    assert (layout[1]["start"], layout[1]["end"]) == (4.5, 6.0)


def test_a_wordless_listener_signal_is_still_shown_in_place():
    segs = [
        {"speaker": A, "start": 0.0, "end": 4.0, "text": "Das ist ein Satz ohne Wortzeiten."},
        {"speaker": B, "start": 4.1, "end": 4.4, "text": "Mhm."},
        {"speaker": A, "start": 4.5, "end": 8.0, "text": "Und hier geht er einfach weiter."},
    ]
    (block,) = blocks(segs)
    assert texts(segs, block) == [[
        (A, "Das ist ein Satz ohne Wortzeiten."), (B, "Mhm."), (A, "Und hier geht er einfach weiter."),
    ]]


def test_a_long_wordless_turn_counts_by_its_words():
    # Three words of a listener are an interjection, five are not, timed or not.
    host = [{"speaker": A, "start": t, "end": t + 3.0, "text": "Das ist ein Satz ohne Wortzeiten."} for t in (0.0, 5.0)]
    said = lambda text: {"speaker": B, "start": 3.5, "end": 4.5, "text": text}
    assert len(blocks([host[0], said("Ja, okay, genau."), host[1]])) == 1
    assert len(blocks([host[0], said("Ja, ja, okay, okay, genau."), host[1]])) == 3


# ── Together with glossary replacements ──────────────────────────────────────

def test_replaced_words_are_laid_out_like_any_other_and_undo_still_works():
    segs = [turn(A, "Wir nutzen Sefirin Kor jeden Tag im Büro und", 0.0), turn(B, "Mhm.", 4.5),
            turn(A, "sind damit wirklich sehr zufrieden.", 5.0)]
    replaced, n = glossary.replace(segs, glossary.matcher("Sefirin Kor", "Zephyrine Kor"), "Zephyrine Kor", 7)
    assert n == 1
    layout = blocks(replaced)
    assert covered(replaced, layout) == every_word(replaced)
    (block,) = layout
    assert texts(replaced, block)[0][0] == (A, "Wir nutzen Zephyrine Kor jeden Tag im Büro und")
    # The layout holds positions, not copies: the stored words keep the record
    # undo needs, and undoing gives the first layout back.
    restored, places = glossary.undo(replaced, 7)
    assert places == 1 and restored == segs
    assert blocks(restored) == blocks(segs)
