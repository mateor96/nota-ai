"""Tests for app.merge — assigning speakers to whisper words and grouping into segments."""
from __future__ import annotations

from app.merge import is_short_utterance, merge, sentences


def _whisper(words):
    return {"segments": [{"words": words}]}


def test_merge_empty_input_returns_empty_list():
    assert merge({"segments": []}, []) == []


def test_merge_no_words_returns_empty_list():
    assert merge(_whisper([]), [{"start": 0, "end": 10, "speaker": "SPEAKER_00"}]) == []


def test_merge_assigns_speaker_via_word_midpoint():
    words = [
        {"word": "Hello",  "start": 0.0, "end": 1.0},  # midpoint 0.5 → in SPEAKER_00 turn
        {"word": " world", "start": 5.0, "end": 6.0},  # midpoint 5.5 → in SPEAKER_01 turn
    ]
    turns = [
        {"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00"},
        {"start": 4.0, "end": 7.0, "speaker": "SPEAKER_01"},
    ]
    out = merge(_whisper(words), turns)
    assert len(out) == 2
    assert out[0]["speaker"] == "SPEAKER_00"
    assert out[0]["text"]    == "Hello"
    assert out[1]["speaker"] == "SPEAKER_01"
    assert out[1]["text"]    == "world"


def test_merge_uses_max_overlap_not_midpoint():
    """A word whose midpoint lands in S0's (short) turn but which overlaps S1
    more must be assigned to S1 — the case max-overlap fixes over midpoint."""
    words = [{"word": "x", "start": 2.0, "end": 3.0}]  # midpoint 2.5
    turns = [
        {"start": 2.4, "end": 2.6, "speaker": "S0"},   # contains midpoint, overlap 0.2
        {"start": 2.6, "end": 3.0, "speaker": "S1"},   # overlap 0.4
    ]
    out = merge(_whisper(words), turns)
    assert out[0]["speaker"] == "S1"


def test_merge_groups_consecutive_same_speaker():
    words = [
        {"word": "Hi",     "start": 0.0, "end": 0.5},
        {"word": " there", "start": 0.6, "end": 1.0},
        {"word": " you",   "start": 1.1, "end": 1.5},
    ]
    turns = [{"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00"}]
    out = merge(_whisper(words), turns)
    assert len(out) == 1
    assert out[0]["text"]  == "Hi there you"
    assert out[0]["start"] == 0.0
    assert out[0]["end"]   == 1.5


def test_merge_segment_word_count():
    words = [{"word": "x", "start": 0, "end": 1}, {"word": "y", "start": 1, "end": 2}]
    turns = [{"start": 0, "end": 3, "speaker": "S0"}]
    out = merge(_whisper(words), turns)
    assert len(out[0]["words"]) == 2


def test_merge_word_in_gap_falls_back_to_nearest_turn():
    """Word midpoint at 2.5 falls between turns ending at 2.0 and starting at 3.0."""
    words = [{"word": "lone", "start": 2.0, "end": 3.0}]  # midpoint 2.5
    turns = [
        {"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00"},
        {"start": 3.0, "end": 5.0, "speaker": "SPEAKER_01"},
    ]
    out = merge(_whisper(words), turns)
    assert len(out) == 1
    # Either nearest will do — what matters is that we don't crash and we assign *some* speaker
    assert out[0]["speaker"] in {"SPEAKER_00", "SPEAKER_01"}


def test_merge_no_turns_falls_back_to_speaker_00():
    words = [{"word": "alone", "start": 1.0, "end": 2.0}]
    out = merge(_whisper(words), [])
    assert out[0]["speaker"] == "SPEAKER_00"


def test_merge_speaker_switches_create_new_segments():
    words = [
        {"word": "A", "start": 0.0, "end": 0.5},
        {"word": "B", "start": 1.0, "end": 1.5},
        {"word": "C", "start": 2.0, "end": 2.5},
        {"word": "D", "start": 3.0, "end": 3.5},
    ]
    turns = [
        {"start": 0.0, "end": 0.7, "speaker": "S0"},
        {"start": 0.8, "end": 1.7, "speaker": "S1"},
        {"start": 1.8, "end": 2.7, "speaker": "S0"},
        {"start": 2.8, "end": 3.7, "speaker": "S1"},
    ]
    out = merge(_whisper(words), turns)
    assert [s["speaker"] for s in out] == ["S0", "S1", "S0", "S1"]


# ── The sentence pass ────────────────────────────────────────────────────────
# Synthetic conversations: `_say` lays words out on a time axis, `_turns`
# gives every word's time to its speaker - except where a test hands a word
# to someone else, the way a listener's "mhm" does in a real diarization.

def _say(text: str, start: float, step: float = 0.4, length: float = 0.3) -> list[dict]:
    return [
        {"word": " " + token, "start": round(start + k * step, 3), "end": round(start + k * step + length, 3)}
        for k, token in enumerate(text.split())
    ]


def _turns(words: list[dict], speakers: list[str]) -> list[dict]:
    return [{"start": w["start"], "end": w["end"], "speaker": s} for w, s in zip(words, speakers)]


def _shape(segments: list[dict]) -> list[tuple[str, str]]:
    return [(s["speaker"], s["text"]) for s in segments]


def test_a_flipped_word_inside_a_sentence_goes_back_to_its_speaker():
    words = _say("Das ist ein ganz normaler Satz gewesen.", 0.0)
    speakers = ["A", "A", "A", "B", "A", "A", "A"]        # "ganz" landed on B
    out = merge(_whisper(words), _turns(words, speakers))
    assert _shape(out) == [("A", "Das ist ein ganz normaler Satz gewesen.")]
    assert all(w["speaker"] == "A" for w in out[0]["words"])


def test_the_first_words_of_a_sentence_follow_the_rest_of_it():
    words = _say("Gut. Danach bauen wir den alten Schuppen wieder auf.", 0.0)
    speakers = ["B", "B", "A", "A", "A", "A", "A", "A", "A"]   # "Danach" torn off to B
    out = merge(_whisper(words), _turns(words, speakers))
    assert _shape(out) == [("B", "Gut."), ("A", "Danach bauen wir den alten Schuppen wieder auf.")]


def test_a_one_word_answer_stays_a_turn():
    words = _say("Passt das so für dich?", 0.0) + _say("Ja.", 2.2) + _say("Gut, dann machen wir weiter.", 3.0)
    speakers = ["A"] * 5 + ["B"] + ["A"] * 5
    out = merge(_whisper(words), _turns(words, speakers))
    assert _shape(out) == [
        ("A", "Passt das so für dich?"), ("B", "Ja."), ("A", "Gut, dann machen wir weiter."),
    ]


def test_a_backchannel_sentence_is_never_given_away():
    # "Ja, okay." is its own sentence made of short-utterance words. Two of
    # its three words even sit on the other speaker - it still stays whole
    # where it is: nothing in it is moved.
    words = _say("Ja, okay, genau.", 0.0)
    speakers = ["B", "A", "A"]
    out = merge(_whisper(words), _turns(words, speakers))
    assert _shape(out) == [("B", "Ja,"), ("A", "okay, genau.")]


def test_every_flip_in_a_sentence_goes_back_and_two_thirds_make_a_main_speaker():
    # Two separate flips, eight of twelve words with the main speaker (0.67).
    words = _say("Das haben wir damals ganz genau so mit allen zusammen gemacht gehabt.", 0.0, step=0.25, length=0.2)
    speakers = ["A", "A", "B", "B", "A", "A", "A", "B", "B", "A", "A", "A"]
    out = merge(_whisper(words), _turns(words, speakers))
    assert [(s["speaker"], len(s["words"])) for s in out] == [("A", 12)]


def test_a_sentence_two_people_share_is_left_alone():
    # Three words each way: no main speaker, so it may as well be two people.
    # (Quick words, so that it is not their duration that protects them.)
    words = _say("Dann sehen wir uns morgen wieder.", 0.0, step=0.25, length=0.2)
    speakers = ["A", "A", "A", "B", "B", "B"]
    out = merge(_whisper(words), _turns(words, speakers))
    assert _shape(out) == [("A", "Dann sehen wir"), ("B", "uns morgen wieder.")]


def test_a_stretch_of_four_words_is_someone_speaking():
    # Four words in 0.75 s: under the time limit, over the word limit.
    words = _say("Das haben wir damals nicht so richtig sauber zu Ende gebracht leider.", 0.0,
                 step=0.2, length=0.15)
    speakers = ["A"] * 4 + ["B"] * 4 + ["A"] * 4
    out = merge(_whisper(words), _turns(words, speakers))
    assert [s["speaker"] for s in out] == ["A", "B", "A"]


def test_a_stretch_of_a_second_or_more_is_someone_speaking():
    # Two words, but slow ones: 1.1 s from the start of the first to the end
    # of the second.
    words = _say("Das haben wir damals", 0.0) + _say("wirklich gemacht", 1.6, step=0.8) \
        + _say("und zwar alle zusammen.", 3.2)
    speakers = ["A"] * 4 + ["B"] * 2 + ["A"] * 4
    out = merge(_whisper(words), _turns(words, speakers))
    assert [s["speaker"] for s in out] == ["A", "B", "A"]


def test_three_quick_words_are_still_a_flip():
    words = _say("Das haben wir damals", 0.0) + _say("ganz genau so", 1.6, step=0.3, length=0.25) \
        + _say("und zwar alle zusammen gemacht.", 2.6)
    speakers = ["A"] * 4 + ["B"] * 3 + ["A"] * 5
    out = merge(_whisper(words), _turns(words, speakers))
    assert [s["speaker"] for s in out] == ["A"]


def test_without_punctuation_a_pause_ends_the_sentence():
    # Whisper sometimes writes no full stop for minutes. If the whole stretch
    # counted as one sentence, any two words of a second speaker in it would
    # be taken for a flip. Past 40 words it is cut at the pauses instead, and
    # what B says between two pauses is then a sentence of B's own.
    first = _say(" ".join(f"wort{k}" for k in range(45)), 0.0)
    interjection = _say("wirklich wahr", first[-1]["end"] + 0.6)
    second = _say(" ".join(f"weiter{k}" for k in range(45)), interjection[-1]["end"] + 0.6)
    words = first + interjection + second
    speakers = ["A"] * 45 + ["B"] * 2 + ["A"] * 45
    out = merge(_whisper(words), _turns(words, speakers))
    assert [(s["speaker"], len(s["words"])) for s in out] == [("A", 45), ("B", 2), ("A", 45)]

    # The same words inside one punctuated sentence of ordinary length ARE a flip.
    short = _say("Das war damals wirklich wahr und nicht anders gewesen.", 0.0)
    out = merge(_whisper(short), _turns(short, ["A", "A", "A", "B", "B", "A", "A", "A", "A"]))
    assert [s["speaker"] for s in out] == ["A"]


def test_overlap_turns_hold_the_pass_back_where_only_the_other_person_is_heard():
    words = _say("Das ist ein ganz normaler Satz gewesen.", 0.0)
    speakers = ["A", "A", "A", "B", "A", "A", "A"]
    turns = _turns(words, speakers)
    flipped = words[3]

    # Both talk at once around the disputed word: A is heard, so it is A's.
    both = [{"start": 0.0, "end": 3.0, "speaker": "A"},
            {"start": flipped["start"], "end": flipped["end"], "speaker": "B"}]
    assert _shape(merge(_whisper(words), turns, both)) == [("A", "Das ist ein ganz normaler Satz gewesen.")]

    # A falls silent well before the word and resumes well after it: the word
    # is B's own, an interjection Whisper wrote without punctuation.
    only_b = [{"start": 0.0, "end": flipped["start"] - 0.3, "speaker": "A"},
              {"start": flipped["start"], "end": flipped["end"], "speaker": "B"},
              {"start": flipped["end"] + 0.3, "end": 3.0, "speaker": "A"}]
    assert [s["speaker"] for s in merge(_whisper(words), turns, only_b)] == ["A", "B", "A"]

    # Within a quarter of a second of the word still counts as talking through it.
    near = [{"start": 0.0, "end": flipped["start"] - 0.2, "speaker": "A"},
            {"start": flipped["start"], "end": flipped["end"], "speaker": "B"}]
    assert [s["speaker"] for s in merge(_whisper(words), turns, near)] == ["A"]


def test_segments_stay_consistent_after_the_pass():
    words = _say("Das ist ein ganz normaler Satz gewesen. Ja.", 0.0)
    speakers = ["A", "A", "A", "B", "A", "A", "A", "B"]
    out = merge(_whisper(words), _turns(words, speakers))
    assert [w["word"] for s in out for w in s["words"]] == [w["word"] for w in words]
    for seg in out:
        assert seg["text"] == "".join(w["word"] for w in seg["words"]).strip()
        assert seg["start"] == seg["words"][0]["start"] and seg["end"] == seg["words"][-1]["end"]
        assert {w["speaker"] for w in seg["words"]} == {seg["speaker"]}
    assert [s["speaker"] for s in out] == ["A", "B"]


def test_sentences_end_at_punctuation_and_at_the_last_word():
    words = _say('Eins zwei. Drei vier?" Fünf', 0.0)
    assert sentences(words) == [(0, 2), (2, 4), (4, 5)]
    assert sentences([]) == []


def test_short_utterances_are_recognised_whatever_the_punctuation():
    assert is_short_utterance(" Ja, okay.")
    assert is_short_utterance("Mhm")
    assert not is_short_utterance(" Ja, morgen.")
    assert not is_short_utterance(" ... ")
