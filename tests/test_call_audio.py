"""Tests for app.call_audio: telling the owner of the Mac from the others."""
from __future__ import annotations

import re
import shutil
import wave
from pathlib import Path

import numpy as np
import pytest

from app import call_audio
from app.call_audio import BLEED, extract_computer_side, find_owner, owner_name

RATE = 16000
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")


def _tone(seconds: float, spans: list[tuple[float, float]], level_db: float = -20.0, rate: int = RATE) -> np.ndarray:
    """A 440 Hz tone at `level_db` RMS during `spans`, digital silence elsewhere."""
    t = np.arange(int(seconds * rate)) / rate
    on = np.zeros_like(t)
    for start, end in spans:
        on[(t >= start) & (t < end)] = 1
    return np.sin(2 * np.pi * 440 * t) * on * np.sqrt(2) * 10 ** (level_db / 20)


def _write(path: Path, *channels: np.ndarray, rate: int = RATE) -> str:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(len(channels))
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.clip(np.stack(channels, 1), -1, 1) * 32767).astype("<i2").tobytes())
    return str(path)


def _turns(*turns: tuple[str, float, float]) -> list[dict]:
    """Segments with one word per half second."""
    return [
        {"speaker": s, "start": a, "end": b, "text": "", "words": [
            {"word": "x", "start": t, "end": t + 0.5} for t in np.arange(a, b, 0.5)]}
        for s, a, b in turns
    ]


# The others talk at 0-4 and 8-12 s, the owner at 4-8 s.
CALL = _turns(("A", 0, 4), ("ME", 4, 8), ("B", 8, 12))
OTHERS = [(0, 4), (8, 12)]


class TestFindOwner:
    def test_is_the_one_who_talks_while_the_computer_is_silent(self, tmp_path):
        assert find_owner(CALL, _write(tmp_path / "c.wav", _tone(12, OTHERS))) == "ME"

    def test_with_noise_on_the_line(self, tmp_path):
        noise = np.random.default_rng(0).normal(size=12 * RATE) * 10 ** (-55 / 20)
        assert find_owner(CALL, _write(tmp_path / "c.wav", _tone(12, OTHERS) + noise)) == "ME"

    def test_talking_over_each_other_a_little(self, tmp_path):
        assert find_owner(CALL, _write(tmp_path / "c.wav", _tone(12, [(0, 4.8), (7.8, 12)]))) == "ME"

    def test_nobody_when_the_computer_played_nothing(self, tmp_path):
        """A conversation in the room: everybody uses the microphone."""
        assert find_owner(CALL, _write(tmp_path / "c.wav", np.zeros(12 * RATE))) is None

    def test_nobody_when_two_people_share_the_microphone(self, tmp_path):
        assert find_owner(CALL, _write(tmp_path / "c.wav", _tone(12, [(0, 4)]))) is None

    def test_nobody_when_only_the_owner_spoke(self, tmp_path):
        audio = _write(tmp_path / "c.wav", _tone(12, [(9, 10)]))
        assert find_owner(_turns(("ME", 0, 8)), audio) is None

    def test_nobody_when_a_speaker_is_on_both_sides(self, tmp_path):
        """The diarizer merged the owner with somebody else."""
        assert find_owner(_turns(("A", 0, 4), ("X", 4, 10)), _write(tmp_path / "c.wav", _tone(12, OTHERS))) is None

    def test_nobody_on_the_strength_of_a_single_word(self, tmp_path):
        audio = _write(tmp_path / "c.wav", _tone(12, OTHERS))
        assert find_owner(_turns(("A", 0, 4), ("ME", 5, 6), ("B", 8, 12)), audio) is None

    @pytest.mark.parametrize("segments", [[], [{"speaker": "A", "start": 0, "end": 1, "text": "", "words": []}],
                                          _turns(("A", 100, 104))], ids=["none", "no words", "past the end"])
    def test_nobody_without_usable_words(self, tmp_path, segments):
        assert find_owner(segments, _write(tmp_path / "c.wav", _tone(12, OTHERS))) is None


def test_owner_name_follows_the_language():
    assert owner_name("de") == "Ich"
    assert owner_name("en") == owner_name(None) == "Me"


def test_bleed_matches_the_recorder():
    """The stereo layout is a contract between this module and the Swift app."""
    swift = Path(__file__).parent.parent / "macos/Sources/RecorderCore/ConversationMixer.swift"
    value = re.search(r"static let bleed: Float = ([\d.]+)", swift.read_text())
    assert value and float(value[1]) == call_audio.BLEED


@needs_ffmpeg
class TestExtractComputerSide:
    def test_removes_the_microphone(self, tmp_path):
        """The owner talks at 4-8 s, louder than the others: nothing of that is left."""
        rate = 24000
        mic, computer = _tone(12, [(4, 8)], -10, rate), _tone(12, OTHERS, -20, rate)
        stereo = _write(tmp_path / "call.wav", (mic + BLEED * computer) / (1 + BLEED),
                        (BLEED * mic + computer) / (1 + BLEED), rate=rate)
        extract_computer_side(stereo, str(tmp_path / "out.wav"))
        levels = call_audio._frame_levels(str(tmp_path / "out.wav"))
        assert len(levels) == 240
        assert np.allclose(levels[5:75], -20, atol=0.2)
        assert levels[85:155].max() < -60
        assert find_owner(CALL, str(tmp_path / "out.wav")) == "ME"

    def test_refuses_a_mono_file(self, tmp_path):
        mono = _write(tmp_path / "mono.wav", _tone(1, [(0, 1)]))
        with pytest.raises(ValueError, match="stereo"):
            extract_computer_side(mono, str(tmp_path / "out.wav"))
