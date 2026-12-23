"""Tests for app.diarize - what the pyannote pipeline's output is turned into.

The model is not loaded: `_get_pipeline` is replaced by a fake that returns
the two annotations a real run returns.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from app import diarize as diarize_module
from app.diarize import Diarization, diarize


class _Annotation:
    """What the code needs of a pyannote Annotation."""

    def __init__(self, tracks):
        self._tracks = tracks

    def itertracks(self, yield_label=False):
        assert yield_label
        for start, end, speaker in self._tracks:
            yield SimpleNamespace(start=start, end=end), "track", speaker


@pytest.fixture
def fake_pipeline(monkeypatch):
    calls = []
    output = SimpleNamespace(
        exclusive_speaker_diarization=_Annotation([]),
        speaker_diarization=_Annotation([]),
    )

    def pipeline(audio_path, **kwargs):
        calls.append((audio_path, kwargs))
        return output

    monkeypatch.setattr(diarize_module, "_get_pipeline", lambda: pipeline)
    return SimpleNamespace(calls=calls, output=output)


def test_returns_the_exclusive_turns_and_the_turns_with_overlap(fake_pipeline):
    fake_pipeline.output.exclusive_speaker_diarization = _Annotation([
        (0.0, 4.0, "SPEAKER_00"), (4.0, 4.5, "SPEAKER_01"), (4.5, 9.0, "SPEAKER_00"),
    ])
    fake_pipeline.output.speaker_diarization = _Annotation([
        (0.0, 9.0, "SPEAKER_00"), (4.0, 4.5, "SPEAKER_01"),
    ])
    result = diarize("talk.wav")
    assert isinstance(result, Diarization)
    assert result.turns == [
        {"start": 0.0, "end": 4.0, "speaker": "SPEAKER_00"},
        {"start": 4.0, "end": 4.5, "speaker": "SPEAKER_01"},
        {"start": 4.5, "end": 9.0, "speaker": "SPEAKER_00"},
    ]
    assert result.overlap_turns == [
        {"start": 0.0, "end": 9.0, "speaker": "SPEAKER_00"},
        {"start": 4.0, "end": 4.5, "speaker": "SPEAKER_01"},
    ]


def test_no_speaker_is_dropped_however_little_they_say(fake_pipeline):
    # A third voice with one short turn and well under 5% of the talk time.
    # A rule that folded such a "phantom" into its neighbour erased a real
    # participant who says a single sentence; nobody is relabelled any more.
    tracks = [
        (0.0, 600.0, "SPEAKER_00"), (600.0, 603.0, "SPEAKER_02"), (603.0, 900.0, "SPEAKER_01"),
    ]
    fake_pipeline.output.exclusive_speaker_diarization = _Annotation(tracks)
    fake_pipeline.output.speaker_diarization = _Annotation(tracks)
    result = diarize("talk.wav")
    assert [t["speaker"] for t in result.turns] == ["SPEAKER_00", "SPEAKER_02", "SPEAKER_01"]
    assert [t["speaker"] for t in result.overlap_turns] == ["SPEAKER_00", "SPEAKER_02", "SPEAKER_01"]


def test_speaker_hints_reach_the_model_only_when_given(fake_pipeline):
    diarize("a.wav")
    diarize("b.wav", min_speakers=2)
    diarize("c.wav", max_speakers=4)
    diarize("d.wav", min_speakers=3, max_speakers=3)
    assert fake_pipeline.calls == [
        ("a.wav", {}),
        ("b.wav", {"min_speakers": 2}),
        ("c.wav", {"max_speakers": 4}),
        ("d.wav", {"min_speakers": 3, "max_speakers": 3}),
    ]
