from typing import NamedTuple

import torch
from pyannote.audio import Pipeline

_pipeline: Pipeline | None = None

# No speaker is ever dropped or folded into another here.
#
# There used to be a rule that did: a "speaker" with under 5% of the talk time
# was treated as a clustering artifact and relabelled as the nearest real
# speaker. Replayed on stored diarizations it erases a real participant: a
# third person who says one full sentence in a 34-minute recording (13 words)
# and whom an independent diarizer hears as a voice of their own. A later
# safeguard (prune only clusters of one or two turns) kept such speakers, and
# with it the rule stopped doing anything: on 32 stored diarizations of 19
# recordings it changed nothing.
#
# Deciding by the words a cluster ends up with instead of its talk time was
# evaluated and does not work either. The only clusters in that data that
# really are artifacts (one person split in two, seen only when the diarizer
# was fed loudness-normalised audio, which it no longer is) get 10 and 17
# words; the real third person gets 13. Nothing about size tells them apart.
# So an extra speaker with a handful of words is shown as that; the speaker
# count can still be pinned when a file is uploaded.


class Diarization(NamedTuple):
    """Who speaks when, in the two forms the diarizer gives it.

    `turns` gives every instant to at most one speaker; words are assigned
    from these. `overlap_turns` keeps overlapping speech: where two people
    talk at once, both have a turn. app/merge.py uses the second to tell a
    word that was said under someone else's "mhm" from a word that really
    was the other person's.
    """
    turns: list[dict]
    overlap_turns: list[dict]


def _get_pipeline() -> Pipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1")
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        _pipeline.to(device)
    return _pipeline


def _turns(annotation) -> list[dict]:
    return [
        {"start": turn.start, "end": turn.end, "speaker": speaker}
        for turn, _, speaker in annotation.itertracks(yield_label=True)
    ]


def diarize(audio_path: str, min_speakers: int | None = None, max_speakers: int | None = None) -> Diarization:
    pipeline = _get_pipeline()
    kwargs = {}
    if min_speakers is not None:
        kwargs["min_speakers"] = min_speakers
    if max_speakers is not None:
        kwargs["max_speakers"] = max_speakers

    output = pipeline(audio_path, **kwargs)
    return Diarization(
        turns=_turns(output.exclusive_speaker_diarization),
        overlap_turns=_turns(output.speaker_diarization),
    )
