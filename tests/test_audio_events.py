from engine.audio_events import discover_audio_candidates
from engine.domain import Candidate, ClipSegment
from engine.media_index import MediaSample


def _samples(values: list[float]) -> list[MediaSample]:
    return [MediaSample(float(i), 0.0, 0.0, value) for i, value in enumerate(values)]


def test_audio_discovery_finds_local_energy_peak() -> None:
    candidates = discover_audio_candidates(
        _samples([0.1, 0.1, 0.95, 0.1, 0.1, 0.1]),
        duration=30.0,
        max_candidates=10,
    )
    assert len(candidates) == 1
    assert candidates[0].features["audio_event_timestamp"] == 2.0
    assert candidates[0].features["audio_discovery"] == 1.0


def test_audio_discovery_suppresses_nearby_peaks() -> None:
    candidates = discover_audio_candidates(
        _samples([0.1, 0.9, 0.1, 0.8, 0.1, 0.1, 0.1, 0.95, 0.1]),
        duration=40.0,
        max_candidates=10,
    )
    assert len(candidates) == 2
    assert candidates[0].features["audio_event_timestamp"] == 1.0
    assert candidates[1].features["audio_event_timestamp"] == 7.0


def test_audio_candidate_is_compatible_with_empty_transcript() -> None:
    candidate = Candidate(
        candidate_id="audio-test",
        segment=ClipSegment(start=1.0, end=13.0),
        features={"audio_event_score": 0.9},
    )
    assert candidate.segment.text == ""
    assert candidate.duration == 12.0
