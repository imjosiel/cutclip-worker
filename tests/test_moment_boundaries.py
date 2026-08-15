from engine.domain import Candidate, ClipSegment, Word
from engine.stage2 import _apply_moment_boundaries


def candidate(start: float = 20.0, end: float = 40.0) -> Candidate:
    words = tuple(Word(f"w{i}", start + i, start + i + 0.5, 0.99) for i in range(int(end - start)))
    return Candidate("candidate-1", ClipSegment(start, end, words))


def apply(result, *, video_duration=120.0, min_seconds=10.0, max_seconds=75.0):
    return _apply_moment_boundaries(
        [candidate()], {"candidate-1": result}, video_duration,
        min_seconds=min_seconds, max_seconds=max_seconds,
    )[0][0]


def test_zero_offsets_preserve_window():
    result = apply({"recommended_start_offset": 0, "recommended_end_offset": 0})
    assert result.start == 20.0
    assert result.end == 40.0


def test_negative_start_and_positive_end_offsets_are_applied():
    result = apply({"recommended_start_offset": -5, "recommended_end_offset": 7})
    assert result.start == 15.0
    assert result.end == 47.0


def test_start_is_clamped_to_video_beginning():
    c = Candidate("candidate-1", ClipSegment(3, 18, tuple()))
    result = _apply_moment_boundaries(
        [c], {"candidate-1": {"recommended_start_offset": -20}}, 120.0, min_seconds=10.0,
    )[0][0]
    assert result.start == 0.0
    assert result.end - result.start >= 10.0


def test_end_is_clamped_to_video_duration():
    c = Candidate("candidate-1", ClipSegment(100, 118, tuple()))
    result = _apply_moment_boundaries(
        [c], {"candidate-1": {"recommended_end_offset": 20}}, 120.0, min_seconds=10.0,
    )[0][0]
    assert result.end == 120.0


def test_offsets_are_bounded_before_application():
    result = apply({"recommended_start_offset": -100, "recommended_end_offset": 100})
    assert result.start >= 0.0
    assert result.end <= 120.0
    assert result.duration <= 75.0


def test_window_is_capped_at_max_duration():
    result = apply({"recommended_start_offset": -30, "recommended_end_offset": 30})
    assert result.duration == 75.0


def test_short_window_is_expanded_to_min_duration():
    c = Candidate("candidate-1", ClipSegment(50, 54, tuple()))
    result = _apply_moment_boundaries(
        [c], {"candidate-1": {}}, 120.0, min_seconds=10.0,
    )[0][0]
    assert result.duration >= 10.0


def test_invalid_offsets_fall_back_to_zero():
    result = apply({"recommended_start_offset": "not-a-number", "recommended_end_offset": None})
    assert result.start == 20.0
    assert result.end == 40.0


def test_word_timestamps_are_filtered_to_adjusted_window():
    c = candidate()
    result = _apply_moment_boundaries(
        [c], {"candidate-1": {"recommended_start_offset": 5, "recommended_end_offset": -5}}, 120.0,
    )[0][0]
    assert result.start == 25.0
    assert result.end == 35.0
    assert all(word.end > result.start and word.start < result.end for word in result.segment.words)
