from engine.domain import Candidate, ClipSegment, Word
from engine.stage2 import _expand_candidate


def _segment(start: float, end: float, text: str) -> ClipSegment:
    return ClipSegment(start=start, end=end, words=(Word(text=text, start=start, end=end),))


def test_expand_candidate_adds_requested_adjacent_context() -> None:
    segments = [
        _segment(0.0, 5.0, "antes"),
        _segment(5.0, 15.0, "momento"),
        _segment(15.0, 20.0, "depois"),
    ]
    candidate = Candidate("abc", segments[1])

    expanded = _expand_candidate(candidate, segments, before=True, after=True)

    assert expanded.start == 0.0
    assert expanded.end == 20.0
    assert expanded.text == "antes momento depois"
