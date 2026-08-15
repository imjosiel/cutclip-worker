from __future__ import annotations

from .domain import ClipSegment, Word


def segment_words(
    words: list[Word],
    *,
    max_segment_seconds: float = 95.0,
    pause_seconds: float = 0.72,
    min_words: int = 5,
) -> list[ClipSegment]:
    """Create coarse discourse segments from word timing, without pretending they are final clips."""
    if not words:
        return []

    segments: list[ClipSegment] = []
    current: list[Word] = []
    start = words[0].start

    for word in words:
        current.append(word)
        next_gap = 0.0
        # Boundary decisions are based only on observable timing here.
        if len(current) >= 2:
            next_gap = max(0.0, word.start - current[-2].end)

        duration = word.end - start
        boundary = (
            next_gap >= pause_seconds and len(current) >= min_words
        ) or duration >= max_segment_seconds

        if boundary:
            segments.append(ClipSegment(start=start, end=current[-1].end, words=tuple(current)))
            current = []
            if word is not words[-1]:
                start = word.start

    if current:
        segments.append(ClipSegment(start=start, end=current[-1].end, words=tuple(current)))

    return segments
