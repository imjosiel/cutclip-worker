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
        # A pause belongs to the boundary between the previous word and this word.
        # Do not leak the first post-pause word into the previous segment.
        if current:
            gap = max(0.0, word.start - current[-1].end)
            duration = current[-1].end - start
            if gap >= pause_seconds and len(current) >= min_words:
                segments.append(ClipSegment(start=start, end=current[-1].end, words=tuple(current)))
                current = []
                start = word.start
            elif duration >= max_segment_seconds:
                segments.append(ClipSegment(start=start, end=current[-1].end, words=tuple(current)))
                current = []
                start = word.start

        current.append(word)

    if current:
        segments.append(ClipSegment(start=start, end=current[-1].end, words=tuple(current)))

    return segments
