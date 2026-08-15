from __future__ import annotations

import hashlib

from .domain import Candidate, ClipSegment


def _id(start: float, end: float, text: str) -> str:
    raw = f"{start:.3f}:{end:.3f}:{text}".encode()
    return hashlib.sha1(raw).hexdigest()[:12]


def generate_candidates(
    segments: list[ClipSegment],
    *,
    min_duration: float = 18.0,
    max_duration: float = 75.0,
    context_padding: float = 6.0,
) -> list[Candidate]:
    """Build candidates around discourse units; duration is a soft preference, not a fixed window."""
    candidates: list[Candidate] = []
    for i, segment in enumerate(segments):
        if segment.duration >= min_duration:
            candidates.append(
                Candidate(
                    candidate_id=_id(segment.start, segment.end, segment.text),
                    segment=segment,
                    features={"source": 1.0, "duration": segment.duration},
                )
            )

        # Combine adjacent units when the individual unit is too short.
        if i + 1 < len(segments):
            nxt = segments[i + 1]
            combined_end = nxt.end
            combined_duration = combined_end - segment.start
            if min_duration <= combined_duration <= max_duration:
                words = segment.words + nxt.words
                combined = ClipSegment(segment.start, combined_end, words)
                candidates.append(
                    Candidate(
                        candidate_id=_id(combined.start, combined.end, combined.text),
                        segment=combined,
                        features={"source": 2.0, "duration": combined.duration},
                    )
                )

    # Keep candidate boundaries diverse; exact duplicates can occur from repeated passes.
    unique: dict[str, Candidate] = {c.candidate_id: c for c in candidates}
    return list(unique.values())
