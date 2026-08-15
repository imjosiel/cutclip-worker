from __future__ import annotations

import hashlib
import os

from .domain import Candidate, ClipSegment


def _id(start: float, end: float, text: str) -> str:
    raw = f"{start:.3f}:{end:.3f}:{text}".encode()
    return hashlib.sha1(raw).hexdigest()[:12]


def _float_env(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def generate_candidates(
    segments: list[ClipSegment],
    *,
    min_duration: float | None = None,
    max_duration: float | None = None,
    context_padding: float = 6.0,
) -> list[Candidate]:
    """Build a broad candidate pool around discourse units.

    Candidate generation is intentionally permissive: Stage 2 is responsible for
    semantic scoring and ranking. This lets the local pipeline produce dozens of
    ranked clips from a long sermon instead of stopping after a handful of
    conservative candidates.
    """
    min_duration = _float_env("CUTCLIP_MIN_CANDIDATE_SECONDS", 12.0) if min_duration is None else min_duration
    max_duration = _float_env("CUTCLIP_MAX_CANDIDATE_SECONDS", 90.0) if max_duration is None else max_duration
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

    unique: dict[str, Candidate] = {c.candidate_id: c for c in candidates}
    return list(unique.values())
