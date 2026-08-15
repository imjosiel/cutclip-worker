from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Word:
    text: str
    start: float
    end: float
    confidence: float | None = None


@dataclass(frozen=True)
class ClipSegment:
    start: float
    end: float
    words: tuple[Word, ...] = ()

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words).strip()


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    segment: ClipSegment
    title: str = ""
    summary: str = ""
    features: dict[str, float] = field(default_factory=dict)

    @property
    def start(self) -> float:
        return self.segment.start

    @property
    def end(self) -> float:
        return self.segment.end

    @property
    def duration(self) -> float:
        return self.segment.duration


@dataclass(frozen=True)
class CandidateJudgment:
    candidate_id: str
    clip_worthy: bool
    hook: float
    context_independence: float
    coherence: float
    substance: float
    payoff: float
    confidence: float
    needs_before: bool = False
    needs_after: bool = False
    reason: str = ""
    title: str = ""
    model: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class QualityScore:
    value: float
    components: dict[str, float]


@dataclass(frozen=True)
class DurationPreference:
    target_seconds: float = 42.0
    sigma_seconds: float = 25.0

    def score(self, duration: float) -> float:
        import math
        sigma = max(self.sigma_seconds, 1e-6)
        return math.exp(-((duration - self.target_seconds) ** 2) / (2 * sigma * sigma))
