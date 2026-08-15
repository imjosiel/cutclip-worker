from __future__ import annotations

from dataclasses import dataclass

from .domain import Candidate, CandidateJudgment, DurationPreference, QualityScore


@dataclass(frozen=True)
class RankConfig:
    context_independence: float = 0.18
    payoff: float = 0.18
    hook: float = 0.18
    substance: float = 0.10
    visual_event: float = 0.16
    audio_event: float = 0.10
    duration: float = 0.10
    duration_preference: DurationPreference = DurationPreference()

    def __post_init__(self) -> None:
        total = (self.context_independence + self.payoff + self.hook + self.substance
                 + self.visual_event + self.audio_event + self.duration)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"ranking weights must sum to 1.0, got {total:.6f}")


def score_candidate(candidate: Candidate, judgment: CandidateJudgment, config: RankConfig) -> QualityScore:
    components = {
        "context_independence": judgment.context_independence,
        "payoff": judgment.payoff,
        "hook": judgment.hook,
        "substance": judgment.substance,
        "visual_event": max(candidate.features.get("visual_event_score", 0.0), candidate.features.get("event_intensity", 0.0)),
        "audio_event": candidate.features.get("audio_event_score", 0.0),
        "duration": config.duration_preference.score(candidate.duration),
    }
    value = sum(components[key] * weight for key, weight in (
        ("context_independence", config.context_independence),
        ("payoff", config.payoff), ("hook", config.hook), ("substance", config.substance),
        ("visual_event", config.visual_event), ("audio_event", config.audio_event), ("duration", config.duration),
    ))
    return QualityScore(value=max(0.0, min(1.0, value)), components=components)


def temporal_iou(a: Candidate, b: Candidate) -> float:
    intersection = max(0.0, min(a.end, b.end) - max(a.start, b.start))
    union = max(a.end, b.end) - min(a.start, b.start)
    return intersection / union if union > 0 else 0.0


def _select_diverse(
    scored: list[tuple[Candidate, QualityScore]],
    selected: list[tuple[Candidate, QualityScore]],
    *,
    max_results: int | None,
    max_temporal_iou: float,
) -> None:
    for item in scored:
        if any(temporal_iou(item[0], chosen[0]) > max_temporal_iou for chosen in selected):
            continue
        selected.append(item)
        if max_results is not None and len(selected) >= max_results:
            return


def rank_candidates(
    candidates: list[Candidate],
    judgments: dict[str, CandidateJudgment],
    config: RankConfig = RankConfig(),
    max_results: int | None = None,
    max_temporal_iou: float = 0.40,
) -> list[tuple[Candidate, QualityScore]]:
    """Rank all judged candidates, preferring clip-worthy ones but backfilling.

    The old implementation discarded every candidate with ``clip_worthy=False``.
    That made a request for a large batch (for example 37 clips) return only a few
    results even when many additional candidates had useful scores. We now use
    clip-worthiness as the first ranking tier and backfill from the remaining
    candidates only when necessary. This preserves quality for the top of the
    list while making the requested batch size meaningful.
    """
    worthy: list[tuple[Candidate, QualityScore]] = []
    fallback: list[tuple[Candidate, QualityScore]] = []
    for candidate in candidates:
        judgment = judgments.get(candidate.candidate_id)
        if judgment is None:
            continue
        item = (candidate, score_candidate(candidate, judgment, config))
        (worthy if judgment.clip_worthy else fallback).append(item)

    worthy.sort(key=lambda item: item[1].value, reverse=True)
    fallback.sort(key=lambda item: item[1].value, reverse=True)
    selected: list[tuple[Candidate, QualityScore]] = []

    _select_diverse(worthy, selected, max_results=max_results, max_temporal_iou=max_temporal_iou)
    if max_results is None or len(selected) < max_results:
        _select_diverse(fallback, selected, max_results=max_results, max_temporal_iou=max_temporal_iou)

    return selected
