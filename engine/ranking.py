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
    minimum_quality: float = 0.35
    clip_worthy_priority: float = 0.04

    def __post_init__(self) -> None:
        total = (self.context_independence + self.payoff + self.hook + self.substance
                 + self.visual_event + self.audio_event + self.duration)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"ranking weights must sum to 1.0, got {total:.6f}")
        if not 0.0 <= self.minimum_quality <= 1.0:
            raise ValueError("minimum_quality must be between 0 and 1")
        if not 0.0 <= self.clip_worthy_priority <= 0.20:
            raise ValueError("clip_worthy_priority must be between 0 and 0.20")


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


def _selection_score(candidate: Candidate, quality: QualityScore, judgment: CandidateJudgment, config: RankConfig) -> float:
    """Use clip_worthy as a soft editorial preference, never as a hard gate."""
    priority = config.clip_worthy_priority if judgment.clip_worthy else 0.0
    return quality.value + priority


def _select_diverse(
    scored: list[tuple[Candidate, QualityScore]],
    judgments: dict[str, CandidateJudgment],
    selected: list[tuple[Candidate, QualityScore]],
    *,
    max_results: int | None,
    max_temporal_iou: float,
    config: RankConfig,
) -> None:
    ordered = sorted(
        scored,
        key=lambda item: _selection_score(item[0], item[1], judgments[item[0].candidate_id], config),
        reverse=True,
    )
    for item in ordered:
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
    """Score all judged candidates and select the best diverse set.

    ``clip_worthy`` is deliberately a soft preference rather than a binary
    filter. The semantic and moment judges provide evidence; this stage makes
    the final editorial selection. A minimum quality floor prevents the
    selector from filling the requested count with obvious garbage.
    """
    scored: list[tuple[Candidate, QualityScore]] = []
    for candidate in candidates:
        judgment = judgments.get(candidate.candidate_id)
        if judgment is None:
            continue
        quality = score_candidate(candidate, judgment, config)
        if quality.value < config.minimum_quality:
            continue
        scored.append((candidate, quality))

    selected: list[tuple[Candidate, QualityScore]] = []
    _select_diverse(
        scored,
        judgments,
        selected,
        max_results=max_results,
        max_temporal_iou=max_temporal_iou,
        config=config,
    )
    return selected
