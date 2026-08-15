from __future__ import annotations

from pathlib import Path
from typing import Any

from .artifacts import config_fingerprint, write_json
from .candidates import generate_candidates
from .domain import Candidate, CandidateJudgment, ClipSegment
from .judge import CandidateSemanticJudge
from .ranking import RankConfig, rank_candidates
from .segmentation import segment_words
from .transcript import load_words


def _word_payload(word) -> dict[str, Any]:
    return {
        "text": word.text,
        "start": word.start,
        "end": word.end,
        "confidence": word.confidence,
    }


def _segment_payload(segment: ClipSegment) -> dict[str, Any]:
    return {
        "start": segment.start,
        "end": segment.end,
        "duration": segment.duration,
        "text": segment.text,
        "words": [_word_payload(word) for word in segment.words],
    }


def _candidate_payload(candidate: Candidate) -> dict[str, Any]:
    return {
        "candidate_id": candidate.candidate_id,
        "start": candidate.start,
        "end": candidate.end,
        "duration": candidate.duration,
        "text": candidate.segment.text,
        "features": candidate.features,
        "words": [_word_payload(word) for word in candidate.segment.words],
    }


def _judgment_payload(judgment: CandidateJudgment) -> dict[str, Any]:
    return {
        "candidate_id": judgment.candidate_id,
        "is_clip_worthy": judgment.clip_worthy,
        "scores": {
            "hook": judgment.hook,
            "context_independence": judgment.context_independence,
            "coherence": judgment.coherence,
            "substance": judgment.substance,
            "payoff": judgment.payoff,
        },
        "confidence": judgment.confidence,
        "needs_more_context_before": judgment.needs_before,
        "needs_more_context_after": judgment.needs_after,
        "suggested_title": judgment.title,
        "reason": judgment.reason,
        "model": judgment.model,
        "raw": judgment.raw,
    }


def _cheap_score(candidate: Candidate) -> float:
    """Cheap deterministic narrowing signal; deliberately not a content-quality score."""
    confidence_values = [w.confidence for w in candidate.segment.words if w.confidence is not None]
    asr_confidence = sum(confidence_values) / len(confidence_values) if confidence_values else 1.0
    duration_bonus = 1.0 if 20.0 <= candidate.duration <= 70.0 else 0.6
    word_density = min(1.0, len(candidate.segment.words) / 90.0)
    return 0.45 * asr_confidence + 0.35 * duration_bonus + 0.20 * word_density


def _context_for_candidate(candidate: Candidate, segments: list[ClipSegment]) -> tuple[str, str]:
    index = next(
        (i for i, segment in enumerate(segments) if abs(segment.start - candidate.start) < 1e-6),
        None,
    )
    if index is None:
        return "", ""
    before = segments[index - 1].text if index > 0 else ""
    after = segments[index + 1].text if index + 1 < len(segments) else ""
    return before, after


def run_stage2(
    transcript_path: Path,
    artifacts_dir: Path,
    *,
    max_judge_candidates: int = 24,
    max_results: int = 10,
    judge: CandidateSemanticJudge | None = None,
    rank_config: RankConfig = RankConfig(),
) -> dict[str, Any]:
    """Run semantic candidate selection and persist every intermediate decision."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    words = load_words(transcript_path)
    segments = segment_words(words)
    candidates = generate_candidates(segments)

    write_json(artifacts_dir / "segments.json", {
        "version": 1,
        "segments": [_segment_payload(s) for s in segments],
    })
    write_json(artifacts_dir / "candidates.json", {
        "version": 1,
        "candidates": [_candidate_payload(c) for c in candidates],
    })

    candidates_for_judge = sorted(candidates, key=_cheap_score, reverse=True)[:max_judge_candidates]
    semantic_judge = judge or CandidateSemanticJudge()
    judgments: dict[str, CandidateJudgment] = {}

    for candidate in candidates_for_judge:
        before, after = _context_for_candidate(candidate, segments)
        judgments[candidate.candidate_id] = semantic_judge.evaluate(
            candidate, before=before, after=after
        )

    fingerprint = config_fingerprint(
        transcript_path.stat().st_mtime_ns,
        transcript_path.stat().st_size,
        max_judge_candidates,
        max_results,
        rank_config,
        getattr(semantic_judge, "config", None),
    )
    write_json(artifacts_dir / "candidate_judgments.json", {
        "version": 1,
        "fingerprint": fingerprint,
        "judgments": [_judgment_payload(j) for j in judgments.values()],
    })

    ranked = rank_candidates(
        candidates_for_judge,
        judgments,
        config=rank_config,
        max_results=max_results,
    )
    ranked_payload = []
    for rank, (candidate, quality) in enumerate(ranked, start=1):
        ranked_payload.append({
            "rank": rank,
            "candidate_id": candidate.candidate_id,
            "start": candidate.start,
            "end": candidate.end,
            "duration": candidate.duration,
            "text": candidate.segment.text,
            "words": [_word_payload(word) for word in candidate.segment.words],
            "quality_score": quality.value,
            "score_components": quality.components,
            "judgment": _judgment_payload(judgments[candidate.candidate_id]),
        })

    write_json(artifacts_dir / "ranked_candidates.json", {
        "version": 1,
        "fingerprint": fingerprint,
        "results": ranked_payload,
    })
    return {"candidates": len(candidates), "judged": len(judgments), "ranked": len(ranked)}
