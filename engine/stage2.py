from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from typing import Any

from .artifacts import config_fingerprint, write_json
from .audio_events import discover_audio_candidates, merge_audio_candidates
from .candidates import generate_candidates
from .domain import Candidate, CandidateJudgment, ClipSegment
from .judge import CandidateSemanticJudge
from .media_index import annotate_candidate_features, build_media_index
from .ranking import RankConfig, rank_candidates
from .segmentation import segment_words
from .transcript import load_words
from .vision_candidates import discover_visual_candidates, merge_visual_candidates
from .vision_judge import CandidateVisionJudge, VisionJudgeConfig


def _word_payload(word) -> dict[str, Any]:
    return {"text": word.text, "start": word.start, "end": word.end, "confidence": word.confidence}


def _segment_payload(segment: ClipSegment) -> dict[str, Any]:
    return {"start": segment.start, "end": segment.end, "duration": segment.duration, "text": segment.text, "words": [_word_payload(word) for word in segment.words]}


def _candidate_payload(candidate: Candidate) -> dict[str, Any]:
    return {"candidate_id": candidate.candidate_id, "start": candidate.start, "end": candidate.end, "duration": candidate.duration, "text": candidate.segment.text, "features": candidate.features, "words": [_word_payload(word) for word in candidate.segment.words]}


def _judgment_payload(judgment: CandidateJudgment) -> dict[str, Any]:
    return {
        "candidate_id": judgment.candidate_id, "is_clip_worthy": judgment.clip_worthy,
        "scores": {"hook": judgment.hook, "context_independence": judgment.context_independence, "coherence": judgment.coherence, "substance": judgment.substance, "payoff": judgment.payoff},
        "confidence": judgment.confidence, "needs_more_context_before": judgment.needs_before, "needs_more_context_after": judgment.needs_after,
        "suggested_title": judgment.title, "reason": judgment.reason, "model": judgment.model, "raw": judgment.raw,
    }


def _visual_judgment(candidate: Candidate, visual: dict[str, Any]) -> CandidateJudgment:
    event = float(visual.get("visual_event_score", candidate.features.get("visual_event_score", candidate.features.get("audio_event_score", 0.5))))
    intensity = float(visual.get("event_intensity", event))
    relevance = float(visual.get("narrative_relevance", event))
    payoff = float(visual.get("temporal_payoff", event))
    confidence = float(visual.get("confidence", 0.0))
    return CandidateJudgment(
        candidate_id=candidate.candidate_id,
        clip_worthy=event >= 0.35 or relevance >= 0.45,
        hook=max(event, intensity),
        context_independence=relevance,
        coherence=(relevance + payoff) / 2.0,
        substance=relevance,
        payoff=payoff,
        confidence=confidence,
        reason=str(visual.get("reason", visual.get("event_summary", ""))),
        title=str(visual.get("suggested_title", "")),
        model=str(visual.get("model", "vision-discovery")),
        raw={k: v for k, v in visual.items() if k not in {"frame_timestamps"}},
    )


def _cheap_score(candidate: Candidate) -> float:
    confidence_values = [w.confidence for w in candidate.segment.words if w.confidence is not None]
    asr_confidence = sum(confidence_values) / len(confidence_values) if confidence_values else 1.0
    duration_bonus = 1.0 if 20.0 <= candidate.duration <= 70.0 else 0.6
    word_density = min(1.0, len(candidate.segment.words) / 90.0)
    visual_signal = max(candidate.features.get("visual_motion_peak", 0.0), candidate.features.get("visual_event_score", 0.0))
    audio_signal = max(candidate.features.get("audio_energy_peak", 0.0), candidate.features.get("audio_event_score", 0.0))
    return 0.25 * asr_confidence + 0.20 * duration_bonus + 0.15 * word_density + 0.20 * visual_signal + 0.20 * audio_signal


def _segment_index(candidate: Candidate, segments: list[ClipSegment]) -> int | None:
    return next((i for i, segment in enumerate(segments) if segment.start <= candidate.start < segment.end or abs(segment.start - candidate.start) < 1e-6), None)


def _context_for_candidate(candidate: Candidate, segments: list[ClipSegment]) -> tuple[str, str]:
    index = _segment_index(candidate, segments)
    if index is None:
        return "", ""
    before = segments[index - 1].text if index > 0 else ""
    after = segments[index + 1].text if index + 1 < len(segments) else ""
    return before, after


def _expand_candidate(candidate: Candidate, segments: list[ClipSegment], *, before: bool, after: bool, max_seconds: float = 12.0) -> Candidate:
    index = _segment_index(candidate, segments)
    if index is None:
        return candidate
    selected = [candidate.segment]
    if before and index > 0:
        previous = segments[index - 1]
        if candidate.start - previous.start <= max_seconds:
            selected.insert(0, previous)
    if after and index + 1 < len(segments):
        following = segments[index + 1]
        if following.end - candidate.end <= max_seconds:
            selected.append(following)
    if len(selected) == 1:
        return candidate
    words = tuple(word for segment in selected for word in segment.words)
    return replace(candidate, segment=ClipSegment(start=selected[0].start, end=selected[-1].end, words=words))


def _apply_visual_reasoning(video_path: Path | None, candidates: list[Candidate], artifacts_dir: Path) -> tuple[list[Candidate], dict[str, dict[str, Any]]]:
    config = VisionJudgeConfig.from_env()
    if video_path is None or config is None:
        write_json(artifacts_dir / "visual_judgments.json", {"version": 3, "enabled": False, "results": []})
        return candidates, {}

    judge = CandidateVisionJudge(config)
    limit = max(1, int(os.getenv("VISION_LLM_MAX_CANDIDATES", "12")))
    ordered = sorted(candidates, key=_cheap_score, reverse=True)
    results: list[dict[str, Any]] = []
    result_map: dict[str, dict[str, Any]] = {}
    enriched_by_id: dict[str, Candidate] = {candidate.candidate_id: candidate for candidate in candidates}
    for candidate in ordered[:limit]:
        try:
            result = judge.evaluate(video_path, candidate)
        except Exception as exc:
            result = {"visual_event_score": 0.5, "confidence": 0.0, "error": str(exc), "model": config.model}
        result_map[candidate.candidate_id] = result
        features = dict(candidate.features)
        for key in ("visual_event_score", "event_intensity", "narrative_relevance", "temporal_payoff", "visual_reasoning_confidence"):
            source_key = "confidence" if key == "visual_reasoning_confidence" else key
            features[key] = float(result.get(source_key, features.get(key, 0.5)))
        enriched_by_id[candidate.candidate_id] = replace(candidate, features=features)
        results.append({"candidate_id": candidate.candidate_id, **result})

    enriched = [enriched_by_id[candidate.candidate_id] for candidate in candidates]
    write_json(artifacts_dir / "visual_judgments.json", {"version": 3, "enabled": True, "model": config.model, "results": results})
    return enriched, result_map


def run_stage2(
    transcript_path: Path,
    artifacts_dir: Path,
    *,
    video_path: Path | None = None,
    max_judge_candidates: int = 24,
    max_results: int = 10,
    judge: CandidateSemanticJudge | None = None,
    rank_config: RankConfig = RankConfig(),
) -> dict[str, Any]:
    """Run semantic candidate selection plus visual/audio event discovery and ranking."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    words = load_words(transcript_path)
    segments = segment_words(words)
    semantic_candidates = generate_candidates(segments)

    visual_candidates: list[Candidate] = []
    audio_candidates: list[Candidate] = []
    media_samples = []
    video_duration = 0.0
    if video_path is not None:
        media_samples = build_media_index(video_path, artifacts_dir / "media_index.json")
        if media_samples:
            video_duration = max(sample.timestamp for sample in media_samples) + 1.0
        semantic_candidates = [annotate_candidate_features(candidate, media_samples) for candidate in semantic_candidates]
        if os.getenv("VISUAL_DISCOVERY_ENABLED", "1").lower() not in {"0", "false", "no"}:
            visual_candidates = discover_visual_candidates(video_path, max_candidates=max(8, max_judge_candidates))
        if os.getenv("AUDIO_DISCOVERY_ENABLED", "1").lower() not in {"0", "false", "no"}:
            audio_candidates = discover_audio_candidates(media_samples, duration=video_duration, max_candidates=max(8, max_judge_candidates))
    else:
        write_json(artifacts_dir / "media_index.json", {"version": 1, "samples": []})

    candidates = merge_visual_candidates(semantic_candidates, visual_candidates)
    candidates = merge_audio_candidates(candidates, audio_candidates)
    write_json(artifacts_dir / "segments.json", {"version": 1, "segments": [_segment_payload(s) for s in segments]})
    write_json(artifacts_dir / "candidates.json", {"version": 5, "candidates": [_candidate_payload(c) for c in candidates]})
    write_json(artifacts_dir / "visual_candidates.json", {"version": 1, "count": len(visual_candidates), "candidates": [_candidate_payload(c) for c in visual_candidates]})
    write_json(artifacts_dir / "audio_candidates.json", {"version": 1, "count": len(audio_candidates), "candidates": [_candidate_payload(c) for c in audio_candidates]})

    candidates_for_judge = sorted(candidates, key=_cheap_score, reverse=True)[:max_judge_candidates]
    semantic_judge = judge or CandidateSemanticJudge()
    final_candidates: list[Candidate] = []
    judgments: dict[str, CandidateJudgment] = {}

    for original in candidates_for_judge:
        if (original.features.get("visual_discovery", 0.0) > 0.0 or original.features.get("audio_discovery", 0.0) > 0.0) and not original.segment.words:
            final_candidates.append(original)
            continue
        before, after = _context_for_candidate(original, segments)
        first = semantic_judge.evaluate(original, before=before, after=after)
        candidate = _expand_candidate(original, segments, before=first.needs_before, after=first.needs_after)
        if candidate.start != original.start or candidate.end != original.end:
            expanded_before, expanded_after = _context_for_candidate(candidate, segments)
            second = semantic_judge.evaluate(candidate, before=expanded_before, after=expanded_after)
            judgments[candidate.candidate_id] = second
        else:
            judgments[candidate.candidate_id] = first
        final_candidates.append(candidate)

    final_candidates, visual_results = _apply_visual_reasoning(video_path, final_candidates, artifacts_dir)
    for candidate in final_candidates:
        if not candidate.segment.words:
            visual = visual_results.get(candidate.candidate_id)
            if visual is not None:
                judgments[candidate.candidate_id] = _visual_judgment(candidate, visual)
            elif candidate.candidate_id not in judgments:
                judgments[candidate.candidate_id] = _visual_judgment(candidate, {})

    fingerprint = config_fingerprint(
        transcript_path.stat().st_mtime_ns, transcript_path.stat().st_size,
        max_judge_candidates, max_results, rank_config,
        getattr(semantic_judge, "config", None), VisionJudgeConfig.from_env(),
        "context-expansion-v1", "media-index-v1", "visual-discovery-v2", "vision-reasoning-v3", "audio-discovery-v1",
    )
    write_json(artifacts_dir / "candidate_judgments.json", {"version": 6, "fingerprint": fingerprint, "judgments": [_judgment_payload(j) for j in judgments.values()]})

    ranked = rank_candidates(final_candidates, judgments, config=rank_config, max_results=max_results)
    ranked_payload = []
    for rank, (candidate, quality) in enumerate(ranked, start=1):
        ranked_payload.append({
            "rank": rank, "candidate_id": candidate.candidate_id, "start": candidate.start, "end": candidate.end, "duration": candidate.duration,
            "text": candidate.segment.text, "words": [_word_payload(word) for word in candidate.segment.words], "features": candidate.features,
            "quality_score": quality.value, "score_components": quality.components, "judgment": _judgment_payload(judgments[candidate.candidate_id]),
        })
    write_json(artifacts_dir / "ranked_candidates.json", {"version": 6, "fingerprint": fingerprint, "results": ranked_payload})
    return {"candidates": len(candidates), "semantic_candidates": len(semantic_candidates), "visual_candidates": len(visual_candidates), "audio_candidates": len(audio_candidates), "judged": len(judgments), "ranked": len(ranked)}
