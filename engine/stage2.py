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
from .moment_judge import MomentJudge, MomentJudgeConfig
from .ranking import RankConfig, rank_candidates
from .segmentation import segment_words
from .title_judge import FinalTitleJudge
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
    return (segments[index - 1].text if index > 0 else "", segments[index + 1].text if index + 1 < len(segments) else "")


def _attach_transcript_words(candidate: Candidate, words) -> Candidate:
    """Attach transcript words overlapping the discovered candidate interval."""
    if candidate.segment.words:
        return candidate
    overlapping = tuple(word for word in words if word.end > candidate.start and word.start < candidate.end)
    if not overlapping:
        return candidate
    return replace(candidate, segment=ClipSegment(start=candidate.start, end=candidate.end, words=overlapping))


def _is_placeholder_title(title: str) -> bool:
    normalized = " ".join(title.strip().lower().split())
    return normalized in {
        "breve demonstração", "breve demonstracao", "momento sem evento", "momento sem eventos",
        "sem evento", "sem eventos", "no event", "no events", "eventless moment", "no significant event",
    }


def _fallback_title(candidate: Candidate) -> str:
    words = [word.text.strip() for word in candidate.segment.words if word.text.strip()]
    return " ".join(words[:10]).strip(" ,.;:!?-") if words else ""


def _ensure_valid_title(candidate: Candidate, judgment: CandidateJudgment) -> CandidateJudgment:
    title = judgment.title.strip()
    if title and not _is_placeholder_title(title):
        return judgment
    fallback = _fallback_title(candidate)
    if not fallback:
        return judgment
    return replace(judgment, title=fallback, raw={**judgment.raw, "title_fallback": True})


def _expand_candidate(candidate: Candidate, segments: list[ClipSegment], *, before: bool, after: bool, max_seconds: float = 12.0) -> Candidate:
    index = _segment_index(candidate, segments)
    if index is None:
        return candidate
    selected = [candidate.segment]
    if before and index > 0 and candidate.start - segments[index - 1].start <= max_seconds:
        selected.insert(0, segments[index - 1])
    if after and index + 1 < len(segments) and segments[index + 1].end - candidate.end <= max_seconds:
        selected.append(segments[index + 1])
    if len(selected) == 1:
        return candidate
    words = tuple(word for segment in selected for word in segment.words)
    return replace(candidate, segment=ClipSegment(start=selected[0].start, end=selected[-1].end, words=words))


def _apply_moment_boundaries(
    candidates: list[Candidate], moment_results: dict[str, dict[str, Any]], video_duration: float,
    *, min_seconds: float = 10.0, max_seconds: float = 75.0,
) -> tuple[list[Candidate], dict[str, dict[str, Any]]]:
    updated: list[Candidate] = []
    enriched_results: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        result = moment_results.get(candidate.candidate_id)
        if not result:
            updated.append(candidate)
            continue
        original_start = candidate.start; original_end = candidate.end
        try:
            start_offset = float(result.get("recommended_start_offset", 0.0)); end_offset = float(result.get("recommended_end_offset", 0.0))
        except (TypeError, ValueError):
            start_offset = 0.0; end_offset = 0.0
        start_offset = max(-30.0, min(15.0, start_offset)); end_offset = max(-15.0, min(30.0, end_offset))
        start = max(0.0, original_start + start_offset); end = min(video_duration if video_duration > 0 else float("inf"), original_end + end_offset)
        if end <= start: start, end = original_start, original_end
        duration = end - start
        if duration > max_seconds:
            center = (start + end) / 2.0; start = max(0.0, center - max_seconds / 2.0); end = start + max_seconds
            if video_duration > 0 and end > video_duration: end = video_duration; start = max(0.0, end - max_seconds)
        elif duration < min_seconds:
            needed = min_seconds - duration; before_room = start; after_room = (video_duration - end) if video_duration > 0 else needed
            before_add = min(needed / 2.0, before_room); after_add = min(needed - before_add, after_room)
            start -= before_add; end += after_add
            remaining = min_seconds - (end - start)
            if remaining > 1e-6 and start > 0:
                add = min(remaining, start); start -= add; remaining -= add
            if remaining > 1e-6 and video_duration > 0: end = min(video_duration, end + remaining)
        words = tuple(word for word in candidate.segment.words if word.end > start and word.start < end)
        adjusted = replace(candidate, segment=ClipSegment(start=start, end=end, words=words)); updated.append(adjusted)
        enriched_results[candidate.candidate_id] = {**result, "original_start": original_start, "original_end": original_end, "applied_start": start, "applied_end": end, "applied_duration": adjusted.duration}
    return updated, enriched_results


def _apply_visual_reasoning(video_path: Path | None, candidates: list[Candidate], artifacts_dir: Path, *, max_candidates: int) -> tuple[list[Candidate], dict[str, dict[str, Any]]]:
    config = VisionJudgeConfig.from_env()
    if video_path is None or config is None:
        write_json(artifacts_dir / "visual_judgments.json", {"version": 3, "enabled": False, "results": []})
        return candidates, {}
    judge = CandidateVisionJudge(config)
    limit = max(1, min(max_candidates, len(candidates)))
    ordered = sorted(candidates, key=_cheap_score, reverse=True)
    results: list[dict[str, Any]] = []; result_map: dict[str, dict[str, Any]] = {}
    enriched_by_id = {candidate.candidate_id: candidate for candidate in candidates}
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


def _apply_moment_reasoning(
    candidates: list[Candidate], judgments: dict[str, CandidateJudgment], visual_results: dict[str, dict[str, Any]],
    segments: list[ClipSegment], artifacts_dir: Path, *, max_candidates: int,
) -> dict[str, dict[str, Any]]:
    config = MomentJudgeConfig.from_env()
    if config is None:
        write_json(artifacts_dir / "moment_judgments.json", {"version": 1, "enabled": False, "results": []})
        return {}
    judge = MomentJudge(config)
    limit = max(1, min(max_candidates, len(candidates)))
    ordered = sorted(candidates, key=_cheap_score, reverse=True)[:limit]
    results: dict[str, dict[str, Any]] = {}; payload: list[dict[str, Any]] = []
    for candidate in ordered:
        before, after = _context_for_candidate(candidate, segments)
        try:
            result = judge.evaluate(candidate, before=before, after=after, visual=visual_results.get(candidate.candidate_id, {}))
        except Exception as exc:
            result = {"clip_worthy": False, "confidence": 0.0, "reason": f"moment judge error: {exc}", "model": config.model}
        results[candidate.candidate_id] = result
        previous = judgments.get(candidate.candidate_id)
        if previous is not None:
            judgments[candidate.candidate_id] = replace(previous, clip_worthy=bool(result.get("clip_worthy", previous.clip_worthy)), hook=float(result.get("hook", previous.hook)), context_independence=float(result.get("context_independence", previous.context_independence)), coherence=float(result.get("coherence", previous.coherence)), substance=float(result.get("substance", previous.substance)), payoff=float(result.get("payoff", previous.payoff)), confidence=float(result.get("confidence", previous.confidence)), reason=str(result.get("reason", previous.reason)), title=str(result.get("suggested_title", previous.title)), model=str(result.get("model", config.model)), raw={**previous.raw, "moment_judgment": result})
        else:
            judgments[candidate.candidate_id] = CandidateJudgment(candidate_id=candidate.candidate_id, clip_worthy=bool(result.get("clip_worthy", False)), hook=float(result.get("hook", 0.0)), context_independence=float(result.get("context_independence", 0.0)), coherence=float(result.get("coherence", 0.0)), substance=float(result.get("substance", 0.0)), payoff=float(result.get("payoff", 0.0)), confidence=float(result.get("confidence", 0.0)), reason=str(result.get("reason", "")), title=str(result.get("suggested_title", "")), model=str(result.get("model", config.model)), raw={"moment_judgment": result})
        payload.append({"candidate_id": candidate.candidate_id, **result})
    write_json(artifacts_dir / "moment_judgments.json", {"version": 1, "enabled": True, "model": config.model, "results": payload})
    return results


def _generate_final_titles(
    ranked: list[tuple[Candidate, Any]], judgments: dict[str, CandidateJudgment], artifacts_dir: Path,
) -> None:
    """Generate title/summary from the exact final transcript interval after ranking."""
    generator = FinalTitleJudge()
    results: list[dict[str, Any]] = []
    for candidate, _quality in ranked:
        try:
            result = generator.evaluate(candidate)
            title = result["title"]
            if not title or _is_placeholder_title(title):
                raise ValueError("final title generator returned an empty or generic title")
            previous = judgments.get(candidate.candidate_id)
            if previous is not None:
                judgments[candidate.candidate_id] = replace(
                    previous,
                    title=title,
                    model=result["model"],
                    raw={**previous.raw, "final_title_generation": {"summary": result["summary"], "title": title}},
                )
            results.append({"candidate_id": candidate.candidate_id, **result})
        except Exception as exc:
            previous = judgments.get(candidate.candidate_id)
            fallback = _fallback_title(candidate)
            if previous is not None and fallback:
                judgments[candidate.candidate_id] = replace(
                    previous,
                    title=fallback,
                    raw={**previous.raw, "final_title_generation_error": str(exc), "title_fallback": True},
                )
            results.append({"candidate_id": candidate.candidate_id, "summary": "", "title": fallback, "model": generator.config.model, "error": str(exc)})
    write_json(artifacts_dir / "title_judgments.json", {"version": 1, "enabled": True, "model": generator.config.model, "results": results})


def run_stage2(
    transcript_path: Path, artifacts_dir: Path, *, video_path: Path | None = None,
    max_judge_candidates: int = 24, max_results: int = 10,
    max_visual_candidates: int | None = None, max_moment_candidates: int | None = None,
    judge: CandidateSemanticJudge | None = None, rank_config: RankConfig = RankConfig(),
) -> dict[str, Any]:
    """Run semantic candidate selection plus multimodal event discovery and judging."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    words = load_words(transcript_path); segments = segment_words(words); semantic_candidates = generate_candidates(segments)
    visual_candidates: list[Candidate] = []; audio_candidates: list[Candidate] = []; media_samples = []; video_duration = 0.0
    if video_path is not None:
        media_samples = build_media_index(video_path, artifacts_dir / "media_index.json")
        if media_samples: video_duration = max(sample.timestamp for sample in media_samples) + 1.0
        if os.getenv("VISUAL_DISCOVERY_ENABLED", "1").lower() not in {"0", "false", "no"}: visual_candidates = discover_visual_candidates(video_path, max_candidates=max(8, max_judge_candidates))
        if os.getenv("AUDIO_DISCOVERY_ENABLED", "1").lower() not in {"0", "false", "no"}: audio_candidates = discover_audio_candidates(media_samples, duration=video_duration, max_candidates=max(8, max_judge_candidates))
        semantic_candidates = [annotate_candidate_features(candidate, media_samples) for candidate in semantic_candidates]
    else:
        write_json(artifacts_dir / "media_index.json", {"version": 1, "samples": []})

    candidates = merge_audio_candidates(merge_visual_candidates(semantic_candidates, visual_candidates), audio_candidates)
    candidates = [_attach_transcript_words(candidate, words) for candidate in candidates]
    write_json(artifacts_dir / "segments.json", {"version": 1, "segments": [_segment_payload(s) for s in segments]})
    write_json(artifacts_dir / "candidates.json", {"version": 7, "candidates": [_candidate_payload(c) for c in candidates]})
    write_json(artifacts_dir / "visual_candidates.json", {"version": 1, "count": len(visual_candidates), "candidates": [_candidate_payload(c) for c in visual_candidates]})
    write_json(artifacts_dir / "audio_candidates.json", {"version": 1, "count": len(audio_candidates), "candidates": [_candidate_payload(c) for c in audio_candidates]})

    candidates_for_judge = sorted(candidates, key=_cheap_score, reverse=True)[:max_judge_candidates]
    semantic_judge = judge or CandidateSemanticJudge(); final_candidates: list[Candidate] = []; judgments: dict[str, CandidateJudgment] = {}
    for original in candidates_for_judge:
        before, after = _context_for_candidate(original, segments); first = semantic_judge.evaluate(original, before=before, after=after)
        candidate = _expand_candidate(original, segments, before=first.needs_before, after=first.needs_after)
        if candidate.start != original.start or candidate.end != original.end:
            expanded_before, expanded_after = _context_for_candidate(candidate, segments); judgments[candidate.candidate_id] = semantic_judge.evaluate(candidate, before=expanded_before, after=expanded_after)
        else:
            judgments[candidate.candidate_id] = first
        final_candidates.append(candidate)

    visual_budget = max_visual_candidates if max_visual_candidates is not None else min(24, max(1, max_results))
    moment_budget = max_moment_candidates if max_moment_candidates is not None else min(24, max(1, max_results))
    final_candidates, visual_results = _apply_visual_reasoning(video_path, final_candidates, artifacts_dir, max_candidates=visual_budget)
    moment_results = _apply_moment_reasoning(final_candidates, judgments, visual_results, segments, artifacts_dir, max_candidates=moment_budget)
    final_candidates, moment_results = _apply_moment_boundaries(final_candidates, moment_results, video_duration)
    for candidate in final_candidates:
        judgment = judgments.get(candidate.candidate_id)
        if judgment is not None:
            judgments[candidate.candidate_id] = _ensure_valid_title(candidate, judgment)
    write_json(artifacts_dir / "moment_judgments.json", {"version": 2, "enabled": bool(moment_results), "model": MomentJudgeConfig.from_env().model if MomentJudgeConfig.from_env() else "", "results": [{"candidate_id": candidate_id, **result} for candidate_id, result in moment_results.items()]})

    fingerprint = config_fingerprint(transcript_path.stat().st_mtime_ns, transcript_path.stat().st_size, max_judge_candidates, max_results, visual_budget, moment_budget, rank_config, getattr(semantic_judge, "config", None), VisionJudgeConfig.from_env(), MomentJudgeConfig.from_env(), "context-expansion-v1", "media-index-v1", "visual-discovery-v2", "vision-reasoning-v3", "audio-discovery-v1", "moment-judge-v2", "moment-boundaries-v1", "discovery-transcript-enrichment-v1", "quality-gate-v1", "title-validation-v1", "final-title-from-transcript-v1")
    ranked = rank_candidates(final_candidates, judgments, config=rank_config, max_results=max_results)
    _generate_final_titles(ranked, judgments, artifacts_dir)
    write_json(artifacts_dir / "candidate_judgments.json", {"version": 10, "fingerprint": fingerprint, "judgments": [_judgment_payload(j) for j in judgments.values()]})

    ranked_payload = []
    for rank, (candidate, quality) in enumerate(ranked, start=1):
        ranked_payload.append({"rank": rank, "candidate_id": candidate.candidate_id, "start": candidate.start, "end": candidate.end, "duration": candidate.duration, "text": candidate.segment.text, "words": [_word_payload(word) for word in candidate.segment.words], "features": candidate.features, "quality_score": quality.value, "score_components": quality.components, "judgment": _judgment_payload(judgments[candidate.candidate_id]), "moment_type": moment_results.get(candidate.candidate_id, {}).get("moment_type", "")})
    write_json(artifacts_dir / "ranked_candidates.json", {"version": 10, "fingerprint": fingerprint, "results": ranked_payload})
    return {"candidates": len(candidates), "semantic_candidates": len(semantic_candidates), "visual_candidates": len(visual_candidates), "audio_candidates": len(audio_candidates), "judged": len(judgments), "moment_judged": len(moment_results), "ranked": len(ranked)}
