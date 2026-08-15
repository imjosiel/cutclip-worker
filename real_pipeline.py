from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from artifact_schemas import CandidatePoolArtifact, ContentCandidate, WordTimestamp
from schemas import JobStatusEnum
from stage1_transcribe import run_stage1_transcribe
from engine.stage2 import run_stage2
from engine.stage3 import run_stage3_candidate_vision
from engine.vision import YoloSubjectDetector
from engine.domain import Candidate, ClipSegment, Word
from engine.composition import render_candidates


def _candidate_pool_from_ranked(ranked_path: Path, source_video_path: Path) -> CandidatePoolArtifact:
    data = json.loads(ranked_path.read_text(encoding="utf-8"))
    candidates: list[ContentCandidate] = []
    for item in data.get("results", []):
        judgment = item.get("judgment", {})
        candidates.append(ContentCandidate(candidate_id=item["candidate_id"], start_sec=float(item["start"]), end_sec=float(item["end"]), duration_sec=float(item["duration"]), title=str(judgment.get("suggested_title", "")), summary=str(item.get("text", "")), candidate_quality_score=float(item.get("quality_score", 0.0)), metrics=item.get("score_components", {}), reasons=[str(judgment.get("reason", ""))], words=[WordTimestamp(word=str(w.get("text", "")), start=float(w["start"]), end=float(w["end"]), confidence=w.get("confidence")) for w in item.get("words", []) if w.get("start") is not None and w.get("end") is not None]))
    return CandidatePoolArtifact(source_video_path=str(source_video_path), candidates=candidates)


def _engine_candidates(ranked_path: Path) -> list[Candidate]:
    data = json.loads(ranked_path.read_text(encoding="utf-8"))
    return [Candidate(item["candidate_id"], ClipSegment(float(item["start"]), float(item["end"]), tuple(Word(str(w.get("text", "")), float(w["start"]), float(w["end"]), w.get("confidence")) for w in item.get("words", []))), str(item.get("judgment", {}).get("suggested_title", ""))) for item in data.get("results", [])]


def run_real_ai_pipeline(video_path_str: str, target_cuts: int, progress_callback) -> list[dict[str, Any]]:
    video_path = Path(video_path_str)
    if not video_path.exists():
        raise FileNotFoundError(f"Source video does not exist: {video_path}")
    output_dir = Path(os.getenv("OPUSCLIP_OUTPUT_DIR", "./outputs")).resolve()
    artifacts_dir = output_dir / "artifacts" / video_path.stem
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    progress_callback(JobStatusEnum.QUEUED, 5.0)
    progress_callback(JobStatusEnum.TRANSCRIBING, 15.0)
    run_stage1_transcribe(video_path, artifacts_dir)
    transcript_path = artifacts_dir / "transcript.json"

    progress_callback(JobStatusEnum.TRANSCRIBING, 40.0)
    stats = run_stage2(transcript_path, artifacts_dir, max_judge_candidates=max(8, min(30, target_cuts * 3)), max_results=max(1, target_cuts))
    ranked_path = artifacts_dir / "ranked_candidates.json"
    pool = _candidate_pool_from_ranked(ranked_path, video_path)
    candidates = _engine_candidates(ranked_path)
    if not candidates:
        raise RuntimeError(f"Stage 2 selected no clip-worthy candidates (generated={stats['candidates']}, judged={stats['judged']})")

    progress_callback(JobStatusEnum.TRACKING, 60.0)
    try:
        detector = YoloSubjectDetector(os.getenv("OPUSCLIP_VISION_MODEL", "yolov8n.pt"))
    except Exception as exc:
        raise RuntimeError(f"Stage 3 vision detector initialization failed: {exc}") from exc
    vision = run_stage3_candidate_vision(video_path, candidates, artifacts_dir, detector)
    (artifacts_dir / "vision.json").write_text(json.dumps({"candidates": vision}, ensure_ascii=False, indent=2), encoding="utf-8")

    progress_callback(JobStatusEnum.RENDERING, 82.0)
    rendered = render_candidates(video_path, candidates, artifacts_dir, output_dir)
    progress_callback(JobStatusEnum.COMPLETED, 100.0)
    return rendered
