from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from artifact_schemas import CandidatePoolArtifact, ContentCandidate, WordTimestamp
from schemas import JobStatusEnum
from stage1_transcribe import run_stage1_transcribe
from stage3_track import run_stage3_track_and_reframe
from stage4_render import run_stage4_render_edits
from engine.stage2 import run_stage2


def _candidate_pool_from_ranked(
    ranked_path: Path,
    source_video_path: Path,
) -> CandidatePoolArtifact:
    """Bridge the new semantic engine artifact to the legacy Stage 3 contract."""
    data = json.loads(ranked_path.read_text(encoding="utf-8"))
    candidates: list[ContentCandidate] = []

    for item in data.get("results", []):
        judgment = item.get("judgment", {})
        candidates.append(
            ContentCandidate(
                candidate_id=item["candidate_id"],
                start_sec=float(item["start"]),
                end_sec=float(item["end"]),
                duration_sec=float(item["duration"]),
                title=str(judgment.get("suggested_title", "")),
                summary=str(item.get("text", "")),
                candidate_quality_score=float(item.get("quality_score", 0.0)),
                metrics=item.get("score_components", {}),
                reasons=[str(judgment.get("reason", ""))],
                words=[
                    WordTimestamp(
                        word=str(word.get("text", "")),
                        start=float(word["start"]),
                        end=float(word["end"]),
                        confidence=word.get("confidence"),
                    )
                    for word in item.get("words", [])
                    if word.get("start") is not None and word.get("end") is not None
                ],
            )
        )

    return CandidatePoolArtifact(
        source_video_path=str(source_video_path),
        candidates=candidates,
    )


def run_real_ai_pipeline(video_path_str: str, target_cuts: int, progress_callback) -> list[dict[str, Any]]:
    """Generic four-stage pipeline with the new semantic engine as the Stage 2 source of truth."""
    video_path = Path(video_path_str)
    if not video_path.exists():
        raise FileNotFoundError(f"Source video does not exist: {video_path}")

    output_dir = Path(os.getenv("OPUSCLIP_OUTPUT_DIR", "./outputs")).resolve()
    artifacts_dir = output_dir / "artifacts" / video_path.stem
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    progress_callback(JobStatusEnum.QUEUED, 5.0)
    progress_callback(JobStatusEnum.TRANSCRIBING, 15.0)

    # Stage 1: Faster-Whisper -> transcript.json
    transcript = run_stage1_transcribe(video_path, artifacts_dir)
    transcript_path = artifacts_dir / "transcript.json"

    # Stage 2: semantic segmentation -> candidate generation -> LLM judge -> ranking
    progress_callback(JobStatusEnum.TRANSCRIBING, 40.0)
    stage2_stats = run_stage2(
        transcript_path,
        artifacts_dir,
        max_judge_candidates=max(8, min(30, target_cuts * 3)),
        max_results=max(1, target_cuts),
    )
    ranked_path = artifacts_dir / "ranked_candidates.json"
    candidate_pool = _candidate_pool_from_ranked(ranked_path, video_path)

    if not candidate_pool.candidates:
        raise RuntimeError(
            f"Stage 2 selected no clip-worthy candidates (generated={stage2_stats['candidates']}, "
            f"judged={stage2_stats['judged']})"
        )

    # Stage 3: vision/reframing runs only on semantically selected candidates.
    progress_callback(JobStatusEnum.TRACKING, 65.0)
    edits = run_stage3_track_and_reframe(candidate_pool, video_path, artifacts_dir)

    # Stage 4: composition/rendering.
    progress_callback(JobStatusEnum.RENDERING, 85.0)
    rendered_cuts = run_stage4_render_edits(candidate_pool, edits, video_path, output_dir)

    progress_callback(JobStatusEnum.COMPLETED, 100.0)
    return rendered_cuts
