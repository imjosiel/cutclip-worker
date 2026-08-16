from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from schemas import JobStatusEnum, StyleConfig
from stage1_transcribe import run_stage1_transcribe
from engine.stage2 import run_stage2
from engine.stage3 import run_stage3_candidate_vision
from engine.vision import YoloSubjectDetector
from engine.domain import Candidate, ClipSegment, Word
from engine.transcript import load_words
from engine.composition import render_candidates
from engine.job_context import reset_title_language, set_title_language


_GENERIC_TITLES = {
    "breve demonstração",
    "breve demonstracao",
    "momento sem evento",
    "momento sem eventos",
    "sem evento",
    "sem eventos",
    "no event",
    "no events",
    "eventless moment",
    "no significant event",
}


def _title_from_words(words: tuple[Word, ...]) -> str:
    text = " ".join(word.text.strip() for word in words if word.text.strip())
    return text[:100].strip(" ,.;:!?-")


def _engine_candidates(ranked_path: Path, transcript_path: Path) -> list[Candidate]:
    data = json.loads(ranked_path.read_text(encoding="utf-8"))
    transcript_words = load_words(transcript_path)
    candidates: list[Candidate] = []

    for item in data.get("results", []):
        start = float(item["start"])
        end = float(item["end"])
        words = tuple(
            Word(
                str(w.get("text", w.get("word", ""))),
                float(w["start"]),
                float(w["end"]),
                w.get("confidence"),
            )
            for w in item.get("words", [])
            if w.get("start") is not None and w.get("end") is not None and str(w.get("text", w.get("word", ""))).strip()
        )

        # The final moment judge can move the boundaries after the original
        # candidate was enriched. Rehydrate captions from the authoritative
        # transcript using the FINAL interval instead of trusting a stale/empty
        # candidate word list from an earlier stage.
        final_words = tuple(word for word in transcript_words if word.end > start and word.start < end)
        if final_words:
            words = final_words

        title = str(item.get("judgment", {}).get("suggested_title", "")).strip()
        if title.lower() in _GENERIC_TITLES or not title:
            title = _title_from_words(words)

        candidates.append(
            Candidate(
                item["candidate_id"],
                ClipSegment(start, end, words),
                title,
                features=item.get("features", {}),
            )
        )

    return candidates


def run_real_ai_pipeline(video_path_str: str, target_cuts: int, progress_callback, style_config: StyleConfig | dict[str, Any] | None = None) -> list[dict[str, Any]]:
    video_path = Path(video_path_str)
    if not video_path.exists():
        raise FileNotFoundError(f"Source video does not exist: {video_path}")
    output_dir = Path(os.getenv("CUTCLIP_OUTPUT_DIR", "./outputs")).resolve()
    artifacts_dir = output_dir / "artifacts" / video_path.stem
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    style = style_config.model_dump() if isinstance(style_config, StyleConfig) else (style_config or {})

    progress_callback(JobStatusEnum.QUEUED, 5.0)
    progress_callback(JobStatusEnum.TRANSCRIBING, 15.0)
    run_stage1_transcribe(video_path, artifacts_dir)
    transcript_path = artifacts_dir / "transcript.json"

    progress_callback(JobStatusEnum.TRANSCRIBING, 40.0)
    judge_budget = max(24, min(100, target_cuts * 5))
    visual_budget = max(1, min(24, target_cuts))
    moment_budget = max(1, min(24, target_cuts))
    language_config = style.get("language") or {}
    title_language = str(language_config.get("title", "source")) if isinstance(language_config, dict) else "source"
    title_language_token = set_title_language(title_language)
    try:
        stats = run_stage2(
            transcript_path,
            artifacts_dir,
            video_path=video_path,
            max_judge_candidates=judge_budget,
            max_visual_candidates=visual_budget,
            max_moment_candidates=moment_budget,
            max_results=max(1, target_cuts),
        )
    finally:
        reset_title_language(title_language_token)
    ranked_path = artifacts_dir / "ranked_candidates.json"
    candidates = _engine_candidates(ranked_path, transcript_path)
    if not candidates:
        raise RuntimeError(f"Stage 2 selected no candidates (generated={stats['candidates']}, judged={stats['judged']})")

    progress_callback(JobStatusEnum.TRACKING, 60.0)
    try:
        detector = YoloSubjectDetector(os.getenv("CUTCLIP_VISION_MODEL", "yolov8n.pt"))
    except Exception as exc:
        raise RuntimeError(f"Stage 3 vision detector initialization failed: {exc}") from exc
    vision = run_stage3_candidate_vision(video_path, candidates, artifacts_dir, detector)
    (artifacts_dir / "vision.json").write_text(json.dumps({"candidates": vision}, ensure_ascii=False, indent=2), encoding="utf-8")

    progress_callback(JobStatusEnum.RENDERING, 82.0)
    rendered = render_candidates(video_path, candidates, artifacts_dir, output_dir, style=style)
    progress_callback(JobStatusEnum.COMPLETED, 100.0)
    return rendered
