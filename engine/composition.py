from __future__ import annotations

from pathlib import Path
from typing import Any

from .domain import Candidate
from .render import render_vertical_clip, write_ass


def render_candidates(video_path: Path, candidates: list[Candidate], artifacts_dir: Path, output_dir: Path) -> list[dict[str, Any]]:
    """Generic composition stage. Styling is configuration, not content-specific code."""
    subtitle_dir = output_dir / "subtitles"
    video_dir = output_dir / "videos"
    subtitle_dir.mkdir(parents=True, exist_ok=True)
    video_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    for candidate in candidates:
        ass_path = subtitle_dir / f"{candidate.candidate_id}.ass"
        mp4_path = video_dir / f"{candidate.candidate_id}.mp4"
        write_ass(candidate.segment.words, candidate.start, candidate.end, ass_path)
        render_vertical_clip(video_path, mp4_path, candidate.start, candidate.end, ass_path)
        results.append({
            "candidate_id": candidate.candidate_id,
            "title": candidate.title,
            "duration": candidate.duration,
            "mp4_filename": mp4_path.name,
            "ass_filename": ass_path.name,
            "mp4_url": f"/api/download?type=mp4&filename={mp4_path.name}",
        })
    return results
