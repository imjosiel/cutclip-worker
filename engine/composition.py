from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .domain import Candidate
from .render import render_vertical_clip, write_ass
from .styles import CompositionStyle, composition_style_from_dict
from .vision import CameraPoint


def _load_camera(artifacts_dir: Path, candidate_id: str) -> list[CameraPoint]:
    path = artifacts_dir / f"vision_{candidate_id}.json"
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [CameraPoint(
        timestamp=float(point["timestamp"]),
        center_x=float(point["center_x"]),
        center_y=float(point.get("center_y", 0.0)),
        zoom=float(point.get("zoom", 1.0)),
    ) for point in payload.get("camera", [])]


def render_candidates(video_path: Path, candidates: list[Candidate], artifacts_dir: Path, output_dir: Path, style: CompositionStyle | dict | None = None) -> list[dict[str, Any]]:
    """Render ranked candidates with configurable title and caption presets."""
    config = style if isinstance(style, CompositionStyle) else composition_style_from_dict(style)
    subtitle_dir = output_dir / "subtitles"
    video_dir = output_dir / "videos"
    subtitle_dir.mkdir(parents=True, exist_ok=True)
    video_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for candidate in candidates:
        ass_path = subtitle_dir / f"{candidate.candidate_id}.ass"
        mp4_path = video_dir / f"{candidate.candidate_id}.mp4"
        camera = _load_camera(artifacts_dir, candidate.candidate_id)
        write_ass(candidate.segment.words, candidate.start, candidate.end, ass_path, style=config)
        render_vertical_clip(video_path, mp4_path, candidate.start, candidate.end, ass_path, camera=camera, title=candidate.title, style=config)
        results.append({
            "candidate_id": candidate.candidate_id,
            "title": candidate.title,
            "duration": candidate.duration,
            "mp4_filename": mp4_path.name,
            "ass_filename": ass_path.name,
            "caption_preset": config.caption.name,
            "title_preset": config.title.name,
            "mp4_url": f"/api/download?type=mp4&filename={mp4_path.name}",
        })
    return results
