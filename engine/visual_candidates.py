from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .domain import Candidate, ClipSegment, Word


def _window(start: float, end: float, duration: float, *, min_seconds: float = 12.0, max_seconds: float = 75.0) -> tuple[float, float]:
    target = min(max(end - start, min_seconds), max_seconds)
    center = (start + end) / 2.0
    left = max(0.0, center - target / 2.0)
    right = min(duration, left + target)
    left = max(0.0, right - target)
    return left, right


def _event_peaks(video_path: Path, *, sample_seconds: float = 1.0, threshold: float = 0.18) -> list[dict[str, float]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
    duration = frames / fps if fps else 0.0
    step = max(1, round(fps * sample_seconds)) if fps else 1
    previous: np.ndarray | None = None
    events: list[dict[str, float]] = []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 90))
            motion = float(np.mean(cv2.absdiff(gray, previous)) / 255.0) if previous is not None else 0.0
            brightness = float(abs(float(np.mean(gray)) - float(np.mean(previous))) / 255.0) if previous is not None else 0.0
            signal = min(1.0, 0.7 * motion + 0.3 * brightness)
            if signal >= threshold:
                events.append({"timestamp": i / fps if fps else float(i), "score": signal})
            previous = gray
        i += 1
    cap.release()

    # Collapse adjacent peaks into one event so a long animation/camera movement
    # does not produce dozens of almost-identical candidates.
    collapsed: list[dict[str, float]] = []
    for event in events:
        if collapsed and event["timestamp"] - collapsed[-1]["timestamp"] <= 3.0:
            if event["score"] > collapsed[-1]["score"]:
                collapsed[-1] = event
        else:
            collapsed.append(event)
    return collapsed


def discover_visual_candidates(video_path: Path, *, max_candidates: int = 24, sample_seconds: float = 1.0) -> list[Candidate]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
    duration = frame_count / fps if fps else 0.0
    cap.release()

    events = _event_peaks(video_path, sample_seconds=sample_seconds)
    ranked = sorted(events, key=lambda item: item["score"], reverse=True)[:max_candidates]
    candidates: list[Candidate] = []
    for rank, event in enumerate(ranked):
        start, end = _window(event["timestamp"] - 4.0, event["timestamp"] + 8.0, duration)
        candidate_id = f"visual-{rank + 1:03d}-{int(start * 1000):010d}"
        segment = ClipSegment(start=start, end=end, words=tuple())
        candidates.append(Candidate(candidate_id=candidate_id, segment=segment, title="", summary="", features={
            "visual_event_score": event["score"],
            "visual_event_timestamp": event["timestamp"],
            "visual_discovery": 1.0,
        }))
    return candidates


def merge_visual_candidates(semantic: list[Candidate], visual: list[Candidate], *, iou_threshold: float = 0.35) -> list[Candidate]:
    merged = list(semantic)
    for candidate in visual:
        overlap = False
        for existing in merged:
            intersection = max(0.0, min(candidate.end, existing.end) - max(candidate.start, existing.start))
            union = max(candidate.end, existing.end) - min(candidate.start, existing.start)
            if union > 0 and intersection / union >= iou_threshold:
                overlap = True
                features = dict(existing.features)
                features.update({k: v for k, v in candidate.features.items() if k.startswith("visual_")})
                idx = merged.index(existing)
                merged[idx] = replace(existing, features=features)
                break
        if not overlap:
            merged.append(candidate)
    return merged
