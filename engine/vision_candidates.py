from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from .domain import Candidate, ClipSegment


def _event_peaks(video_path: Path, *, sample_seconds: float = 1.0, threshold: float = 0.18) -> list[dict[str, float]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    step = max(1, round(fps * sample_seconds)) if fps else 1
    previous: np.ndarray | None = None
    events: list[dict[str, float]] = []
    index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if index % step == 0:
            gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 90))
            motion = float(np.mean(cv2.absdiff(gray, previous)) / 255.0) if previous is not None else 0.0
            brightness_change = float(abs(float(np.mean(gray)) - float(np.mean(previous))) / 255.0) if previous is not None else 0.0
            signal = min(1.0, 0.7 * motion + 0.3 * brightness_change)
            if signal >= threshold:
                events.append({"timestamp": index / fps if fps else float(index), "score": signal})
            previous = gray
        index += 1
    cap.release()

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

    events = sorted(_event_peaks(video_path, sample_seconds=sample_seconds), key=lambda item: item["score"], reverse=True)[:max_candidates]
    candidates: list[Candidate] = []
    for rank, event in enumerate(events, start=1):
        start = max(0.0, event["timestamp"] - 4.0)
        end = min(duration, max(start + 12.0, event["timestamp"] + 8.0))
        if end - start > 75.0:
            end = start + 75.0
        candidate_id = f"visual-{rank:03d}-{int(start * 1000):010d}"
        candidates.append(Candidate(
            candidate_id=candidate_id,
            segment=ClipSegment(start=start, end=end, words=tuple()),
            features={
                "visual_event_score": event["score"],
                "visual_event_timestamp": event["timestamp"],
                "visual_discovery": 1.0,
            },
        ))
    return candidates


def merge_visual_candidates(semantic: list[Candidate], visual: list[Candidate], *, iou_threshold: float = 0.35) -> list[Candidate]:
    merged = list(semantic)
    for candidate in visual:
        match_index = next((i for i, existing in enumerate(merged) if _iou(candidate, existing) >= iou_threshold), None)
        if match_index is None:
            merged.append(candidate)
            continue
        existing = merged[match_index]
        features = dict(existing.features)
        features.update({key: value for key, value in candidate.features.items() if key.startswith("visual_")})
        merged[match_index] = replace(existing, features=features)
    return merged


def _iou(a: Candidate, b: Candidate) -> float:
    intersection = max(0.0, min(a.end, b.end) - max(a.start, b.start))
    union = max(a.end, b.end) - min(a.start, b.start)
    return intersection / union if union > 0 else 0.0
