from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np


@dataclass(frozen=True)
class Subject:
    track_id: int
    class_id: int
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def center_x(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def center_y(self) -> float:
        return (self.y1 + self.y2) / 2.0

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


class SubjectDetector(Protocol):
    def detect(self, frame: np.ndarray) -> Sequence[Subject]: ...


class YoloSubjectDetector:
    """Generic YOLO detector. Class filtering is configurable, not content-specific."""

    def __init__(self, model_name: str = "yolov8n.pt", classes: Sequence[int] | None = (0,)) -> None:
        from ultralytics import YOLO

        self.model = YOLO(model_name)
        self.classes = set(classes) if classes is not None else None

    def detect(self, frame: np.ndarray) -> Sequence[Subject]:
        result = self.model(frame, verbose=False)[0]
        subjects: list[Subject] = []
        for index, box in enumerate(result.boxes):
            class_id = int(box.cls[0])
            if self.classes is not None and class_id not in self.classes:
                continue
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().tolist()
            subjects.append(
                Subject(
                    track_id=index,
                    class_id=class_id,
                    confidence=float(box.conf[0]),
                    x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2),
                )
            )
        return subjects


@dataclass
class _TrackState:
    track_id: int
    x: float
    y: float
    area: float
    confidence: float
    missed: int = 0


class NearestSubjectTracker:
    """Lightweight identity continuity tracker using center distance + area similarity."""

    def __init__(self, max_distance: float = 180.0, max_missed: int = 8) -> None:
        self.max_distance = max_distance
        self.max_missed = max_missed
        self._next_id = 1
        self._tracks: dict[int, _TrackState] = {}

    def update(self, subjects: Sequence[Subject]) -> list[Subject]:
        unmatched = set(range(len(subjects)))
        assignments: dict[int, int] = {}

        candidates: list[tuple[float, int, int]] = []
        for track_id, track in self._tracks.items():
            for i, subject in enumerate(subjects):
                distance = float(np.hypot(subject.center_x - track.x, subject.center_y - track.y))
                area_ratio = min(subject.area, track.area) / max(subject.area, track.area, 1.0)
                cost = distance + (1.0 - area_ratio) * 120.0
                if distance <= self.max_distance:
                    candidates.append((cost, track_id, i))

        for _, track_id, index in sorted(candidates):
            if index not in unmatched or track_id in assignments:
                continue
            assignments[track_id] = index
            unmatched.remove(index)

        updated: list[Subject] = []
        for track_id, index in assignments.items():
            subject = subjects[index]
            self._tracks[track_id] = _TrackState(track_id, subject.center_x, subject.center_y, subject.area, subject.confidence)
            updated.append(Subject(track_id, subject.class_id, subject.confidence, subject.x1, subject.y1, subject.x2, subject.y2))

        for index in unmatched:
            subject = subjects[index]
            track_id = self._next_id
            self._next_id += 1
            self._tracks[track_id] = _TrackState(track_id, subject.center_x, subject.center_y, subject.area, subject.confidence)
            updated.append(Subject(track_id, subject.class_id, subject.confidence, subject.x1, subject.y1, subject.x2, subject.y2))

        active_ids = {subject.track_id for subject in updated}
        for track_id, track in list(self._tracks.items()):
            if track_id not in active_ids:
                track.missed += 1
                if track.missed > self.max_missed:
                    del self._tracks[track_id]

        return updated


def choose_primary_subject(subjects: Sequence[Subject], frame_width: int, frame_height: int) -> Subject | None:
    """Choose a stable visual subject using size, confidence and distance from frame center."""
    if not subjects:
        return None
    frame_area = max(1.0, float(frame_width * frame_height))
    cx, cy = frame_width / 2.0, frame_height / 2.0

    def score(subject: Subject) -> float:
        size = min(1.0, subject.area / (frame_area * 0.35))
        confidence = subject.confidence
        distance = min(1.0, float(np.hypot(subject.center_x - cx, subject.center_y - cy)) / max(frame_width, frame_height))
        return 0.55 * size + 0.30 * confidence + 0.15 * (1.0 - distance)

    return max(subjects, key=score)


@dataclass(frozen=True)
class CameraPoint:
    timestamp: float
    center_x: float
    center_y: float
    zoom: float


def build_virtual_camera(points: Sequence[CameraPoint], frame_width: int, frame_height: int, aspect: float = 9 / 16) -> list[CameraPoint]:
    """Create bounded 9:16 camera points with edge-safe exponential smoothing."""
    if not points:
        return []
    alpha = 0.18
    smoothed_x = points[0].center_x
    smoothed_y = points[0].center_y
    result: list[CameraPoint] = []
    crop_width = min(frame_width, frame_height * aspect)
    half_crop = crop_width / 2.0

    for point in points:
        smoothed_x += alpha * (point.center_x - smoothed_x)
        smoothed_y += alpha * (point.center_y - smoothed_y)
        bounded_x = max(half_crop, min(frame_width - half_crop, smoothed_x))
        bounded_y = max(frame_height / 2.0, min(frame_height / 2.0, smoothed_y))
        result.append(CameraPoint(point.timestamp, bounded_x, bounded_y, max(1.0, point.zoom)))
    return result
