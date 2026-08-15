from __future__ import annotations

import json
from pathlib import Path

import cv2

from .domain import Candidate
from .vision import CameraPoint, NearestSubjectTracker, SubjectDetector, build_virtual_camera, choose_primary_subject


def run_stage3_candidate_vision(
    video_path: Path,
    candidates: list[Candidate],
    artifacts_dir: Path,
    detector: SubjectDetector,
    *,
    sample_every_frames: int = 3,
) -> list[dict]:
    """Analyze only ranked candidates and emit generic tracking/edit artifacts."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    results: list[dict] = []

    for candidate in candidates:
        tracker = NearestSubjectTracker()
        points: list[CameraPoint] = []
        tracking_frames: list[dict] = []
        start_frame = max(0, int(candidate.start * fps))
        end_frame = max(start_frame, int(candidate.end * fps))

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        frame_index = start_frame
        while frame_index <= end_frame:
            ok, frame = cap.read()
            if not ok:
                break
            if (frame_index - start_frame) % max(1, sample_every_frames) == 0:
                detected = list(detector.detect(frame))
                tracked = tracker.update(detected)
                primary = choose_primary_subject(tracked, width, height)
                if primary is not None:
                    points.append(CameraPoint(frame_index / fps, primary.center_x, primary.center_y, 1.0))
                tracking_frames.append({
                    "frame": frame_index,
                    "timestamp": frame_index / fps,
                    "subjects": [
                        {"track_id": s.track_id, "class_id": s.class_id, "confidence": s.confidence,
                         "bbox": [s.x1, s.y1, s.x2, s.y2]}
                        for s in tracked
                    ],
                    "primary_track_id": primary.track_id if primary else None,
                })
            frame_index += 1

        camera = build_virtual_camera(points, width, height)
        payload = {
            "candidate_id": candidate.candidate_id,
            "video": {"width": width, "height": height, "fps": fps},
            "tracking": tracking_frames,
            "camera": [point.__dict__ for point in camera],
        }
        path = artifacts_dir / f"vision_{candidate.candidate_id}.json"
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        results.append(payload)

    cap.release()
    return results
