from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class MediaSample:
    timestamp: float
    motion: float
    brightness_change: float
    audio_rms: float


def _audio_rms(video_path: Path, duration: float, sample_rate: int = 8000, hop_seconds: float = 1.0) -> list[tuple[float, float]]:
    if duration <= 0:
        return []
    samples = int(duration * sample_rate)
    command = [
        "ffmpeg", "-v", "error", "-i", str(video_path), "-vn", "-ac", "1",
        "-ar", str(sample_rate), "-f", "f32le", "-t", str(duration), "pipe:1",
    ]
    try:
        raw = subprocess.run(command, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return []
    values = np.frombuffer(raw, dtype=np.float32)
    if values.size == 0:
        return []
    values = values[:samples]
    hop = max(1, int(sample_rate * hop_seconds))
    result: list[tuple[float, float]] = []
    for start in range(0, values.size, hop):
        chunk = values[start:start + hop]
        if chunk.size:
            result.append((start / sample_rate, float(np.sqrt(np.mean(np.square(chunk))) + 1e-9)))
    maximum = max((value for _, value in result), default=1.0)
    return [(timestamp, min(1.0, value / maximum)) for timestamp, value in result]


def build_media_index(video_path: Path, output_path: Path, *, sample_seconds: float = 1.0) -> list[MediaSample]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video for media indexing: {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
    duration = frame_count / fps if fps > 0 else 0.0
    step = max(1, round(fps * sample_seconds)) if fps > 0 else 1
    audio = dict(_audio_rms(video_path, duration, hop_seconds=sample_seconds))
    samples: list[MediaSample] = []
    previous: np.ndarray | None = None
    frame_index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame_index % step == 0:
            gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 90))
            if previous is None:
                motion = 0.0
            else:
                motion = float(np.mean(cv2.absdiff(gray, previous)) / 255.0)
            brightness = float(abs(float(np.mean(gray)) - float(np.mean(previous))) / 255.0) if previous is not None else 0.0
            timestamp = frame_index / fps if fps > 0 else float(frame_index)
            samples.append(MediaSample(timestamp, min(1.0, motion), min(1.0, brightness), audio.get(round(timestamp), 0.0)))
            previous = gray
        frame_index += 1
    capture.release()
    payload = {"version": 1, "sample_seconds": sample_seconds, "samples": [sample.__dict__ for sample in samples]}
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return samples


def annotate_candidate_features(candidate, samples: list[MediaSample]):
    from dataclasses import replace
    if not samples:
        return candidate
    inside = [sample for sample in samples if candidate.start <= sample.timestamp <= candidate.end]
    if not inside:
        return candidate
    features = dict(candidate.features)
    features["visual_motion_mean"] = float(np.mean([sample.motion for sample in inside]))
    features["visual_motion_peak"] = float(max(sample.motion for sample in inside))
    features["audio_energy_mean"] = float(np.mean([sample.audio_rms for sample in inside]))
    features["audio_energy_peak"] = float(max(sample.audio_rms for sample in inside))
    features["visual_change_peak"] = float(max(sample.brightness_change for sample in inside))
    return replace(candidate, features=features)
