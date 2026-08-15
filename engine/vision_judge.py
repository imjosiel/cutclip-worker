from __future__ import annotations

import base64
import json
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2

from .domain import Candidate


@dataclass(frozen=True)
class VisionJudgeConfig:
    base_url: str
    model: str
    timeout_seconds: float = 120.0
    frame_count: int = 4
    jpeg_quality: int = 72

    @classmethod
    def from_env(cls) -> "VisionJudgeConfig | None":
        base_url = os.getenv("VISION_LLM_BASE_URL", "").strip()
        model = os.getenv("VISION_LLM_MODEL", "").strip()
        if not base_url or not model:
            return None
        return cls(
            base_url=base_url,
            model=model,
            timeout_seconds=float(os.getenv("VISION_LLM_TIMEOUT_SECONDS", "120")),
            frame_count=max(2, int(os.getenv("VISION_LLM_FRAME_COUNT", "4"))),
            jpeg_quality=max(40, min(95, int(os.getenv("VISION_LLM_JPEG_QUALITY", "72")))),
        )


class CandidateVisionJudge:
    """Expensive visual reasoning performed only on already shortlisted candidates."""

    def __init__(self, config: VisionJudgeConfig):
        self.config = config

    def evaluate(self, video_path: Path, candidate: Candidate) -> dict[str, Any]:
        frames = self._extract_frames(video_path, candidate.start, candidate.end)
        if not frames:
            return {"visual_event_score": 0.5, "confidence": 0.0, "scene_summary": "No frames available.", "reason": ""}

        content: list[dict[str, Any]] = [{"type": "text", "text": self._prompt(candidate)}]
        for timestamp, jpeg in frames:
            content.append({"type": "text", "text": f"Frame timestamp: {timestamp:.2f}s"})
            content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")}})

        payload = {
            "model": self.config.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": "You analyze sampled video frames for short-form clip discovery. Return JSON only."},
                {"role": "user", "content": content},
            ],
        }
        request = urllib.request.Request(
            self.config.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.config.timeout_seconds) as response:
            result = json.loads(response.read().decode("utf-8"))
        content_text = result["choices"][0]["message"]["content"]
        data = self._parse_json(content_text)
        return {
            "visual_event_score": self._bounded(data.get("visual_event_score", 0.5)),
            "event_intensity": self._bounded(data.get("event_intensity", 0.5)),
            "narrative_relevance": self._bounded(data.get("narrative_relevance", 0.5)),
            "temporal_payoff": self._bounded(data.get("temporal_payoff", 0.5)),
            "confidence": self._bounded(data.get("confidence", 0.0)),
            "event_type": str(data.get("event_type", "unknown")),
            "scene_summary": str(data.get("scene_summary", "")),
            "event_summary": str(data.get("event_summary", "")),
            "subjects": [str(item) for item in data.get("subjects", []) if item is not None],
            "suggested_title": str(data.get("suggested_title", "")),
            "reason": str(data.get("reason", "")),
            "model": self.config.model,
            "frame_timestamps": [timestamp for timestamp, _ in frames],
        }

    def _extract_frames(self, video_path: Path, start: float, end: float) -> list[tuple[float, bytes]]:
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            return []
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0:
            capture.release()
            return []
        count = max(2, self.config.frame_count)
        timestamps = [start + (end - start) * i / (count - 1) for i in range(count)]
        frames: list[tuple[float, bytes]] = []
        for timestamp in timestamps:
            capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000.0)
            ok, frame = capture.read()
            if not ok:
                continue
            height, width = frame.shape[:2]
            scale = min(1.0, 960.0 / max(height, width))
            if scale < 1.0:
                frame = cv2.resize(frame, (max(1, int(width * scale)), max(1, int(height * scale))))
            ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), self.config.jpeg_quality])
            if ok:
                frames.append((timestamp, encoded.tobytes()))
        capture.release()
        return frames

    @staticmethod
    def _bounded(value: Any) -> float:
        try:
            return max(0.0, min(1.0, float(value)))
        except (TypeError, ValueError):
            return 0.0

    @staticmethod
    def _parse_json(content: str) -> dict[str, Any]:
        text = content.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("Vision judge response must be a JSON object")
        return data

    @staticmethod
    def _prompt(candidate: Candidate) -> str:
        features = candidate.features
        audio_score = features.get("audio_event_score", features.get("audio_energy_peak", 0.0))
        audio_delta = features.get("audio_event_delta", 0.0)
        visual_score = features.get("visual_event_score", features.get("visual_motion_peak", 0.0))
        return f"""Analyze these sampled frames from a candidate video clip ({candidate.duration:.1f}s).\n\nTranscript:\n{candidate.segment.text}\n\nNon-verbal media evidence measured before this visual pass:\n- audio event score: {audio_score:.2f}\n- abrupt audio delta: {audio_delta:.2f}\n- visual event/motion score: {visual_score:.2f}\n\nThese are signals, not facts. Use the frames to verify what actually happens. A high audio score can indicate a scream, impact, reaction, explosion, applause, music transition or another sudden sound, but the frames may reveal a different cause.\n\nReturn exactly one JSON object with these fields:\nevent_type (short label such as gameplay_outcome, reaction, physical_action, reveal, confrontation, joke, accident, scene_change, other), visual_event_score (0-1), event_intensity (0-1), narrative_relevance (0-1), temporal_payoff (0-1), confidence (0-1), scene_summary, event_summary, subjects (array of short strings), suggested_title, reason.\n\nDescribe what visibly happens, not what you wish happened. Pay special attention to gameplay outcomes, reactions, physical actions, accidents, reveals, confrontations, unusual events and information absent from the transcript. temporal_payoff measures whether the sampled sequence builds toward a visible outcome. narrative_relevance measures how useful the visual event is for a short clip. Do not judge captions, color grading, editing quality or platform aesthetics."""
