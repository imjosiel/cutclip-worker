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

        content: list[dict[str, Any]] = [{
            "type": "text",
            "text": self._prompt(candidate),
        }]
        for timestamp, jpeg in frames:
            content.append({
                "type": "text",
                "text": f"Frame timestamp: {timestamp:.2f}s",
            })
            content.append({
                "type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")},
            })

        payload = {
            "model": self.config.model,
            "temperature": 0,
            "messages": [
                {
                    "role": "system",
                    "content": "You analyze sampled video frames for short-form clip discovery. Return JSON only.",
                },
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
            "confidence": self._bounded(data.get("confidence", 0.0)),
            "scene_summary": str(data.get("scene_summary", "")),
            "event_summary": str(data.get("event_summary", "")),
            "subjects": [str(item) for item in data.get("subjects", []) if item is not None],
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
            frame = cv2.resize(frame, (min(960, frame.shape[1]), min(960, frame.shape[0])))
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
        return f"""Analyze these sampled frames from a candidate video clip ({candidate.duration:.1f}s).\n\nTranscript:\n{candidate.segment.text}\n\nReturn exactly these JSON fields:\nvisual_event_score (0-1), confidence (0-1), scene_summary, event_summary, subjects (array of short strings), reason.\n\nScore how much the visual content contributes to making this a compelling short clip. Consider visible events, reactions, gameplay outcomes, physical actions, scene changes, unusual objects and other visual information that is not captured by the transcript. Do not judge captions or editing quality."""
