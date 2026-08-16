from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass
from typing import Any

from .domain import Candidate
from .job_context import get_title_language


@dataclass(frozen=True)
class MomentJudgeConfig:
    base_url: str
    model: str
    timeout_seconds: float = 120.0

    @classmethod
    def from_env(cls) -> "MomentJudgeConfig | None":
        base_url = os.getenv("MOMENT_LLM_BASE_URL", os.getenv("VISION_LLM_BASE_URL", "")).strip()
        model = os.getenv("MOMENT_LLM_MODEL", os.getenv("VISION_LLM_MODEL", "")).strip()
        if not base_url or not model:
            return None
        return cls(base_url, model, float(os.getenv("MOMENT_LLM_TIMEOUT_SECONDS", "120")))


class MomentJudge:
    """Multimodal semantic judge: transcript + temporal media evidence + visual reasoning."""

    def __init__(self, config: MomentJudgeConfig):
        self.config = config

    def evaluate(
        self,
        candidate: Candidate,
        *,
        before: str = "",
        after: str = "",
        visual: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        visual = visual or {}
        features = candidate.features
        evidence = {
            "visual_event_score": features.get("visual_event_score", 0.0),
            "event_intensity": features.get("event_intensity", 0.0),
            "narrative_relevance": features.get("narrative_relevance", 0.0),
            "temporal_payoff": features.get("temporal_payoff", 0.0),
            "audio_energy_peak": features.get("audio_energy_peak", 0.0),
            "audio_energy_mean": features.get("audio_energy_mean", 0.0),
            "visual_motion_peak": features.get("visual_motion_peak", 0.0),
            "visual_change_peak": features.get("visual_change_peak", 0.0),
            "audio_event_score": features.get("audio_event_score", 0.0),
        }
        prompt = self._prompt(candidate, before, after, evidence, visual, get_title_language())
        payload = {"model": self.config.model, "temperature": 0, "messages": [
            {"role": "system", "content": "You are a short-form video moment judge. Return JSON only."},
            {"role": "user", "content": prompt},
        ]}
        request = urllib.request.Request(
            self.config.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.config.timeout_seconds) as response:
            result = json.loads(response.read().decode("utf-8"))
        data = self._parse_json(result["choices"][0]["message"]["content"])
        return self._normalize(data)

    @staticmethod
    def _normalize(data: dict[str, Any]) -> dict[str, Any]:
        bounded = lambda x: max(0.0, min(1.0, float(x))) if isinstance(x, (int, float)) else 0.0
        return {
            "clip_worthy": bool(data.get("clip_worthy", False)),
            "moment_type": str(data.get("moment_type", "other")),
            "hook": bounded(data.get("hook", 0)),
            "context_independence": bounded(data.get("context_independence", 0)),
            "coherence": bounded(data.get("coherence", 0)),
            "substance": bounded(data.get("substance", 0)),
            "payoff": bounded(data.get("payoff", 0)),
            "emotional_intensity": bounded(data.get("emotional_intensity", 0)),
            "confidence": bounded(data.get("confidence", 0)),
            "reason": str(data.get("reason", "")),
            "suggested_title": str(data.get("suggested_title", "")),
            "recommended_start_offset": float(data.get("recommended_start_offset", 0) or 0),
            "recommended_end_offset": float(data.get("recommended_end_offset", 0) or 0),
            "model": str(data.get("model", "")),
        }

    @staticmethod
    def _parse_json(content: str) -> dict[str, Any]:
        text = content.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        value = json.loads(text)
        if not isinstance(value, dict):
            raise ValueError("Moment judge response must be a JSON object")
        return value

    @staticmethod
    def _prompt(candidate: Candidate, before: str, after: str, evidence: dict[str, float], visual: dict[str, Any], title_language: str) -> str:
        language_instruction = (
            "Generate suggested_title in the original language of the transcript."
            if title_language == "source"
            else f"Generate suggested_title in {title_language}. Translate/adapt the title when necessary, even if the transcript is in another language."
        )
        return f"""Judge this candidate as an editor selecting short-form clips.\n\nCandidate duration: {candidate.duration:.1f}s\nTranscript: {candidate.segment.text}\nPrevious context: {before}\nFollowing context: {after}\nTemporal/media evidence: {json.dumps(evidence, ensure_ascii=False)}\nVisual interpretation: {json.dumps(visual, ensure_ascii=False)}\n\nTitle language requirement: {title_language}\n{language_instruction}\nThe suggested title must be written in that language. Do not return an English title merely because the transcript or model response is in English.\n\nDecide whether this is a genuinely compelling moment, not merely whether something changed. Use all evidence together. A strong moment may be speech-led, visual-led, audio-led, or multimodal. Do not invent events that are not supported. Prefer moments with a clear setup/payoff, emotional reaction, surprising outcome, useful insight, joke, reveal, confrontation, gameplay outcome, accident, or other concrete event.\n\nReturn exactly one JSON object with: clip_worthy (boolean), moment_type (speech_insight|story|joke|reaction|gameplay_outcome|accident|reveal|confrontation|physical_action|audio_event|visual_event|other), hook (0-1), context_independence (0-1), coherence (0-1), substance (0-1), payoff (0-1), emotional_intensity (0-1), confidence (0-1), reason (string), suggested_title (string), recommended_start_offset (number of seconds relative to candidate start), recommended_end_offset (number of seconds relative to candidate end). Keep offsets small and only change them when the evidence clearly indicates a better boundary."""
