from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass
from typing import Any

from .domain import Candidate, CandidateJudgment


@dataclass(frozen=True)
class JudgeConfig:
    base_url: str = "http://localhost:11434/v1"
    model: str = "qwen2.5:7b-instruct"
    timeout_seconds: float = 120.0


class CandidateSemanticJudge:
    """LLM-only semantic evaluation. It never decides crop, captions or rendering."""

    def __init__(self, config: JudgeConfig | None = None):
        self.config = config or JudgeConfig(
            base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
            model=os.getenv("LLM_MODEL", "qwen2.5:7b-instruct"),
            timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", "120")),
        )

    def evaluate(self, candidate: Candidate, before: str = "", after: str = "") -> CandidateJudgment:
        prompt = self._prompt(candidate, before, after)
        payload = {
            "model": self.config.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": "You judge whether spoken video segments work as standalone short clips. Return JSON only."},
                {"role": "user", "content": prompt},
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
        content = result["choices"][0]["message"]["content"]
        data = self._parse_json(content)
        return CandidateJudgment(
            candidate_id=candidate.candidate_id,
            clip_worthy=bool(data.get("is_clip_worthy", False)),
            hook=float(data.get("hook", 0)),
            context_independence=float(data.get("context_independence", 0)),
            coherence=float(data.get("coherence", 0)),
            substance=float(data.get("substance", 0)),
            payoff=float(data.get("payoff", 0)),
            confidence=float(data.get("confidence", 0)),
            needs_before=bool(data.get("needs_more_context_before", False)),
            needs_after=bool(data.get("needs_more_context_after", False)),
            reason=str(data.get("reason", "")),
            title=str(data.get("suggested_title", "")),
            model=self.config.model,
            raw=data,
        )

    @staticmethod
    def _parse_json(content: str) -> dict[str, Any]:
        text = content.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("LLM judge response must be a JSON object")
        return data

    @staticmethod
    def _prompt(candidate: Candidate, before: str, after: str) -> str:
        return f"""Evaluate this candidate as a short-form video clip.

Candidate ({candidate.duration:.1f}s):
{candidate.segment.text}

Previous context:
{before or '[none]'}

Following context:
{after or '[none]'}

Score each from 0 to 1 and return exactly these JSON keys:
is_clip_worthy, hook, context_independence, coherence, substance, payoff, confidence, needs_more_context_before, needs_more_context_after, suggested_title, reason.
Do not discuss editing, camera crops, subtitles, colors or effects. Judge the content and narrative only."""
