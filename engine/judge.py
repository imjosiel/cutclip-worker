from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .domain import Candidate, CandidateJudgment
from .job_context import get_title_language
from .llm import LLMConfig, OpenAICompatibleLLM


@dataclass(frozen=True)
class JudgeConfig:
    base_url: str = "http://localhost:11434/v1"
    model: str = "nemotron-3.5-lightning:30b-a3b"
    api_key: str = ""
    timeout_seconds: float = 120.0

    @classmethod
    def from_env(cls) -> "JudgeConfig":
        config = LLMConfig.from_env()
        return cls(
            base_url=config.base_url,
            model=config.model,
            api_key=config.api_key,
            timeout_seconds=config.timeout_seconds,
        )


class CandidateSemanticJudge:
    """LLM-only semantic evaluation. It never decides crop, captions or rendering."""

    def __init__(self, config: JudgeConfig | None = None):
        self.config = config or JudgeConfig.from_env()
        self.llm = OpenAICompatibleLLM(
            LLMConfig(
                base_url=self.config.base_url,
                model=self.config.model,
                api_key=self.config.api_key,
                timeout_seconds=self.config.timeout_seconds,
            )
        )

    def evaluate(self, candidate: Candidate, before: str = "", after: str = "") -> CandidateJudgment:
        prompt = self._prompt(candidate, before, after, get_title_language())
        content = self.llm.chat(
            [
                {
                    "role": "system",
                    "content": "You judge whether spoken video segments work as standalone short clips. Return JSON only.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0,
        )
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
    def _prompt(candidate: Candidate, before: str, after: str, title_language: str) -> str:
        language_instruction = (
            "Generate suggested_title in the original language of the transcript."
            if title_language == "source"
            else f"Generate suggested_title in {title_language}. Translate/adapt the title when necessary, even if the transcript is in another language."
        )
        return f"""Evaluate this candidate as a short-form video clip.

Candidate ({candidate.duration:.1f}s):
{candidate.segment.text}

Previous context:
{before or '[none]'}

Following context:
{after or '[none]'}

Title language requirement: {title_language}
{language_instruction}
The suggested title must be written in that language. Do not return an English title merely because the transcript or model response is in English.

Score each from 0 to 1 and return exactly these JSON keys:
is_clip_worthy, hook, context_independence, coherence, substance, payoff, confidence, needs_more_context_before, needs_more_context_after, suggested_title, reason.
Do not discuss editing, camera crops, subtitles, colors or effects. Judge the content and narrative only."""
