from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .domain import Candidate
from .job_context import get_title_language
from .llm import LLMConfig, OpenAICompatibleLLM


@dataclass(frozen=True)
class TitleJudgeConfig:
    base_url: str = "http://localhost:11434/v1"
    model: str = "nemotron-3.5-lightning:30b-a3b"
    api_key: str = ""
    timeout_seconds: float = 120.0

    @classmethod
    def from_env(cls) -> "TitleJudgeConfig":
        config = LLMConfig.from_env()
        return cls(
            base_url=config.base_url,
            model=config.model,
            api_key=config.api_key,
            timeout_seconds=config.timeout_seconds,
        )


class FinalTitleJudge:
    """Generate the final short-form title from the exact transcript interval being rendered."""

    def __init__(self, config: TitleJudgeConfig | None = None):
        self.config = config or TitleJudgeConfig.from_env()
        self.llm = OpenAICompatibleLLM(
            LLMConfig(
                base_url=self.config.base_url,
                model=self.config.model,
                api_key=self.config.api_key,
                timeout_seconds=self.config.timeout_seconds,
            )
        )

    def evaluate(self, candidate: Candidate) -> dict[str, str]:
        content = self.llm.chat(
            [
                {
                    "role": "system",
                    "content": "You create concise, accurate short-form video titles from a final transcript. Return JSON only.",
                },
                {"role": "user", "content": self._prompt(candidate, get_title_language())},
            ],
            temperature=0,
        )
        data = self._parse_json(content)
        return {
            "summary": str(data.get("summary", "")).strip(),
            "title": str(data.get("title", "")).strip(),
            "model": self.config.model,
        }

    @staticmethod
    def _parse_json(content: str) -> dict[str, Any]:
        text = content.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        value = json.loads(text)
        if not isinstance(value, dict):
            raise ValueError("Final title response must be a JSON object")
        return value

    @staticmethod
    def _prompt(candidate: Candidate, title_language: str) -> str:
        language_instruction = (
            "Write the summary and title in the original language of the transcript."
            if title_language == "source"
            else f"Write the summary and title in {title_language}. Translate/adapt them when necessary."
        )
        return f"""Create the final metadata for this short-form video clip.

Final clip duration: {candidate.duration:.1f}s
Final transcript / captions:
{candidate.segment.text}

The text above is the exact transcript interval that will be rendered as captions. Base the metadata only on this content. Do not invent facts, people, events or conclusions that are not supported by the transcript.

{language_instruction}

Return exactly one JSON object with these keys:
summary: one concise sentence describing the main idea or event of the clip.
title: one compelling short-form video title, ideally 5-12 words. Make it specific to the actual content, natural, curiosity-inducing when appropriate, and never generic labels such as "Breve demonstração", "Momento sem evento", "No event" or similar.
"""
