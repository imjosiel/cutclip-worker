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
    """Create editorial metadata from the exact transcript interval that will be rendered."""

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
        language = get_title_language()
        summary = self._summarize(candidate, language)
        title = self._generate_title(candidate, summary, language)
        return {"summary": summary, "title": title, "model": self.config.model}

    def _summarize(self, candidate: Candidate, language: str) -> str:
        language_instruction = self._language_instruction(language)
        content = self.llm.chat(
            [
                {
                    "role": "system",
                    "content": "You are a semantic analyst. Understand the meaning of the spoken clip before anything is titled. Return only the requested summary, with no title, no preamble and no generic description of the fact that someone is speaking.",
                },
                {
                    "role": "user",
                    "content": f"""Analyze the exact transcript that will be used as captions for a short-form video.

TRANSCRIPT:
{candidate.segment.text}

{language_instruction}

Write ONE sentence that states the central idea, claim, revelation, lesson, argument, story beat or question contained in the clip. Preserve the actual meaning and important entities. Do not merely paraphrase the first sentence. Do not say that the speaker is talking, presenting, explaining, discussing or making a statement. Do not invent information.

Return only the summary sentence.""",
                },
            ],
            temperature=0.15,
        ).strip()
        return summary.strip('"').strip()

    def _generate_title(self, candidate: Candidate, summary: str, language: str) -> str:
        language_instruction = self._language_instruction(language)
        content = self.llm.chat(
            [
                {
                    "role": "system",
                    "content": "You are an experienced short-form video editor. Turn the semantic meaning of a clip into a compelling editorial title. Return only the title. Never describe the format of the video or the act of speaking.",
                },
                {
                    "role": "user",
                    "content": f"""Create a title for this short-form video clip.

SEMANTIC SUMMARY:
{summary}

SOURCE TRANSCRIPT:
{candidate.segment.text}

{language_instruction}

The title must communicate the CENTRAL IDEA of the clip, not its format, delivery or existence.

Good title behavior:
- identify the actual subject or claim
- capture the most interesting insight, conflict, lesson, revelation or question
- be specific enough that two different clips would normally get different titles
- use natural editorial language suitable for YouTube Shorts, Reels or TikTok
- usually 5-12 words
- use a question when the clip naturally answers an important question
- do not simply copy a sentence from the transcript

Forbidden title behavior:
- "frase rápida apresentada"
- "breve demonstração"
- "momento sem evento"
- "um momento importante"
- "uma mensagem importante"
- "uma reflexão"
- "o que foi dito"
- "o que aconteceu"
- "uma explicação"
- "o pastor fala sobre..."
- descriptions of the speaker's act of talking
- generic labels that could describe any clip

Return ONLY the final title, without quotes, punctuation around it, explanation or alternatives.""",
                },
            ],
            temperature=0.65,
        ).strip()
        return title.strip('"').strip()

    @staticmethod
    def _language_instruction(language: str) -> str:
        if language == "source":
            return "Write in the original language of the transcript."
        return f"Write in {language}. Translate/adapt the meaning when necessary."

    @staticmethod
    def _parse_json(content: str) -> dict[str, Any]:
        text = content.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        value = json.loads(text)
        if not isinstance(value, dict):
            raise ValueError("Expected a JSON object")
        return value
