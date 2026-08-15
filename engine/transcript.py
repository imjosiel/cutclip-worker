from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .domain import Word


def words_from_payload(payload: Any) -> list[Word]:
    """Accept common Whisper artifact shapes and normalize them to the engine domain."""
    if isinstance(payload, dict):
        if isinstance(payload.get("words"), list):
            payload = payload["words"]
        elif isinstance(payload.get("segments"), list):
            flattened: list[dict[str, Any]] = []
            for segment in payload["segments"]:
                flattened.extend(segment.get("words", []))
            payload = flattened

    if not isinstance(payload, list):
        raise ValueError("Transcript artifact must contain a word list or segments with words")

    words: list[Word] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        text = str(item.get("word", item.get("text", ""))).strip()
        if not text:
            continue
        start = item.get("start")
        end = item.get("end")
        if start is None or end is None:
            continue
        words.append(
            Word(
                text=text,
                start=float(start),
                end=float(end),
                confidence=float(item.get("confidence", item.get("probability", 1.0))),
            )
        )
    return words


def load_words(path: Path) -> list[Word]:
    return words_from_payload(json.loads(path.read_text(encoding="utf-8")))


def serialize_words(words: list[Word]) -> list[dict[str, Any]]:
    return [
        {"text": w.text, "start": w.start, "end": w.end, "confidence": w.confidence}
        for w in words
    ]
