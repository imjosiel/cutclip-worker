from __future__ import annotations

from contextvars import ContextVar, Token


_title_language: ContextVar[str] = ContextVar("cutclip_title_language", default="source")


def set_title_language(language: str) -> Token[str]:
    return _title_language.set(language or "source")


def reset_title_language(token: Token[str]) -> None:
    _title_language.reset(token)


def get_title_language() -> str:
    return _title_language.get()
