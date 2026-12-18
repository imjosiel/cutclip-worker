import os
import sys

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import pytest


@pytest.fixture(autouse=True)
def _force_default_llm_provider(monkeypatch):
    """Isola os testes do `.env` local: sem isso, um dev com
    `LLM_PROVIDER=ollama` faz os testes que usam o provider padrão
    caírem em `_call_ollama_json_mode` (que espera `client.chat`),
    enquanto o fake dos testes só implementa `messages`. Também neutraliza
    LLM_TPM_LIMIT / LLM_TOKEN_DIVISOR (orçamento de fatiamento é caso de
    teste explícito, não default)."""
    import config

    monkeypatch.setattr(config, "LLM_PROVIDER", "anthropic")
    monkeypatch.setattr(config, "LLM_MODEL", "test-model")
    monkeypatch.setenv("LLM_TPM_LIMIT", "")
    monkeypatch.setenv("LLM_TOKEN_DIVISOR", "4")
