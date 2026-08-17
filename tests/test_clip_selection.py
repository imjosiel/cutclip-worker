import json
from types import SimpleNamespace

import pytest

import config
from artifact_schemas import TranscriptArtifact, TranscriptSegment, WordTimestamp
from clip_selection import _build_client, select_clip_candidates


def _make_transcript(duration=120.0):
    words_a = [WordTimestamp(word=f"W{i}", start=10.0 + i * 0.3, end=10.0 + i * 0.3 + 0.2) for i in range(10)]
    words_b = [WordTimestamp(word=f"W{i}", start=60.0 + i * 0.3, end=60.0 + i * 0.3 + 0.2) for i in range(10)]
    return TranscriptArtifact(
        source_video_path="/videos/x.mp4",
        duration_sec=duration,
        language="pt",
        segments=[
            TranscriptSegment(id=0, start=10.0, end=15.0, text="primeiro trecho interessante", words=words_a),
            TranscriptSegment(id=1, start=60.0, end=65.0, text="segundo trecho interessante", words=words_b),
        ],
    )


def _fake_client(clips):
    tool_use_block = SimpleNamespace(type="tool_use", input={"clips": clips})
    response = SimpleNamespace(content=[tool_use_block])
    client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kwargs: response))
    return client


def _fake_openai_compatible_client(clips):
    tool_call = SimpleNamespace(function=SimpleNamespace(arguments=json.dumps({"clips": clips})))
    message = SimpleNamespace(tool_calls=[tool_call])
    response = SimpleNamespace(choices=[SimpleNamespace(message=message)])
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: response)))
    return client


def test_select_clip_candidates_builds_real_titles_from_llm_output():
    clips = [
        {
            "start_sec": 10.0, "end_sec": 15.0,
            "title": "Como resolver o problema em 3 passos",
            "reason": "Gancho forte e fechamento claro.",
            "hook_strength": 0.9, "payoff_clarity": 0.85,
            "context_independence": 0.8, "substance_density": 0.7,
        },
        {
            "start_sec": 60.0, "end_sec": 65.0,
            "title": "A virada inesperada da história",
            "reason": "Reviravolta clara.",
            "hook_strength": 0.8, "payoff_clarity": 0.8,
            "context_independence": 0.75, "substance_density": 0.7,
        },
    ]
    pool = select_clip_candidates(_make_transcript(), target_cut_count=5, client=_fake_client(clips))

    assert len(pool.candidates) == 2
    titles = {c.title for c in pool.candidates}
    assert titles == {"Como resolver o problema em 3 passos", "A virada inesperada da história"}
    for c in pool.candidates:
        assert c.words, "cada candidato precisa ter palavras pra gerar legenda"


def test_select_clip_candidates_rejects_empty_transcript():
    empty = TranscriptArtifact(source_video_path="/x.mp4", duration_sec=10.0, language="pt", segments=[])
    with pytest.raises(ValueError):
        select_clip_candidates(empty, target_cut_count=5, client=_fake_client([]))


def test_select_clip_candidates_raises_when_llm_returns_nothing_usable():
    with pytest.raises(RuntimeError):
        select_clip_candidates(_make_transcript(), target_cut_count=5, client=_fake_client([]))


def test_select_clip_candidates_deduplicates_overlapping_windows():
    clips = [
        {
            "start_sec": 10.0, "end_sec": 15.0, "title": "Corte A", "reason": "r",
            "hook_strength": 0.9, "payoff_clarity": 0.9, "context_independence": 0.9, "substance_density": 0.9,
        },
        {
            "start_sec": 10.2, "end_sec": 15.2, "title": "Corte quase igual", "reason": "r",
            "hook_strength": 0.5, "payoff_clarity": 0.5, "context_independence": 0.5, "substance_density": 0.5,
        },
    ]
    pool = select_clip_candidates(_make_transcript(), target_cut_count=5, client=_fake_client(clips))
    assert len(pool.candidates) == 1
    assert pool.candidates[0].title == "Corte A"


def test_select_clip_candidates_works_with_openai_compatible_provider():
    """Cobre Groq, Ollama local e qualquer outro backend que fale a API de
    function-calling da OpenAI — não só a Anthropic."""
    clips = [
        {
            "start_sec": 10.0, "end_sec": 15.0,
            "title": "Corte via Groq/Ollama",
            "reason": "r",
            "hook_strength": 0.9, "payoff_clarity": 0.9,
            "context_independence": 0.9, "substance_density": 0.9,
        },
    ]
    pool = select_clip_candidates(
        _make_transcript(),
        target_cut_count=5,
        client=_fake_openai_compatible_client(clips),
        provider="openai_compatible",
    )

    assert len(pool.candidates) == 1
    assert pool.candidates[0].title == "Corte via Groq/Ollama"


def test_build_client_requires_anthropic_key(monkeypatch):
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "")
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        _build_client("anthropic")


def test_build_client_requires_base_url_for_openai_compatible(monkeypatch):
    monkeypatch.setattr(config, "LLM_BASE_URL", "")
    with pytest.raises(RuntimeError, match="LLM_BASE_URL"):
        _build_client("openai_compatible")


def test_build_client_rejects_unknown_provider():
    with pytest.raises(ValueError, match="LLM_PROVIDER"):
        _build_client("some_other_provider")
