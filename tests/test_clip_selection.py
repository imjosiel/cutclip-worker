import json
from types import SimpleNamespace

import pytest

import config
from artifact_schemas import TranscriptArtifact, TranscriptSegment, WordTimestamp
from clip_selection import (
    DURATION_TARGET_IDEAL_SEC,
    _build_client,
    _build_user_prompt,
    _suggested_clip_range,
    select_clip_candidates,
)


@pytest.fixture(autouse=True)
def _relax_min_clip_duration(monkeypatch):
    """Os fixtures deste arquivo usam janelas de 5s por conveniência — não é
    o que este arquivo testa. O piso de produção (TARGET_CLIP_MIN_SEC) tem
    teste dedicado em test_select_clip_candidates_filters_out_short_clips."""
    monkeypatch.setattr(config, "TARGET_CLIP_MIN_SEC", 1.0)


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


def _fake_ollama_client(content):
    message = SimpleNamespace(content=content)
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
    pool = select_clip_candidates(_make_transcript(), client=_fake_client(clips))

    assert len(pool.candidates) == 2
    titles = {c.title for c in pool.candidates}
    assert titles == {"Como resolver o problema em 3 passos", "A virada inesperada da história"}
    for c in pool.candidates:
        assert c.words, "cada candidato precisa ter palavras pra gerar legenda"


def test_select_clip_candidates_rejects_empty_transcript():
    empty = TranscriptArtifact(source_video_path="/x.mp4", duration_sec=10.0, language="pt", segments=[])
    with pytest.raises(ValueError):
        select_clip_candidates(empty, client=_fake_client([]))


def test_select_clip_candidates_raises_when_llm_returns_nothing_usable():
    with pytest.raises(RuntimeError):
        select_clip_candidates(_make_transcript(), client=_fake_client([]))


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
    pool = select_clip_candidates(_make_transcript(), client=_fake_client(clips))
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
        client=_fake_openai_compatible_client(clips),
        provider="openai_compatible",
    )

    assert len(pool.candidates) == 1
    assert pool.candidates[0].title == "Corte via Groq/Ollama"


def test_select_clip_candidates_works_with_ollama_provider():
    """Ollama não recebe tool_choice forçado -- descarta a resposta em
    silêncio com Qwen2.5 em prompts grandes (visto em produção: completion_tokens
    > 0, mas tool_calls e content vazios). Lemos JSON puro do content."""
    clips = [
        {
            "start_sec": 10.0, "end_sec": 15.0,
            "title": "Corte via Ollama",
            "reason": "r",
            "hook_strength": 0.9, "payoff_clarity": 0.9,
            "context_independence": 0.9, "substance_density": 0.9,
        },
    ]
    content = json.dumps({"clips": clips})
    pool = select_clip_candidates(
        _make_transcript(),
        client=_fake_ollama_client(content),
        provider="ollama",
    )

    assert len(pool.candidates) == 1
    assert pool.candidates[0].title == "Corte via Ollama"


def test_select_clip_candidates_ollama_strips_markdown_fences():
    clips = [
        {
            "start_sec": 10.0, "end_sec": 15.0,
            "title": "Corte cercado por markdown",
            "reason": "r",
            "hook_strength": 0.9, "payoff_clarity": 0.9,
            "context_independence": 0.9, "substance_density": 0.9,
        },
    ]
    content = f"```json\n{json.dumps({'clips': clips})}\n```"
    pool = select_clip_candidates(
        _make_transcript(),
        client=_fake_ollama_client(content),
        provider="ollama",
    )

    assert len(pool.candidates) == 1


def test_select_clip_candidates_raises_when_ollama_returns_empty_content():
    with pytest.raises(RuntimeError):
        select_clip_candidates(_make_transcript(), client=_fake_ollama_client(""), provider="ollama")


def test_build_client_requires_anthropic_key(monkeypatch):
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "")
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        _build_client("anthropic")


def test_build_client_requires_base_url_for_openai_compatible(monkeypatch):
    monkeypatch.setattr(config, "LLM_BASE_URL", "")
    with pytest.raises(RuntimeError, match="LLM_BASE_URL"):
        _build_client("openai_compatible")


def test_build_client_requires_base_url_for_ollama(monkeypatch):
    monkeypatch.setattr(config, "LLM_BASE_URL", "")
    with pytest.raises(RuntimeError, match="LLM_BASE_URL"):
        _build_client("ollama")


def test_build_client_rejects_unknown_provider():
    with pytest.raises(ValueError, match="LLM_PROVIDER"):
        _build_client("some_other_provider")


def test_build_user_prompt_tells_the_model_the_target_duration(monkeypatch):
    """Bug real: um vídeo de 30min gerou 10 cortes com 4-7s de média porque o
    prompt nunca dizia ao modelo qual duração buscar — só o dedup/score de
    pós-processo levava isso em conta, tarde demais pra mudar o que o LLM
    propôs. O prompt precisa carregar essa instrução explicitamente."""
    monkeypatch.setattr(config, "TARGET_CLIP_MIN_SEC", 15.0)
    prompt = _build_user_prompt(_make_transcript())
    assert "15 segundos" in prompt
    assert f"{int(DURATION_TARGET_IDEAL_SEC)} segundos" in prompt


def test_build_user_prompt_gives_a_soft_reference_range_not_an_open_prompt():
    """Bug real: sem NENHUM número de referência, um modelo local pequeno
    (Qwen2.5:7b via Ollama) devolveu uma lista vazia de cortes pro mesmo
    vídeo de 30min que antes tinha proposto um corte válido — instrução
    totalmente aberta ("proponha quantos achar") confundiu o modelo em vez
    de liberá-lo. A faixa precisa aparecer no prompt como referência solta,
    não como meta obrigatória."""
    prompt = _build_user_prompt(_make_transcript(duration=1800.0))  # 30min
    low, high = _suggested_clip_range(1800.0)
    assert f"entre {low} e {high} cortes" in prompt
    assert "não é uma meta fixa" in prompt


def test_suggested_clip_range_scales_with_duration_and_respects_ceiling():
    assert _suggested_clip_range(180.0) == (1, 3)  # vídeo de 3min: faixa curta
    assert _suggested_clip_range(1800.0) == (5, 15)  # vídeo de 30min
    low, high = _suggested_clip_range(4 * 3600.0)  # vídeo de 4h: nunca estoura o teto
    assert high <= 20
    assert low <= high


def test_select_clip_candidates_filters_out_short_clips(monkeypatch):
    monkeypatch.setattr(config, "TARGET_CLIP_MIN_SEC", 15.0)
    clips = [
        {
            "start_sec": 10.0, "end_sec": 15.0,  # 5s — abaixo do piso, deve ser descartado
            "title": "Frase solta demais", "reason": "r",
            "hook_strength": 0.9, "payoff_clarity": 0.9,
            "context_independence": 0.9, "substance_density": 0.9,
        },
        {
            "start_sec": 30.0, "end_sec": 72.0,  # 42s — dentro do piso
            "title": "Corte com espaço pra desenvolver a ideia", "reason": "r",
            "hook_strength": 0.7, "payoff_clarity": 0.7,
            "context_independence": 0.7, "substance_density": 0.7,
        },
    ]
    transcript = _make_transcript(duration=120.0)
    pool = select_clip_candidates(transcript, client=_fake_client(clips))

    assert len(pool.candidates) == 1
    assert pool.candidates[0].title == "Corte com espaço pra desenvolver a ideia"
