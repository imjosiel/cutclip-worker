import dataclasses
import json
from types import SimpleNamespace

import pytest

import config
from artifact_schemas import TranscriptArtifact, TranscriptSegment, WordTimestamp
from clip_selection import (
    DURATION_PRESETS,
    END_SAFETY_PADDING_SEC,
    _build_client,
    _build_user_prompt,
    _suggested_clip_range,
    select_clip_candidates,
)
from schemas import ClipDurationPreset


@pytest.fixture(autouse=True)
def _relax_min_clip_duration(monkeypatch):
    """Os fixtures deste arquivo usam janelas de 5s por conveniência — não é
    o que este arquivo testa. O piso de produção (DURATION_PRESETS[...].min_sec)
    tem teste dedicado em test_select_clip_candidates_filters_out_short_clips."""
    monkeypatch.setitem(
        DURATION_PRESETS,
        ClipDurationPreset.MEDIUM,
        dataclasses.replace(DURATION_PRESETS[ClipDurationPreset.MEDIUM], min_sec=1.0),
    )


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


def _transcript_with_pause(word_specs, duration=120.0):
    """word_specs: lista de (start, end) -- monta um único segmento com essas
    palavras, pra testar o snap de pausa com timings sob controle direto."""
    words = [WordTimestamp(word=f"W{i}", start=s, end=e) for i, (s, e) in enumerate(word_specs)]
    return TranscriptArtifact(
        source_video_path="/videos/pause.mp4",
        duration_sec=duration,
        language="pt",
        segments=[TranscriptSegment(id=0, start=word_specs[0][0], end=word_specs[-1][1], text="fala corrida", words=words)],
    )


def _transcript_with_sentences(seg_specs, duration=600.0, word_dur=0.4):
    """seg_specs: lista de (start, end, texto) -- a pontuação final do texto
    é o que marca (ou não) um fim de frase pro snap semântico.

    Preenche cada segmento com palavras curtas de verdade (word_dur), em vez
    de uma única "palavra" cobrindo o intervalo inteiro: uma palavra de 30s
    distorceria a extensão-até-o-fim-da-palavra e mascararia o que estes
    testes querem medir."""
    segments = []
    for i, (s, e, text) in enumerate(seg_specs):
        words = []
        t = s
        w = 0
        while t < e - 1e-9:
            words.append(WordTimestamp(word=f"S{i}W{w}", start=t, end=min(t + word_dur, e)))
            t += word_dur
            w += 1
        segments.append(TranscriptSegment(id=i, start=s, end=e, text=text, words=words))
    return TranscriptArtifact(
        source_video_path="/videos/sentences.mp4",
        duration_sec=duration,
        language="pt",
        segments=segments,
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


def test_select_clip_candidates_extends_end_to_avoid_cutting_off_the_last_word():
    """Bug real: o corte terminava exatamente no end_sec proposto pelo
    modelo, mesmo quando isso caía no meio da última palavra incluída na
    legenda (_collect_words_in_range só olha o INÍCIO da palavra) -- o
    render cortava o áudio/vídeo no meio da pronúncia (ex: "origami" virava
    "origa...")."""
    clips = [
        {
            # Última palavra do fixture vai de 12.7s a 12.9s -- end_sec cai
            # bem no meio dela.
            "start_sec": 10.0, "end_sec": 12.8,
            "title": "Corte", "reason": "r",
            "hook_strength": 0.9, "payoff_clarity": 0.9,
            "context_independence": 0.9, "substance_density": 0.9,
        },
    ]
    pool = select_clip_candidates(_make_transcript(), client=_fake_client(clips))

    assert len(pool.candidates) == 1
    # + a margem de segurança de fim (END_SAFETY_PADDING_SEC) por cima do
    # fim exato da palavra -- ver test_..._respects_video_duration_and_preset_max
    # pra cobertura de quando essa margem precisa ser cortada.
    assert pool.candidates[0].end_sec == pytest.approx(12.9 + END_SAFETY_PADDING_SEC)


def test_select_clip_candidates_word_extension_never_exceeds_video_duration():
    """A última palavra pode, por imprecisão de transcrição, terminar
    depois do fim reportado do vídeo -- a extensão não pode pedir pro
    ffmpeg cortar além do que existe."""
    clips = [
        {
            "start_sec": 10.0, "end_sec": 12.8,
            "title": "Corte", "reason": "r",
            "hook_strength": 0.9, "payoff_clarity": 0.9,
            "context_independence": 0.9, "substance_density": 0.9,
        },
    ]
    # Duração do vídeo (12.85s) menor que o fim real da última palavra (12.9s).
    pool = select_clip_candidates(_make_transcript(duration=12.85), client=_fake_client(clips))

    assert len(pool.candidates) == 1
    assert pool.candidates[0].end_sec == pytest.approx(12.85)


def test_select_clip_candidates_snaps_end_to_a_better_nearby_pause():
    """Bug real (fala corrida, sem pontuação de fechamento por perto): o
    corte terminava bem em cima da última palavra proposta, numa pausa
    medíocre, quando uma pausa bem melhor existia poucos segundos à frente.
    Vídeo de teste real: pausa de 0.34s no end_sec proposto vs. 0.74s a
    +3.6s -- o corte devia esticar até lá."""
    transcript = _transcript_with_pause([
        (10.0, 10.3),  # A
        (10.5, 10.8),  # B -- pausa de 0.2s antes (pequena, ignorada)
        (10.9, 11.2),  # C -- pausa de 0.1s antes (pequena)
        (14.0, 14.3),  # D -- pausa de 2.8s antes de D (a boa, logo depois de C)
        (14.3, 14.6),  # E
    ])
    clips = [
        {
            "start_sec": 10.0, "end_sec": 10.7,  # cai no meio de B (10.5-10.8)
            "title": "Corte", "reason": "r",
            "hook_strength": 0.9, "payoff_clarity": 0.9,
            "context_independence": 0.9, "substance_density": 0.9,
        },
    ]
    pool = select_clip_candidates(transcript, client=_fake_client(clips))

    assert len(pool.candidates) == 1
    cand = pool.candidates[0]
    # Sem o snap, a extensão de palavra pararia em 10.8 (fim de B). Com o
    # snap, estica até 11.2 (fim de C, bem antes da pausa de 2.8s) + a
    # margem de segurança de fim por cima disso.
    assert cand.end_sec == pytest.approx(11.2 + END_SAFETY_PADDING_SEC)
    assert {w.word for w in cand.words} == {"W0", "W1", "W2"}  # A, B, C -- D ficou de fora


def test_select_clip_candidates_pause_snap_never_shrinks_the_end():
    """O snap só olha pra FRENTE do end_sec já estendido -- encolher
    cortaria uma palavra que a legenda já ia mostrar."""
    transcript = _transcript_with_pause([
        (10.0, 10.3),  # A -- pausa enorme logo depois (não deve encolher até aqui)
        (15.0, 15.3),  # B
        (15.5, 15.8),  # C -- fim do corte cai aqui
    ])
    clips = [
        {
            "start_sec": 10.0, "end_sec": 15.6,  # cai no meio de C (15.5-15.8)
            "title": "Corte", "reason": "r",
            "hook_strength": 0.9, "payoff_clarity": 0.9,
            "context_independence": 0.9, "substance_density": 0.9,
        },
    ]
    pool = select_clip_candidates(transcript, client=_fake_client(clips))

    assert len(pool.candidates) == 1
    # Extensão de palavra leva a 15.8 (fim de C) + a margem de segurança de
    # fim; não deve encolher pra perto de A só porque a pausa entre A e B é
    # enorme.
    assert pool.candidates[0].end_sec == pytest.approx(15.8 + END_SAFETY_PADDING_SEC)


def test_select_clip_candidates_pause_snap_respects_preset_max_duration(monkeypatch):
    """O snap não pode empurrar o corte pra fora do teto da predefinição --
    nesse caso, deve manter a extensão de palavra e descartar a pausa
    melhor por estourar o limite."""
    monkeypatch.setitem(
        DURATION_PRESETS,
        ClipDurationPreset.MEDIUM,
        dataclasses.replace(DURATION_PRESETS[ClipDurationPreset.MEDIUM], min_sec=0.5, max_sec=5.0),
    )
    transcript = _transcript_with_pause([
        (10.0, 10.3),   # A
        (10.5, 10.8),   # B -- corte proposto cai aqui
        (14.8, 15.1),   # C -- dentro da janela de 5s, mas esticar até aqui estoura o teto de 5s de duração
        (18.0, 18.3),   # D -- pausa de 2.9s antes (é o que tornaria o fim de C atraente)
    ])
    clips = [
        {
            "start_sec": 10.0, "end_sec": 10.6,  # meio de B
            "title": "Corte", "reason": "r",
            "hook_strength": 0.9, "payoff_clarity": 0.9,
            "context_independence": 0.9, "substance_density": 0.9,
        },
    ]

    pool = select_clip_candidates(transcript, client=_fake_client(clips))

    assert len(pool.candidates) == 1
    # Extensão de palavra (10.8), não o snap -- + a margem de segurança de
    # fim, que ainda cabe dentro do teto de 5s.
    assert pool.candidates[0].end_sec == pytest.approx(10.8 + END_SAFETY_PADDING_SEC)


def test_select_clip_candidates_end_padding_never_un_rejects_an_overlong_clip(monkeypatch):
    """Bug real pego nesta mesma rodada: a margem de segurança de fim
    estava sendo calculada como min(fim + margem, start + teto), o que
    ENCOLHIA um candidato que já estourava o teto pra caber artificialmente
    dentro dele, fazendo-o passar no filtro de duração em vez de ser
    descartado. A margem só pode ADICIONAR alguns décimos de segundo --
    nunca vira um mecanismo de aceitar um corte que já era grande demais."""
    monkeypatch.setitem(
        DURATION_PRESETS,
        ClipDurationPreset.SHORT,
        dataclasses.replace(DURATION_PRESETS[ClipDurationPreset.SHORT], max_sec=30.0),
    )
    clips = [
        {
            "start_sec": 10.0, "end_sec": 55.0,  # 45s -- bem além do teto de 30s do SHORT
            "title": "Corte longo demais pro SHORT", "reason": "r",
            "hook_strength": 0.9, "payoff_clarity": 0.9,
            "context_independence": 0.9, "substance_density": 0.9,
        },
    ]
    with pytest.raises(RuntimeError):
        select_clip_candidates(
            _make_transcript(duration=120.0), client=_fake_client(clips), duration_preset=ClipDurationPreset.SHORT,
        )


def _clip(start_sec, end_sec, title="Corte"):
    return {
        "start_sec": start_sec, "end_sec": end_sec, "title": title, "reason": "r",
        "hook_strength": 0.9, "payoff_clarity": 0.9,
        "context_independence": 0.9, "substance_density": 0.9,
    }


def test_select_clip_candidates_extends_past_preset_max_to_finish_the_sentence(monkeypatch):
    """Bug real reportado pelo usuário: um corte terminou em "...um cristão
    autêntico, que tem falha sim, porque todo mundo tem," -- truncado no meio
    do raciocínio. Tinha 36.8s num teto de 60s (sobravam 23s!), mas a frase
    só fechava aos 62.9s: 2.9s além do teto. O limite numérico estava
    ganhando do sentido. Concluir a ideia tem que valer o estouro."""
    monkeypatch.setitem(
        DURATION_PRESETS,
        ClipDurationPreset.MEDIUM,
        dataclasses.replace(DURATION_PRESETS[ClipDurationPreset.MEDIUM], min_sec=1.0, max_sec=60.0),
    )
    transcript = _transcript_with_sentences([
        (0.0, 36.0, "o argumento vem vindo,"),
        (36.0, 40.0, "que tem falha sim,"),
        (40.0, 62.9, "porque todo mundo tem, ninguém está dizendo o contrário."),
        (63.5, 70.0, "Assunto totalmente novo aqui."),
    ])

    pool = select_clip_candidates(transcript, client=_fake_client([_clip(0.0, 38.0)]))

    assert len(pool.candidates) == 1
    # Estica até 62.9 (fim da frase) mesmo passando dos 60s do preset,
    # + a margem de segurança de fim.
    assert pool.candidates[0].end_sec == pytest.approx(62.9 + END_SAFETY_PADDING_SEC)


def test_select_clip_candidates_sentence_snap_stops_at_the_first_conclusion(monkeypatch):
    """Pega o PRIMEIRO fim de frase, não o mais distante -- ir além começaria
    a emendar o assunto seguinte no corte."""
    monkeypatch.setitem(
        DURATION_PRESETS,
        ClipDurationPreset.MEDIUM,
        dataclasses.replace(DURATION_PRESETS[ClipDurationPreset.MEDIUM], min_sec=1.0, max_sec=60.0),
    )
    transcript = _transcript_with_sentences([
        (0.0, 20.0, "começo do raciocínio,"),
        (20.0, 25.0, "e ele fecha aqui."),
        (25.0, 40.0, "Já é outro assunto, que também fecha."),
    ])

    pool = select_clip_candidates(transcript, client=_fake_client([_clip(0.0, 21.0)]))

    assert pool.candidates[0].end_sec == pytest.approx(25.0 + END_SAFETY_PADDING_SEC)


def test_select_clip_candidates_sentence_snap_respects_the_overflow_ceiling(monkeypatch):
    """A folga pra concluir a frase é limitada -- um fim de frase longe
    demais não justifica dobrar o tamanho do corte."""
    monkeypatch.setitem(
        DURATION_PRESETS,
        ClipDurationPreset.MEDIUM,
        dataclasses.replace(DURATION_PRESETS[ClipDurationPreset.MEDIUM], min_sec=1.0, max_sec=30.0),
    )
    # Teto com folga = 30 * 1.25 = 37.5s. A frase só fecha aos 50s.
    transcript = _transcript_with_sentences([
        (0.0, 20.0, "raciocínio começando,"),
        (20.0, 50.0, "e que só vai fechar bem longe daqui."),
    ])

    pool = select_clip_candidates(transcript, client=_fake_client([_clip(0.0, 21.0)]))

    # Não estica até 50s: fica no fim da palavra + margem, dentro do teto.
    assert pool.candidates[0].end_sec < 37.5


def test_select_clip_candidates_falls_back_to_pause_when_no_sentence_end_is_reachable(monkeypatch):
    """Fala 100% corrida sem pontuação de fechamento por perto -- aí a
    respiração volta a ser o melhor limite disponível."""
    monkeypatch.setitem(
        DURATION_PRESETS,
        ClipDurationPreset.MEDIUM,
        dataclasses.replace(DURATION_PRESETS[ClipDurationPreset.MEDIUM], min_sec=1.0, max_sec=60.0),
    )
    transcript = _transcript_with_pause([
        (10.0, 10.3),
        (10.5, 10.8),
        (10.9, 11.2),
        (14.0, 14.3),  # pausa de 2.8s antes -- o snap de respiração
    ])

    pool = select_clip_candidates(transcript, client=_fake_client([_clip(10.0, 10.7)]))

    assert pool.candidates[0].end_sec == pytest.approx(11.2 + END_SAFETY_PADDING_SEC)


def test_build_user_prompt_tells_the_model_to_end_on_a_complete_thought():
    prompt = _build_user_prompt(_make_transcript())
    assert "no meio de uma frase" in prompt
    assert "end_sec" in prompt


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


def test_select_clip_candidates_skips_incomplete_llm_candidates():
    clips = [
        {
            "start_sec": 10.0, "end_sec": 15.0,
            "reason": "candidato incompleto",
            "hook_strength": 0.9, "payoff_clarity": 0.9,
            "context_independence": 0.9, "substance_density": 0.9,
        },
        {
            "start_sec": 60.0, "end_sec": 65.0,
            "title": "Candidato válido", "reason": "r",
            "hook_strength": 0.9, "payoff_clarity": 0.9,
            "context_independence": 0.9, "substance_density": 0.9,
        },
    ]

    pool = select_clip_candidates(_make_transcript(), client=_fake_client(clips))

    assert len(pool.candidates) == 1
    assert pool.candidates[0].title == "Candidato válido"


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


def test_build_user_prompt_tells_the_model_the_target_duration():
    """Bug real: um vídeo de 30min gerou 10 cortes com 4-7s de média porque o
    prompt nunca dizia ao modelo qual duração buscar — só o dedup/score de
    pós-processo levava isso em conta, tarde demais pra mudar o que o LLM
    propôs. O prompt precisa carregar essa instrução explicitamente."""
    medium = DURATION_PRESETS[ClipDurationPreset.MEDIUM]
    prompt = _build_user_prompt(_make_transcript())  # predefinição default = MEDIUM
    assert f"{int(medium.min_sec)} e {int(medium.max_sec)} segundos" in prompt
    assert f"{int(medium.ideal_sec)} segundos" in prompt


def test_build_user_prompt_carries_the_editorial_focus():
    prompt = _build_user_prompt(_make_transcript())
    assert config.EDITORIAL_FOCUS in prompt
    assert "priorize trechos que aprofundem esse tema" in prompt
    assert "oferta, projeto de vida" not in prompt  # não é mais fixo em código


def test_build_user_prompt_accepts_custom_or_empty_editorial_focus():
    custom = "ciência, experimentos e descobertas surpreendentes"
    prompt = _build_user_prompt(_make_transcript(), editorial_focus=custom)
    assert custom in prompt
    assert "FOCO EDITORIAL DESTE PROJETO" in prompt
    assert config.EDITORIAL_FOCUS not in prompt

    neutral = _build_user_prompt(_make_transcript(), editorial_focus="")
    assert "FOCO EDITORIAL DESTE PROJETO" not in neutral
    assert config.EDITORIAL_FOCUS not in neutral


def test_build_user_prompt_uses_the_chosen_duration_preset():
    """A predefinição escolhida pelo usuário no formulário tem que mudar de
    verdade a instrução mandada pro modelo, não só o pós-filtro."""
    short = DURATION_PRESETS[ClipDurationPreset.SHORT]
    prompt = _build_user_prompt(_make_transcript(), ClipDurationPreset.SHORT)
    assert f"{int(short.min_sec)} e {int(short.max_sec)} segundos" in prompt
    assert f"{int(short.ideal_sec)} segundos" in prompt


def test_build_user_prompt_gives_a_soft_reference_range_not_an_open_prompt():
    """Bug real: sem NENHUM número de referência, um modelo local pequeno
    (Qwen2.5:7b via Ollama) devolveu uma lista vazia de cortes pro mesmo
    vídeo de 30min que antes tinha proposto um corte válido — instrução
    totalmente aberta ("proponha quantos achar") confundiu o modelo em vez
    de liberá-lo. A faixa precisa aparecer no prompt como referência solta,
    não como meta obrigatória."""
    prompt = _build_user_prompt(_make_transcript(duration=1800.0))  # 30min, predefinição default = MEDIUM
    low, high = _suggested_clip_range(1800.0, DURATION_PRESETS[ClipDurationPreset.MEDIUM].ideal_sec)
    assert f"entre {low} e {high} cortes" in prompt
    assert "não é uma meta fixa" in prompt


def test_suggested_clip_range_scales_with_duration_and_respects_ceiling():
    assert _suggested_clip_range(180.0) == (1, 3)  # vídeo de 3min: faixa curta
    assert _suggested_clip_range(1800.0) == (5, 15)  # vídeo de 30min
    low, high = _suggested_clip_range(4 * 3600.0)  # vídeo de 4h: nunca estoura o teto
    assert high <= 20
    assert low <= high


def test_suggested_clip_range_scales_inversely_with_preset_duration():
    """Mesmo vídeo, cortes maiores (EXTENDED) sustentam MENOS unidades que
    cortes menores (SHORT) -- é o mesmo conteúdo bom, só fatiado diferente."""
    short = DURATION_PRESETS[ClipDurationPreset.SHORT]
    extended = DURATION_PRESETS[ClipDurationPreset.EXTENDED]

    short_low, short_high = _suggested_clip_range(1800.0, short.ideal_sec)
    extended_low, extended_high = _suggested_clip_range(1800.0, extended.ideal_sec)

    assert short_low > extended_low
    assert short_high > extended_high


def test_select_clip_candidates_uses_the_chosen_preset_bounds():
    """Um corte de 45s passa em MEDIUM (30-60s) mas é descartado em SHORT
    (5-30s) -- a predefinição tem que mudar o filtro de verdade, não só o
    texto do prompt."""
    clips = [
        {
            "start_sec": 10.0, "end_sec": 55.0,  # 45s
            "title": "Corte médio", "reason": "r",
            "hook_strength": 0.9, "payoff_clarity": 0.9,
            "context_independence": 0.9, "substance_density": 0.9,
        },
    ]
    transcript = _make_transcript(duration=120.0)

    pool = select_clip_candidates(transcript, client=_fake_client(clips), duration_preset=ClipDurationPreset.MEDIUM)
    assert len(pool.candidates) == 1

    with pytest.raises(RuntimeError):
        select_clip_candidates(transcript, client=_fake_client(clips), duration_preset=ClipDurationPreset.SHORT)


def test_select_clip_candidates_caches_separately_per_preset(tmp_path):
    """Rodar o mesmo vídeo com duas predefinições não pode devolver os
    cortes de uma pra outra -- cada uma pede sua própria seleção ao modelo
    e guarda em cache separado."""
    transcript = _make_transcript(duration=120.0)

    medium_clips = [{
        "start_sec": 10.0, "end_sec": 55.0, "title": "Corte medium", "reason": "r",
        "hook_strength": 0.9, "payoff_clarity": 0.9, "context_independence": 0.9, "substance_density": 0.9,
    }]
    short_clips = [{
        "start_sec": 10.0, "end_sec": 25.0, "title": "Corte short", "reason": "r",
        "hook_strength": 0.9, "payoff_clarity": 0.9, "context_independence": 0.9, "substance_density": 0.9,
    }]

    medium_pool = select_clip_candidates(
        transcript, artifacts_dir=tmp_path, client=_fake_client(medium_clips), duration_preset=ClipDurationPreset.MEDIUM,
    )
    short_pool = select_clip_candidates(
        transcript, artifacts_dir=tmp_path, client=_fake_client(short_clips), duration_preset=ClipDurationPreset.SHORT,
    )

    assert medium_pool.candidates[0].title == "Corte medium"
    assert short_pool.candidates[0].title == "Corte short"


def test_select_clip_candidates_caches_separately_per_editorial_focus(tmp_path):
    """Mesmo vídeo, focos editoriais diferentes não podem compartilhar cache."""
    transcript = _make_transcript(duration=120.0)
    clips_a = [{
        "start_sec": 10.0, "end_sec": 55.0, "title": "Foco A", "reason": "r",
        "hook_strength": 0.9, "payoff_clarity": 0.9,
        "context_independence": 0.9, "substance_density": 0.9,
    }]
    clips_b = [{**clips_a[0], "title": "Foco B"}]

    pool_a = select_clip_candidates(
        transcript, artifacts_dir=tmp_path, client=_fake_client(clips_a),
        editorial_focus="tema A",
    )
    pool_b = select_clip_candidates(
        transcript, artifacts_dir=tmp_path, client=_fake_client(clips_b),
        editorial_focus="tema B",
    )

    assert pool_a.candidates[0].title == "Foco A"
    assert pool_b.candidates[0].title == "Foco B"
    assert len(list(tmp_path.glob("clip_candidates_*.json"))) == 2


def test_select_clip_candidates_filters_out_short_clips(monkeypatch):
    monkeypatch.setitem(
        DURATION_PRESETS,
        ClipDurationPreset.MEDIUM,
        dataclasses.replace(DURATION_PRESETS[ClipDurationPreset.MEDIUM], min_sec=15.0),
    )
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


def test_select_clip_candidates_discards_reference_only_titles():
    """Caso real (sermao, qwen2.5:7b): titulo generico descartado."""
    from clip_selection import _is_generic_reference_title

    assert _is_generic_reference_title('Capítulo 16, versículo 7')
    assert _is_generic_reference_title('Introdução')
    assert _is_generic_reference_title('Parte 2')
    assert _is_generic_reference_title('00:12:30')
    assert not _is_generic_reference_title('O versículo que mudou minha vida')

    clips = [
        {
            'start_sec': 10.0, 'end_sec': 15.0,
            'title': 'Capítulo 16, versículo 7', 'reason': 'r',
            'hook_strength': 0.9, 'payoff_clarity': 0.9,
            'context_independence': 0.9, 'substance_density': 0.9,
        },
    ]
    with pytest.raises(RuntimeError, match='Nenhum corte válido'):
        select_clip_candidates(_make_transcript(), client=_fake_client(clips))


def test_select_clip_candidates_penalizes_flat_scores():
    """Notas identicas nos 4 criterios levam FLAT_SCORE_PENALTY."""

    varied = [
        {
            'start_sec': 10.0, 'end_sec': 15.0,
            'title': 'Titulo com gancho de verdade', 'reason': 'r',
            'hook_strength': 0.9, 'payoff_clarity': 0.7,
            'context_independence': 0.8, 'substance_density': 0.6,
        },
    ]
    flat = [
        {
            'start_sec': 10.0, 'end_sec': 15.0,
            'title': 'Titulo com gancho de verdade', 'reason': 'r',
            'hook_strength': 0.8, 'payoff_clarity': 0.8,
            'context_independence': 0.8, 'substance_density': 0.8,
        },
    ]
    pool_varied = select_clip_candidates(_make_transcript(), client=_fake_client(varied))
    pool_flat = select_clip_candidates(_make_transcript(), client=_fake_client(flat))

    # Mesma duracao => mesmo dur_score. Pesos: hook .25 + payoff .25 +
    # ctx .25 + substancia .15. Variado: .225+.175+.2+.09 = .69.
    # Chapado: .8*.9 = .72. Diferenca: .69 - .72 + 0.2 = 0.17.
    assert pool_flat.candidates[0].quality_score < pool_varied.candidates[0].quality_score
    assert (pool_varied.candidates[0].quality_score - pool_flat.candidates[0].quality_score) == pytest.approx(0.17)



class _FakeAPIError(Exception):
    def __init__(self, message, status_code):
        super().__init__(message)
        self.status_code = status_code


def _raising_openai_client(err):
    def _raise(**kwargs):
        raise err

    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_raise))
    )


def test_estimate_prompt_tokens_uses_chars_over_four(monkeypatch):
    from clip_selection import estimate_prompt_tokens

    monkeypatch.setenv("LLM_TOKEN_DIVISOR", "4")
    assert estimate_prompt_tokens("x" * 4000) == 1000
    assert estimate_prompt_tokens("") == 1


def test_estimate_prompt_tokens_honors_divisor_override(monkeypatch):
    from clip_selection import estimate_prompt_tokens

    monkeypatch.setenv("LLM_TOKEN_DIVISOR", "2.5")
    assert estimate_prompt_tokens("x" * 5000) == 2000


def test_preflight_raises_before_calling_the_llm(monkeypatch):
    import clip_selection
    from clip_selection import ContextTooLongError, _call_llm

    monkeypatch.setattr(
        clip_selection, "_build_user_prompt", lambda *args: "x" * 200_000
    )
    monkeypatch.setattr(clip_selection.config, "LLM_MODEL", "modelo-minimo")
    monkeypatch.setattr(clip_selection.config, "LLM_MAX_TOKENS", 8192)

    def _boom(**kwargs):
        raise AssertionError("LLM nao deveria ser chamado no pre-voo")

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_boom))
    )
    with pytest.raises(ContextTooLongError, match="excede o contexto"):
        _call_llm(
            _make_transcript(), client, "openai_compatible", ClipDurationPreset.MEDIUM
        )


def test_provider_context_error_is_translated_to_actionable_error():
    from clip_selection import ContextTooLongError, _call_llm

    err = _FakeAPIError(
        "400 This model's maximum context length is 131072 tokens", 400
    )
    with pytest.raises(ContextTooLongError, match="divida o v\u00eddeo"):
        _call_llm(
            _make_transcript(),
            _raising_openai_client(err),
            "openai_compatible",
            ClipDurationPreset.MEDIUM,
        )


def test_provider_non_context_error_passes_through_unchanged():
    from clip_selection import _call_llm

    err = _FakeAPIError("500 erro interno do provedor", 500)
    with pytest.raises(_FakeAPIError, match="erro interno"):
        _call_llm(
            _make_transcript(),
            _raising_openai_client(err),
            "openai_compatible",
            ClipDurationPreset.MEDIUM,
        )


def test_context_limit_override_via_env(monkeypatch):
    import clip_selection

    monkeypatch.setenv("LLM_CONTEXT_LIMIT", "999999")
    assert clip_selection.context_limit_for_model("modelo-desconhecido") == 999999
    monkeypatch.delenv("LLM_CONTEXT_LIMIT")
    assert (
        clip_selection.context_limit_for_model("openai/gpt-oss-120b") == 131072
    )



def test_provider_rate_limit_is_not_confused_with_context(monkeypatch):
    from clip_selection import RateLimitError, _call_llm

    monkeypatch.setenv("LLM_RETRY_ATTEMPTS", "0")
    err = _FakeAPIError(
        "413 Request too large for model `openai/gpt-oss-120b` "
        "service tier `on_demand` on tokens per minute (TPM): Limit 8000, "
        "Requested 24317",
        413,
    )
    with pytest.raises(RateLimitError, match="limite de taxa"):
        _call_llm(
            _make_transcript(),
            _raising_openai_client(err),
            "openai_compatible",
            ClipDurationPreset.MEDIUM,
        )


def test_rate_limit_retries_then_succeeds(monkeypatch):
    import clip_selection
    from clip_selection import _call_llm

    monkeypatch.setenv("LLM_RETRY_DELAY_SEC", "0")
    calls = {"n": 0}

    def _flaky(**kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise _FakeAPIError("429 rate limit, try again later", 429)
        tool_call = SimpleNamespace(
            function=SimpleNamespace(arguments='{"clips": []}')
        )
        message = SimpleNamespace(tool_calls=[tool_call])
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_flaky))
    )
    result = _call_llm(
        _make_transcript(), client, "openai_compatible", ClipDurationPreset.MEDIUM
    )
    assert result == []
    assert calls["n"] == 2


def test_split_transcript_for_budget_fits_and_overlaps(monkeypatch):
    from clip_selection import _split_transcript_for_budget

    monkeypatch.setattr("clip_selection.config.LLM_MAX_TOKENS", 500)
    long_text = "Frase longa para encher o orcamento de tokens. " * 8
    specs = [(float(s * 5), float(s * 5 + 5), f"{long_text} Fim {s}.") for s in range(60)]
    transcript = _transcript_with_sentences(specs, duration=300.0)
    parts = _split_transcript_for_budget(transcript, 6000)

    assert len(parts) > 1
    total = sum(len(p.segments) for p in parts)
    assert total >= len(transcript.segments)  # sobreposicao duplica borda
    for part in parts:
        assert part.segments[0].start < part.segments[-1].end
    # timestamps continuam absolutos (iguais aos do original)
    assert parts[0].segments[0].start == pytest.approx(transcript.segments[0].start)


def test_long_prompt_is_chunked_and_merged(monkeypatch):
    import clip_selection

    monkeypatch.setenv("LLM_TPM_LIMIT", "6000")
    monkeypatch.setenv("LLM_CHUNK_DELAY_SEC", "0")
    monkeypatch.setattr(clip_selection.config, "LLM_MAX_TOKENS", 500)

    long_text = "Frase longa para encher o orcamento de tokens. " * 8
    specs = [(float(s * 5), float(s * 5 + 5), f"{long_text} Fim {s}.") for s in range(60)]
    transcript = _transcript_with_sentences(specs, duration=300.0)
    seen_chunks = []

    def _one_clip_per_chunk(part, client, provider, preset, editorial_focus=None):
        seen_chunks.append(len(part.segments))
        s0 = part.segments[0]
        return [{
            "start_sec": s0.start, "end_sec": s0.end,
            "title": f"Corte da janela {len(seen_chunks)} com gancho",
            "reason": "Fechamento claro.",
            "hook_strength": 0.9, "payoff_clarity": 0.7,
            "context_independence": 0.8, "substance_density": 0.6,
        }]

    monkeypatch.setattr(clip_selection, "_call_llm", _one_clip_per_chunk)
    pool = clip_selection.select_clip_candidates(
        transcript, client=object(), duration_preset=ClipDurationPreset.SHORT
    )

    assert len(seen_chunks) > 1
    assert len(pool.candidates) == len(seen_chunks)



def test_empty_tool_response_retries_once_then_succeeds():
    from clip_selection import _call_openai_compatible

    calls = {"n": 0}

    def _flaky(**kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            tool_calls = []
        else:
            tool_calls = [
                SimpleNamespace(
                    function=SimpleNamespace(arguments='{"clips": []}')
                )
            ]
        message = SimpleNamespace(tool_calls=tool_calls)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_flaky))
    )
    assert _call_openai_compatible(client, "prompt") == []
    assert calls["n"] == 2


def test_empty_tool_response_twice_falls_back_to_json_mode():
    from clip_selection import _call_openai_compatible

    calls = {"n": 0}

    def _responder(**kwargs):
        calls["n"] += 1
        prompt = kwargs.get("messages", [{}])[0].get("content", "")
        if "APENAS com um objeto JSON" in prompt:
            content = '{"clips": []}'
        else:
            content = ""
        message = SimpleNamespace(tool_calls=[], content=content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_responder))
    )
    assert _call_openai_compatible(client, "prompt") == []
    assert calls["n"] == 3  # 2x tool + 1x JSON-mode


def test_empty_tool_and_json_response_raises():
    from clip_selection import _call_openai_compatible

    message = SimpleNamespace(tool_calls=[], content="")
    response = SimpleNamespace(choices=[SimpleNamespace(message=message)])
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kwargs: response)
        )
    )
    with pytest.raises(RuntimeError, match="nenhuma proposta"):
        _call_openai_compatible(client, "prompt")



def test_malformed_tool_output_is_not_confused_with_context():
    from clip_selection import ToolOutputError, _call_llm

    err = _FakeAPIError(
        "400 Failed to parse tool call arguments as JSON "
        "(code tool_use_failed)",
        400,
    )
    with pytest.raises(ToolOutputError, match="malformada"):
        _call_llm(
            _make_transcript(),
            _raising_openai_client(err),
            "openai_compatible",
            ClipDurationPreset.MEDIUM,
        )


def test_malformed_tool_output_retries_without_sleep(monkeypatch):
    import clip_selection
    from clip_selection import _call_llm

    monkeypatch.setenv("LLM_RETRY_DELAY_SEC", "9999")
    calls = {"n": 0}

    def _flaky(**kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise _FakeAPIError("400 tool_use_failed", 400)
        tool_call = SimpleNamespace(
            function=SimpleNamespace(arguments='{"clips": []}')
        )
        message = SimpleNamespace(tool_calls=[tool_call])
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_flaky))
    )
    assert (
        _call_llm(
            _make_transcript(), client, "openai_compatible", ClipDurationPreset.MEDIUM
        )
        == []
    )
    assert calls["n"] == 2



def test_failed_window_is_skipped_but_all_failing_raises(monkeypatch, capsys):
    import clip_selection

    monkeypatch.setenv("LLM_TPM_LIMIT", "6000")
    monkeypatch.setenv("LLM_CHUNK_DELAY_SEC", "0")
    monkeypatch.setattr(clip_selection.config, "LLM_MAX_TOKENS", 500)

    long_text = "Frase longa para encher o orcamento de tokens. " * 8
    specs = [(float(s * 5), float(s * 5 + 5), f"{long_text} Fim {s}.") for s in range(60)]
    transcript = _transcript_with_sentences(specs, duration=300.0)

    from clip_selection import ToolOutputError

    calls = {"n": 0}

    def _flaky_window(part, client, provider, preset, editorial_focus=None):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ToolOutputError("boom")
        s0 = part.segments[0]
        return [{
            "start_sec": s0.start, "end_sec": s0.end,
            "title": "Corte valido com gancho", "reason": "r",
            "hook_strength": 0.9, "payoff_clarity": 0.7,
            "context_independence": 0.8, "substance_density": 0.6,
        }]

    monkeypatch.setattr(clip_selection, "_call_llm", _flaky_window)
    pool = clip_selection.select_clip_candidates(
        transcript, client=object(), duration_preset=ClipDurationPreset.SHORT
    )
    assert calls["n"] > 1
    assert len(pool.candidates) == calls["n"] - 1
    assert "perdidas" in capsys.readouterr().out

    calls["n"] = 0
    monkeypatch.setattr(
        clip_selection, "_call_llm",
        lambda *args: (_ for _ in ()).throw(ToolOutputError("sempre")),
    )
    with pytest.raises(RuntimeError, match="Nenhum corte v\u00e1lido"):
        clip_selection.select_clip_candidates(
            transcript, client=object(), duration_preset=ClipDurationPreset.SHORT
        )


def test_context_limit_nvidia_nemotron_is_262k_not_1m():
    from clip_selection import context_limit_for_model
    assert context_limit_for_model("nvidia/nemotron-3.5-super-vl-120b-a12b") == 262144
    assert context_limit_for_model("nvidia/nemotron-3.5-super-vl:free") == 1000000


def test_fallback_used_when_primary_rate_limited(monkeypatch):
    import clip_selection
    monkeypatch.setattr(config, "LLM_FALLBACK_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setattr(config, "LLM_FALLBACK_MODEL", "nvidia/nemotron-3.5-super-vl:free")
    monkeypatch.setattr(config, "LLM_FALLBACK_API_KEY", "test")
    monkeypatch.setattr(config, "LLM_FALLBACK_EXTRA_BODY", {})
    calls = []

    def fake_call_llm(transcript, client, provider, preset, focus=None, model=None, extra_body=None):
        calls.append(model)
        if model is None:
            raise clip_selection.RateLimitError("429 rate limit")
        return [{"start_sec": 10.0}]

    monkeypatch.setattr(clip_selection, "_call_llm", fake_call_llm)
    monkeypatch.setattr(clip_selection, "_build_fallback_client", lambda: object())
    raw = clip_selection._call_llm_with_fallback(
        _make_transcript(), object(), "openai_compatible",
        ClipDurationPreset.MEDIUM, allow_fallback=True,
    )
    assert raw == [{"start_sec": 10.0}]
    assert calls == [None, "nvidia/nemotron-3.5-super-vl:free"]


def test_no_fallback_for_invalid_request(monkeypatch):
    import clip_selection
    monkeypatch.setattr(config, "LLM_FALLBACK_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setattr(config, "LLM_FALLBACK_MODEL", "x")

    def fake_call_llm(*a, **k):
        err = RuntimeError("bad request")
        err.status_code = 400
        raise err

    monkeypatch.setattr(clip_selection, "_call_llm", fake_call_llm)
    with pytest.raises(RuntimeError, match="bad request"):
        clip_selection._call_llm_with_fallback(
            _make_transcript(), object(), "openai_compatible",
            ClipDurationPreset.MEDIUM, allow_fallback=True,
        )


def test_nvidia_key_promotes_nvidia_and_demotes_openrouter_to_fallback(monkeypatch):
    import importlib
    monkeypatch.setenv("LLM_PROVIDER", "openai_compatible")
    monkeypatch.setenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("LLM_MODEL", "modelo-free-desativado")
    monkeypatch.setenv("LLM_API_KEY", "openrouter-key")
    monkeypatch.setenv("NVIDIA_API_KEY", "nvidia-key")
    for var in ("LLM_FALLBACK_BASE_URL", "LLM_FALLBACK_MODEL", "LLM_FALLBACK_API_KEY",
                "LLM_EXTRA_BODY", "LLM_FALLBACK_EXTRA_BODY"):
        monkeypatch.delenv(var, raising=False)
    try:
        cfg = importlib.reload(config)
        assert cfg.LLM_BASE_URL == "https://integrate.api.nvidia.com/v1"
        assert cfg.LLM_MODEL == "nvidia/nemotron-3.5-super-vl-120b-a12b"
        assert cfg.LLM_API_KEY == "nvidia-key"
        assert cfg.LLM_FALLBACK_BASE_URL == "https://openrouter.ai/api/v1"
        assert cfg.LLM_FALLBACK_MODEL == "nvidia/nemotron-3.5-super-vl:free"
        assert cfg.LLM_FALLBACK_API_KEY == "openrouter-key"
    finally:
        monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
        importlib.reload(config)
