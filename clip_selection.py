"""Stage 2 — Seleção semântica de cortes.

Substitui a antiga combinação stage2_select.py + engine/ (que estava quebrado:
engine/__init__.py importava módulos que nunca existiram no repo). Também
substitui a fórmula falsa que julgava candidatos por `words_count % 5`.

O modelo de linguagem lê a transcrição inteira (com timestamps) e decide, a
partir do conteúdo de verdade, onde estão os melhores cortes — incluindo um
título de verdade escrito para aquele trecho específico, não um recorte cru
de string. Isso funciona igual para sermão, live de jogo ou qualquer outro
conteúdo falado: a lógica não sabe nem precisa saber do que se trata.
"""
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import config
from artifact_schemas import (
    CandidatePoolArtifact,
    ClipCandidate,
    TranscriptArtifact,
    WordTimestamp,
)
from schemas import ClipDurationPreset


@dataclass(frozen=True)
class DurationPresetConfig:
    min_sec: float
    ideal_sec: float
    max_sec: float
    sigma_sec: float  # controla o quão bruscamente a nota cai longe do ideal


# Faixas estilo OpusClip/Opus-like: o usuário escolhe uma predefinição no
# formulário, não segundos exatos. sigma_sec escala com o tamanho da faixa —
# uma predefinição mais larga (ex: EXTENDED) tolera mais variação em torno do
# ideal sem penalizar a nota do candidato.
DURATION_PRESETS: Dict[ClipDurationPreset, DurationPresetConfig] = {
    ClipDurationPreset.SHORT: DurationPresetConfig(min_sec=5.0, ideal_sec=18.0, max_sec=30.0, sigma_sec=8.0),
    ClipDurationPreset.MEDIUM: DurationPresetConfig(min_sec=30.0, ideal_sec=45.0, max_sec=60.0, sigma_sec=10.0),
    ClipDurationPreset.LONG: DurationPresetConfig(min_sec=60.0, ideal_sec=75.0, max_sec=90.0, sigma_sec=10.0),
    ClipDurationPreset.EXTENDED: DurationPresetConfig(min_sec=90.0, ideal_sec=135.0, max_sec=240.0, sigma_sec=35.0),
}

WEIGHTS = {
    "context_independence": 0.25,
    "payoff_clarity": 0.25,
    "hook_strength": 0.25,
    "substance_density": 0.15,
    "duration_score": 0.10,
}
MAX_TEMPORAL_IOU = 0.40

# Não pedimos um número fixo de cortes ao modelo — cada vídeo tem uma
# quantidade diferente de trechos que genuinamente valem a pena, e forçar um
# alvo (ex: "gere 10") faz o modelo inventar corte fraco só pra completar a
# cota. Em vez disso, o modelo propõe quantos achar que existem de verdade, e
# aqui só barramos o que não atinge uma nota mínima de qualidade.
# MAX_CANDIDATES é só uma proteção de sanidade (custo/tempo de render), não
# uma meta comunicada ao modelo.
MIN_QUALITY_SCORE = 0.5
MAX_CANDIDATES = 20

_CLIP_PARAMETERS_SCHEMA = {
    "type": "object",
    "properties": {
        "clips": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "start_sec": {"type": "number", "description": "Início do corte, em segundos, igual a um timestamp da transcrição."},
                    "end_sec": {"type": "number", "description": "Fim do corte, em segundos, igual a um timestamp da transcrição."},
                    "title": {"type": "string", "description": "Título curto e específico para ESSE trecho (até ~60 caracteres). Nunca um rótulo genérico."},
                    "reason": {"type": "string", "description": "Por que esse trecho funciona sozinho como corte (1 frase)."},
                    "hook_strength": {"type": "number", "minimum": 0, "maximum": 1},
                    "payoff_clarity": {"type": "number", "minimum": 0, "maximum": 1},
                    "context_independence": {"type": "number", "minimum": 0, "maximum": 1},
                    "substance_density": {"type": "number", "minimum": 0, "maximum": 1},
                },
                "required": [
                    "start_sec", "end_sec", "title", "reason",
                    "hook_strength", "payoff_clarity",
                    "context_independence", "substance_density",
                ],
            },
        },
    },
    "required": ["clips"],
}

_TOOL_NAME = "propose_clips"
_TOOL_DESCRIPTION = (
    "Propõe os melhores trechos autossuficientes de uma transcrição para "
    "virarem cortes curtos de vídeo vertical (TikTok/Shorts/Reels)."
)

# Anthropic usa seu próprio formato de tool ("input_schema" na raiz).
_ANTHROPIC_TOOL = {
    "name": _TOOL_NAME,
    "description": _TOOL_DESCRIPTION,
    "input_schema": _CLIP_PARAMETERS_SCHEMA,
}

# Formato de function-calling da OpenAI — falado por Groq, Ollama, LM Studio,
# OpenRouter, vLLM e qualquer outro backend "OpenAI-compatible".
_OPENAI_TOOL = {
    "type": "function",
    "function": {
        "name": _TOOL_NAME,
        "description": _TOOL_DESCRIPTION,
        "parameters": _CLIP_PARAMETERS_SCHEMA,
    },
}


def _format_transcript_for_prompt(transcript: TranscriptArtifact) -> str:
    return "\n".join(
        f"[{seg.start:.1f}-{seg.end:.1f}] {seg.text}" for seg in transcript.segments
    )


def _collect_words_in_range(transcript: TranscriptArtifact, start_sec: float, end_sec: float) -> List[WordTimestamp]:
    words: List[WordTimestamp] = []
    for seg in transcript.segments:
        for w in seg.words:
            if start_sec <= w.start <= end_sec:
                words.append(w)
    return words


# Fim de frase de verdade (. ? !) é o melhor lugar pra terminar um corte --
# é onde o raciocínio fecha. Procura pra frente do end_sec proposto dentro
# dessa janela; se achar, vale mais que qualquer pausa de respiração.
SENTENCE_SNAP_WINDOW_SEC = 30.0

# Concluir a ideia vale mais que bater o teto de duração na régua. Um corte
# pode passar do máximo da predefinição por até essa proporção SE isso for o
# que permite terminar numa frase completa -- caso real: um corte de 36.8s
# (teto 60s) cuja frase só fechava aos 62.9s foi truncado no meio de "que tem
# falha sim, porque todo mundo tem," por causa de 2.9s. Sem essa folga, o
# limite numérico ganha do sentido.
SENTENCE_OVERFLOW_RATIO = 1.25

# Quando não existe fim de frase alcançável (fala 100% corrida, ou
# transcrição sem pontuação), a respiração é o melhor limite disponível:
# procura a maior pausa entre palavras pra frente do end_sec (nunca pra trás
# -- encolher cortaria uma palavra que a legenda já ia mostrar).
PAUSE_SNAP_WINDOW_SEC = 5.0
PAUSE_SNAP_MIN_GAP_SEC = 0.3

# Margem de segurança depois do fim calculado do corte -- absorve imprecisão
# do timestamp de palavra do Whisper (ver select_clip_candidates).
END_SAFETY_PADDING_SEC = 0.3


def _find_sentence_snap_end(
    segments: List[Any], end_sec: float, start_sec: float, max_allowed_sec: float,
) -> Optional[float]:
    """Fim do primeiro segmento terminado em . ? ! a partir de `end_sec`, se
    couber em `max_allowed_sec`. O PRIMEIRO, não o melhor: é a conclusão mais
    próxima do que o modelo já quis dizer -- ir além disso começaria a
    emendar o assunto seguinte."""
    window_end = end_sec + SENTENCE_SNAP_WINDOW_SEC
    for seg in segments:
        if seg.end <= end_sec:
            continue
        if seg.end > window_end:
            return None
        if seg.text.strip()[-1:] in ".?!":
            return seg.end if (seg.end - start_sec) <= max_allowed_sec else None
    return None


def _find_pause_snap_end(sorted_words: List[WordTimestamp], end_sec: float) -> float:
    window_end = end_sec + PAUSE_SNAP_WINDOW_SEC
    best_gap = PAUSE_SNAP_MIN_GAP_SEC
    best_end = end_sec
    for i in range(len(sorted_words) - 1):
        word_end = sorted_words[i].end
        if word_end < end_sec:
            continue
        if word_end > window_end:
            break
        gap = sorted_words[i + 1].start - word_end
        if gap > best_gap:
            best_gap = gap
            best_end = word_end
    return best_end


def _compute_duration_score(duration_sec: float, ideal_sec: float, sigma_sec: float) -> float:
    return math.exp(-((duration_sec - ideal_sec) ** 2) / (2 * (sigma_sec ** 2)))


def _deduplicate_and_diversify(candidates: List[ClipCandidate]) -> List[ClipCandidate]:
    selected: List[ClipCandidate] = []
    for cand in candidates:
        if len(selected) >= MAX_CANDIDATES:
            break
        overlaps = False
        for sel in selected:
            inter_start = max(cand.start_sec, sel.start_sec)
            inter_end = min(cand.end_sec, sel.end_sec)
            inter_dur = max(0.0, inter_end - inter_start)
            union_dur = (cand.end_sec - cand.start_sec) + (sel.end_sec - sel.start_sec) - inter_dur
            iou = inter_dur / union_dur if union_dur > 0 else 0.0
            if iou > MAX_TEMPORAL_IOU:
                overlaps = True
                break
        if not overlaps:
            selected.append(cand)
    return selected


# Duração usada quando a faixa de quantidade sugerida (abaixo) foi calibrada
# originalmente. Serve só de âncora pra escalar a sugestão pra outras
# predefinições: um corte-alvo maior implica menos cortes cabendo no mesmo
# vídeo, e vice-versa.
_SUGGESTED_RANGE_BASELINE_IDEAL_SEC = 42.0


def _suggested_clip_range(duration_sec: float, ideal_clip_sec: float = _SUGGESTED_RANGE_BASELINE_IDEAL_SEC) -> tuple[int, int]:
    """Faixa de referência SOLTA pra dar ao modelo algo pra se calibrar —
    não é um alvo. Um modelo pequeno rodando local se saiu pior com uma
    instrução totalmente aberta ("proponha quantos achar", sem número
    nenhum) do que com uma meta fixa: devolveu zero cortes pra um vídeo que,
    com uma meta numérica, tinha proposto pelo menos 1 bom. A faixa aqui
    escala com a duração do vídeo em vez de ser fixa, pra não reintroduzir
    o problema original (forçar "10" em qualquer vídeo).

    Também escala com `ideal_clip_sec`: um vídeo de 30min sustenta bem mais
    cortes de 18s (SHORT) do que de 135s (EXTENDED) -- o mesmo conteúdo bom
    rende menos unidades quando cada uma é maior."""
    scale = _SUGGESTED_RANGE_BASELINE_IDEAL_SEC / max(ideal_clip_sec, 1.0)
    duration_min = max(duration_sec / 60.0, 1.0)
    low = max(1, round((duration_min / 6) * scale))
    high = min(MAX_CANDIDATES, max(low + 2, round((duration_min / 2) * scale)))
    low = min(low, high)
    return low, high


def _build_user_prompt(transcript: TranscriptArtifact, duration_preset: ClipDurationPreset = ClipDurationPreset.MEDIUM) -> str:
    preset = DURATION_PRESETS[duration_preset]
    transcript_text = _format_transcript_for_prompt(transcript)
    min_sec = int(preset.min_sec)
    ideal_sec = int(preset.ideal_sec)
    max_sec = int(preset.max_sec)
    low, high = _suggested_clip_range(transcript.duration_sec, preset.ideal_sec)
    return (
        f"Transcrição com timestamps em segundos, de um vídeo de "
        f"{transcript.duration_sec:.0f}s ({transcript.language}):\n\n"
        f"{transcript_text}\n\n"
        "Identifique os trechos que genuinamente funcionam sozinhos como "
        f"corte curto. Como referência, um vídeo desse tamanho costuma "
        f"render entre {low} e {high} cortes bons — mas isso não é uma "
        "meta fixa: proponha menos se o conteúdo não sustentar tantos, ou "
        "mais se sustentar. Não invente corte fraco só pra bater um "
        "número, e não deixe de fora um corte bom só porque já achou "
        "vários. Cada trecho precisa ter um gancho nos primeiros segundos, "
        "fazer sentido sem contexto externo, e fechar uma ideia (início e "
        "fim limpos). O end_sec é a parte mais importante: ele TEM que cair "
        "onde o raciocínio termina de verdade, nunca no meio de uma frase ou "
        "de um argumento em construção. Se o orador ainda está desenvolvendo "
        "a ideia no ponto que você escolheu, estenda até ele concluir. Vale "
        "mais um corte alguns segundos mais longo e completo do que um corte "
        "no tamanho exato que termina no meio do pensamento. Cada corte "
        f"precisa durar entre {min_sec} e {max_sec} segundos — o ideal é "
        f"ficar perto de {ideal_sec} segundos, com espaço de verdade pra "
        "desenvolver o argumento (contexto, desenvolvimento e conclusão), "
        "não só uma frase solta de poucos segundos. Não invente conteúdo "
        "fora da transcrição. start_sec e end_sec devem corresponder aos "
        "timestamps fornecidos."
    )


def _build_client(provider: str) -> Any:
    if provider == "anthropic":
        if not config.ANTHROPIC_API_KEY:
            raise RuntimeError(
                "ANTHROPIC_API_KEY não configurada — necessária para o Stage 2 "
                "(seleção semântica de cortes) julgar a transcrição."
            )
        from anthropic import Anthropic
        return Anthropic(api_key=config.ANTHROPIC_API_KEY)

    if provider in ("openai_compatible", "ollama"):
        if not config.LLM_BASE_URL:
            raise RuntimeError(
                f"LLM_BASE_URL não configurada — obrigatória com LLM_PROVIDER={provider} "
                "(ex: https://api.groq.com/openai/v1 pra Groq, http://localhost:11434/v1 "
                "pra um Ollama local)."
            )
        from openai import OpenAI
        # Servidores locais (Ollama, LM Studio) não exigem uma key de verdade.
        return OpenAI(api_key=config.LLM_API_KEY or "not-needed", base_url=config.LLM_BASE_URL)

    raise ValueError(f"LLM_PROVIDER desconhecido: {provider!r} (use 'anthropic', 'openai_compatible' ou 'ollama')")


def _call_anthropic(client: Any, prompt: str) -> List[Dict[str, Any]]:
    response = client.messages.create(
        model=config.LLM_MODEL,
        max_tokens=4096,
        tools=[_ANTHROPIC_TOOL],
        tool_choice={"type": "tool", "name": _TOOL_NAME},
        messages=[{"role": "user", "content": prompt}],
    )

    tool_use = next((b for b in response.content if getattr(b, "type", None) == "tool_use"), None)
    if tool_use is None:
        raise RuntimeError("O modelo de seleção de cortes não retornou nenhuma proposta.")
    return tool_use.input.get("clips", [])


def _call_openai_compatible(client: Any, prompt: str) -> List[Dict[str, Any]]:
    response = client.chat.completions.create(
        model=config.LLM_MODEL,
        tools=[_OPENAI_TOOL],
        tool_choice={"type": "function", "function": {"name": _TOOL_NAME}},
        messages=[{"role": "user", "content": prompt}],
    )

    tool_calls = response.choices[0].message.tool_calls
    if not tool_calls:
        raise RuntimeError("O modelo de seleção de cortes não retornou nenhuma proposta.")

    try:
        arguments = json.loads(tool_calls[0].function.arguments)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"O modelo retornou argumentos de tool inválidos: {e}") from e

    return arguments.get("clips", [])


_JSON_MODE_INSTRUCTIONS = (
    "\n\nResponda APENAS com um objeto JSON, sem markdown, sem texto antes ou "
    "depois, no formato exato:\n"
    '{"clips": [{"start_sec": <número>, "end_sec": <número>, "title": '
    '"<string>", "reason": "<string>", "hook_strength": <0-1>, '
    '"payoff_clarity": <0-1>, "context_independence": <0-1>, '
    '"substance_density": <0-1>}, ...]}'
)


def _extract_json_object(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        text = text[len("json"):].strip() if text.startswith("json") else text.strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return text
    return text[start:end + 1]


def _call_ollama_json_mode(client: Any, prompt: str) -> List[Dict[str, Any]]:
    """Ollama força tool_choice de forma pouco confiável com Qwen2.5 em
    prompts grandes: o modelo gera uma resposta de verdade (visível em
    usage.completion_tokens), mas o parser de tool-call do Ollama a descarta
    em silêncio — tool_calls e content voltam vazios. Em vez de depender
    desse parser, pedimos JSON puro no prompt e lemos direto do content."""
    response = client.chat.completions.create(
        model=config.LLM_MODEL,
        messages=[{"role": "user", "content": prompt + _JSON_MODE_INSTRUCTIONS}],
    )

    content = response.choices[0].message.content or ""
    if not content.strip():
        raise RuntimeError("O modelo de seleção de cortes não retornou nenhuma proposta.")

    try:
        arguments = json.loads(_extract_json_object(content))
    except json.JSONDecodeError as e:
        raise RuntimeError(
            f"O modelo retornou JSON inválido: {e} — início da resposta: {content[:200]!r}"
        ) from e

    return arguments.get("clips", [])


def _call_llm(transcript: TranscriptArtifact, client: Any, provider: str, duration_preset: ClipDurationPreset) -> List[Dict[str, Any]]:
    prompt = _build_user_prompt(transcript, duration_preset)
    if provider == "anthropic":
        return _call_anthropic(client, prompt)
    if provider == "ollama":
        return _call_ollama_json_mode(client, prompt)
    return _call_openai_compatible(client, prompt)


def select_clip_candidates(
    transcript: TranscriptArtifact,
    artifacts_dir: Optional[Path] = None,
    client: Optional[Any] = None,
    provider: Optional[str] = None,
    duration_preset: ClipDurationPreset = ClipDurationPreset.MEDIUM,
) -> CandidatePoolArtifact:
    if not transcript.segments:
        raise ValueError("Transcrição vazia — não é possível selecionar cortes sem fala reconhecida.")

    preset = DURATION_PRESETS[duration_preset]

    # Nome do cache carrega a predefinição -- do contrário, rodar o mesmo
    # vídeo com uma predefinição de duração diferente recarregaria os
    # cortes da rodada anterior em vez de pedir uma nova seleção ao modelo.
    cache_path = artifacts_dir / f"clip_candidates_{duration_preset.value}.json" if artifacts_dir else None
    if cache_path and cache_path.exists():
        print(f"[Stage 2] Artefato clip_candidates_{duration_preset.value}.json encontrado em cache. Recarregando...")
        with open(cache_path, "r", encoding="utf-8") as f:
            return CandidatePoolArtifact(**json.load(f))

    provider = provider or config.LLM_PROVIDER
    if client is None:
        client = _build_client(provider)

    print(f"[Stage 2] Enviando transcrição ({len(transcript.segments)} segmentos) para julgamento por IA "
          f"(provedor: {provider}, modelo: {config.LLM_MODEL}, predefinição: {duration_preset.value})...")
    raw_clips = _call_llm(transcript, client, provider, duration_preset)
    print(f"[Stage 2] Modelo propôs {len(raw_clips)} candidato(s) bruto(s).")

    sorted_words = sorted(
        (w for seg in transcript.segments for w in seg.words),
        key=lambda w: w.start,
    )

    candidates: List[ClipCandidate] = []
    for i, raw in enumerate(raw_clips):
        start_sec = max(0.0, float(raw["start_sec"]))
        end_sec = min(transcript.duration_sec, float(raw["end_sec"]))

        words = _collect_words_in_range(transcript, start_sec, end_sec)
        if not words:
            print(f"[Stage 2]   descartado #{i+1} ({start_sec:.1f}s-{end_sec:.1f}s): "
                  "nenhuma palavra da transcrição cai nesse intervalo")
            continue

        # _collect_words_in_range só olha o INÍCIO da palavra contra end_sec
        # -- uma palavra cujo início cai dentro do corte mas o fim passa do
        # end_sec ainda é incluída na legenda, e o render (ffmpeg -t
        # duration_sec) corta o áudio/vídeo exatamente em end_sec, no meio
        # da pronúncia dela. Estende o fim do corte pra cobrir a última
        # palavra inteira antes de checar os limites de duração.
        last_word_end = max(w.end for w in words)
        end_sec = min(transcript.duration_sec, max(end_sec, last_word_end))

        # Termina o corte onde o raciocínio fecha, não onde a régua manda.
        # Um fim de frase (. ? !) vale mais que uma pausa de respiração, e
        # vale até estourar um pouco o teto da predefinição pra alcançá-lo
        # (SENTENCE_OVERFLOW_RATIO) -- do contrário o corte trunca no meio
        # da ideia por causa de alguns segundos. Só se não houver fim de
        # frase alcançável é que a respiração vira o limite.
        effective_max_sec = preset.max_sec
        sentence_end = _find_sentence_snap_end(
            transcript.segments, end_sec, start_sec, preset.max_sec * SENTENCE_OVERFLOW_RATIO,
        )
        if sentence_end is not None:
            end_sec = min(transcript.duration_sec, sentence_end)
            effective_max_sec = preset.max_sec * SENTENCE_OVERFLOW_RATIO
            words = _collect_words_in_range(transcript, start_sec, end_sec)
        else:
            snapped_end = min(transcript.duration_sec, _find_pause_snap_end(sorted_words, end_sec))
            if snapped_end > end_sec and (snapped_end - start_sec) <= preset.max_sec:
                end_sec = snapped_end
                words = _collect_words_in_range(transcript, start_sec, end_sec)

        # Mesmo batendo exatamente no fim que o Whisper reporta pra última
        # palavra, esse timestamp por si só pode ficar um pouco aquém da
        # pronúncia real (imprecisão de alinhamento por palavra, não um erro
        # de lógica aqui) -- visto na prática: um corte que já cobria a
        # palavra "inteira" segundo o transcript ainda cortava a última
        # sílaba no render. Uma margem fixa absorve essa imprecisão sem
        # depender de achar uma pausa de verdade perto.
        #
        # O teto de duração só limita a MARGEM adicionada -- nunca pode
        # encolher o end_sec pra baixo do que já era antes da margem, ou um
        # candidato que já estourava o preset (e devia ser descartado no
        # filtro logo abaixo) seria cortado até caber artificialmente.
        padded_end = min(transcript.duration_sec, end_sec + END_SAFETY_PADDING_SEC)
        end_sec = max(end_sec, min(padded_end, start_sec + effective_max_sec))

        duration_sec = end_sec - start_sec

        if duration_sec < preset.min_sec or duration_sec > effective_max_sec:
            print(f"[Stage 2]   descartado #{i+1} ({start_sec:.1f}s-{end_sec:.1f}s, "
                  f"{duration_sec:.1f}s): fora de [{preset.min_sec:.0f}s, "
                  f"{effective_max_sec:.0f}s]")
            continue

        hook = float(raw["hook_strength"])
        payoff = float(raw["payoff_clarity"])
        ctx = float(raw["context_independence"])
        substance = float(raw["substance_density"])
        dur_score = _compute_duration_score(duration_sec, preset.ideal_sec, preset.sigma_sec)

        quality_score = (
            ctx * WEIGHTS["context_independence"]
            + payoff * WEIGHTS["payoff_clarity"]
            + hook * WEIGHTS["hook_strength"]
            + substance * WEIGHTS["substance_density"]
            + dur_score * WEIGHTS["duration_score"]
        )

        candidates.append(ClipCandidate(
            candidate_id=f"cand_{i+1:02d}",
            start_sec=start_sec,
            end_sec=end_sec,
            duration_sec=round(duration_sec, 2),
            title=str(raw["title"]).strip(),
            reason=str(raw["reason"]).strip(),
            hook_strength=hook,
            payoff_clarity=payoff,
            context_independence=ctx,
            substance_density=substance,
            quality_score=round(min(1.0, max(0.0, quality_score)), 3),
            words=words,
        ))

    if not candidates:
        raise RuntimeError("Nenhum corte válido foi proposto para esse vídeo.")

    good_candidates = [c for c in candidates if c.quality_score >= MIN_QUALITY_SCORE]
    if not good_candidates:
        raise RuntimeError(
            f"{len(candidates)} corte(s) propostos, mas nenhum atingiu a nota "
            f"mínima de qualidade ({MIN_QUALITY_SCORE}) — esse vídeo pode não "
            "ter um trecho que funcione bem como corte independente."
        )

    good_candidates.sort(key=lambda c: c.quality_score, reverse=True)
    final_candidates = _deduplicate_and_diversify(good_candidates)

    artifact = CandidatePoolArtifact(
        source_video_path=transcript.source_video_path,
        candidates=final_candidates,
    )

    if cache_path:
        with open(cache_path, "w", encoding="utf-8") as f:
            f.write(artifact.model_dump_json(indent=2))

    print(f"[Stage 2] Concluído! {len(final_candidates)} cortes selecionados e julgados por IA.")
    return artifact
