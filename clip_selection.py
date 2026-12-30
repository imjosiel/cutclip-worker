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
import hashlib
import json
import math
import os
import re
import time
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
# Versão do prompt de seleção — invalida o cache de clip_candidates quando o
# prompt/regras mudam (ex: títulos chamativos v2). Caches antigos (sem _vN)
# são ignorados, não apagados.
PROMPT_VERSION = 4
MIN_QUALITY_SCORE = 0.5
MAX_CANDIDATES = 20
# Desconto quando o modelo dá a mesma nota pros 4 critérios (julgamento fake).
FLAT_SCORE_PENALTY = 0.2

# Título que é só referência/rótulo não vira capa de corte: "Capítulo 16,
# versículo 7", "Introdução", "Parte 2", "00:12:30", etc. O título tem que
# vender o conteúdo do trecho, não catalogá-lo. Implementação: remove as
# palavras de referência + dígitos/pontuação; se sobrar quase nada, era só
# catálogo (ex: "capítulo 16, versículo 7" sobra "").
_REFERENCE_WORDS_PATTERN = (
    r"cap[íi]tulo|vers[íi]culo|epis[óo]dio|parte|se[çc][ãa]o|li[çc][ãa]o|aula|"
    r"introdu[çc][ãa]o|abertura|encerramento|conclus[ãa]o|sauda[çc][ãa]o|"
    r"avisos?|ora[çc][ãa]o|"
    # Ordinais de livros ("Segunda Crônicas", "Primeiro Samuel").
    r"primeir[oa]|segund[oa]|terceir[oa]|quart[oa]|quint[oa]|sext[oa]|"
    r"s[ée]tim[oa]|oitav[oa]|non[oa]|d[ée]cim[oa]|"
    # Livros/segmentos bíblicos soltos também são rótulo, não chamada.
    r"g[êe]nesis|[êe]xodo|lev[íi]tico|n[úu]meros|deuteron[ôo]mio|"
    r"josu[éa]|ju[íi]zes|rute|samuel|reis|cr[ôo]nicas|esdras|neem[íi]as|"
    r"ester|j[óo]|salmos?|prov[éa]rbios|eclesiastes|cantares|isa[íi]as|"
    r"jeremias|lamenta[çc][õo]es|ezequiel|daniel|os[éa]s|joel|am[óo]s|"
    r"obadias|jonas|miqu[éa]s|naum|habacuque|sofonias|ageu|zacarias|"
    r"malaquias|mateus|marcos|lucas|jo[ãa]o|atos|romanos|cor[íi]ntios|"
    r"galatas|ef[éa]sios|filipenses|colossenses|tessalonicenses|tim[óo]teo|"
    r"tito|filemom|hebreus|tiago|pedro|judas|apocalipse"
)


def _is_generic_reference_title(title: str) -> bool:
    t = title.strip().lower()
    if len(t) < 4:
        return True
    if re.fullmatch(r"[\d\s:.,\-–—]+", t):
        return True
    core = re.sub(_REFERENCE_WORDS_PATTERN, "", t)
    core = re.sub(r"[\d\s,:\-.ºª]+", "", core)
    return len(core) < 4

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
                    "title": {"type": "string", "description": "Título CHAMATIVO estilo capa de TikTok/Shorts pra ESSE trecho (até ~60 caracteres, em português): promete a revelação/benefício do corte e gera curiosidade. PROIBIDO rótulo genérico, referência solta (ex: 'Capítulo 16, versículo 7'), timestamp ou primeira frase copiada."},
                    "reason": {"type": "string", "description": "Por que esse trecho funciona sozinho como corte (1 frase, em português)."},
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


def _build_user_prompt(
    transcript: TranscriptArtifact,
    duration_preset: ClipDurationPreset = ClipDurationPreset.MEDIUM,
    editorial_focus: Optional[str] = None,
) -> str:
    preset = DURATION_PRESETS[duration_preset]
    transcript_text = _format_transcript_for_prompt(transcript)
    min_sec = int(preset.min_sec)
    ideal_sec = int(preset.ideal_sec)
    max_sec = int(preset.max_sec)
    low, high = _suggested_clip_range(transcript.duration_sec, preset.ideal_sec)
    focus = config.effective_editorial_focus(editorial_focus)
    focus_block = (
        f"FOCO EDITORIAL DESTE PROJETO: {focus}. Quando o "
        "vídeo tiver esse tema, priorize trechos que aprofundem esse tema — "
        "com gancho e conclusão. Não force o tema se a transcrição não o "
        "sustentar: nesse caso escolha os melhores trechos mesmo assim. "
    ) if focus else ""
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
        "timestamps fornecidos. Responda tudo em português. Cada title é uma "
        "chamada chamativa que faria alguém parar o scroll: diga a revelação "
        "ou o benefício do trecho, nunca um rótulo seco tipo 'Capítulo 16, "
        "versículo 7', 'Segunda Crônicas 16,9', 'Introdução' ou a primeira "
        "frase copiada. Escreva em Português correto, corrija erros de "
        "gramática da fala informal, use no máximo 55 caracteres e SEMPRE "
        "apenas a primeira letra maiúscula (nunca Title Case). Prefira frases "
        "com gancho, pergunta ou promessa — não descrições literais do tema. "
        f"{focus_block}"
        "Dê notas "
        "diferentes pra cada corte conforme o mérito real de cada um — nunca "
        "a mesma nota pra todos."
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
        return OpenAI(
            api_key=config.LLM_API_KEY or "not-needed",
            base_url=config.LLM_BASE_URL,
            timeout=config.LLM_TIMEOUT_SEC,
        )

    raise ValueError(f"LLM_PROVIDER desconhecido: {provider!r} (use 'anthropic', 'openai_compatible' ou 'ollama')")


def _call_anthropic(client: Any, prompt: str, model: Optional[str] = None) -> List[Dict[str, Any]]:
    response = client.messages.create(
        model=model or config.LLM_MODEL,
        max_tokens=config.LLM_MAX_TOKENS,
        tools=[_ANTHROPIC_TOOL],
        tool_choice={"type": "tool", "name": _TOOL_NAME},
        messages=[{"role": "user", "content": prompt}],
    )

    tool_use = next((b for b in response.content if getattr(b, "type", None) == "tool_use"), None)
    if tool_use is None:
        raise RuntimeError("O modelo de seleção de cortes não retornou nenhuma proposta.")
    return tool_use.input.get("clips", [])


def _call_openai_compatible(client: Any, prompt: str, model: Optional[str] = None,
                            extra_body: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    # Groq às vezes devolve geração vazia (failed_generation: '') — transitório,
    # uma segunda chamada no mesmo prompt costuma responder. Só 1 retry: se o
    # modelo sistematicamente ignora a tool, é pra falhar com mensagem clara.
    tool_calls = None
    for attempt in (1, 2):
        response = client.chat.completions.create(
            model=model or config.LLM_MODEL,
            max_tokens=config.LLM_MAX_TOKENS,
            temperature=config.LLM_TEMPERATURE,
            tools=[_OPENAI_TOOL],
            tool_choice={"type": "function", "function": {"name": _TOOL_NAME}},
            messages=[{"role": "user", "content": prompt}],
            extra_body=config.LLM_EXTRA_BODY if extra_body is None else extra_body,
        )

        tool_calls = response.choices[0].message.tool_calls
        if tool_calls:
            break
        print(f"[Stage 2] Resposta vazia do modelo (tentativa {attempt}/2), tentando de novo...")

    if not tool_calls:
        # Último recurso antes de desistir: tem modelo que ignora tool_choice
        # forçado mas responde JSON puro (ex: gpt-oss-20b na Groq). Mesma
        # resposta esperada, só muda o envelope.
        print("[Stage 2] Tool ignorada 2x — caindo pra JSON-mode...")
        return _call_json_mode(client, prompt, model=model, extra_body=extra_body)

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


def _call_json_mode(client: Any, prompt: str, model: Optional[str] = None,
                    extra_body: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Pede JSON puro no prompt e lê direto do content, sem tool-calling.
    Cobre dois casos: (1) Ollama, que força tool_choice de forma pouco
    confiável com Qwen2.5 em prompts grandes (o parser descarta a resposta em
    silêncio); (2) modelos que ignoram tool_choice forçado (ex: gpt-oss-20b na
    Groq devolvendo geração vazia) — fallback automático do modo tool."""
    response = client.chat.completions.create(
        model=model or config.LLM_MODEL,
        max_tokens=config.LLM_MAX_TOKENS,
        temperature=config.LLM_TEMPERATURE,
        messages=[{"role": "user", "content": prompt + _JSON_MODE_INSTRUCTIONS}],
        extra_body=config.LLM_EXTRA_BODY if extra_body is None else extra_body,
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


# Limites de contexto de ENTRADA (tokens) por modelo. Casado por substring
# no LLM_MODEL configurado — sem match, vale o default conservador.
# Sobrescreva com LLM_CONTEXT_LIMIT se o provedor documentar outro valor.
MODEL_CONTEXT_LIMITS = {
    "gpt-oss-120b": 131072,
    "gpt-oss-20b": 131072,
    # Na API da NVIDIA o mesmo modelo serve 262K; no OpenRouter, 1M.
    "nemotron-3.5-super-vl-120b": 262144,
    "nemotron-3.5": 1000000,
    "llama-3.3-70b": 131072,
    "llama3.1": 128000,
    "llama-4": 131072,
    "qwen3": 131072,
    "qwen2.5": 32768,
    "claude-sonnet": 200000,
    "claude-opus": 200000,
}
DEFAULT_CONTEXT_LIMIT = 32768


def _token_divisor() -> float:
    # Groq conta ~2.1 chars/token no gpt-oss (formato Harmony); OpenAI/Anthropic
    # ficam perto de 4. Ajuste via LLM_TOKEN_DIVISOR se o provedor divergir.
    try:
        return max(1.0, float(os.getenv("LLM_TOKEN_DIVISOR", "4")))
    except ValueError:
        return 4.0


def estimate_prompt_tokens(text: str) -> int:
    # Heurística chars/divisor. Na dúvida, subestimar o divisor (mais tokens)
    # é o lado seguro pro pré-voo.
    return max(1, int(len(text) / _token_divisor()))


def context_limit_for_model(model: str) -> int:
    override = (os.getenv("LLM_CONTEXT_LIMIT") or "").strip()
    if override.isdigit():
        return int(override)
    name = (model or "").lower()
    for key, limit in MODEL_CONTEXT_LIMITS.items():
        if key in name:
            return limit
    return DEFAULT_CONTEXT_LIMIT


class ContextTooLongError(RuntimeError):
    """O prompt estourou o contexto do modelo. Atributos pra log/teste."""

    def __init__(self, est_tokens: int, limit: int, model: str):
        self.est_tokens = est_tokens
        self.limit = limit
        self.model = model
        super().__init__(
            f"Transcrição com ~{est_tokens} tokens de entrada excede o contexto "
            f"de ~{limit} do modelo {model!r}. O que fazer: (1) divida o vídeo em "
            f"partes menores e processe cada uma; (2) use um modelo com contexto "
            f"maior; (3) reduzir LLM_MAX_TOKENS não adianta — o limite estourado "
            f"é o de ENTRADA, não o da resposta."
        )


_RATE_LIMIT_PATTERN = re.compile(
    r"rate[ _-]?limit|tokens per minute|\(tpm\)|429|try again (in|later)|"
    r"please (reduce|retry)|upgrade.*tier|quota",
    re.IGNORECASE,
)

_CONTEXT_ERROR_PATTERN = re.compile(
    r"context|too +long|too +large|maximum context|input.{0,20}token|"
    r"token.{0,20}limit|too many tokens",
    re.IGNORECASE,
)


_RETRY_HINT_PATTERN = re.compile(r"try again in ([\dhms.\s]+)", re.IGNORECASE)


class RateLimitError(RuntimeError):
    """O provedor recusou por cota/TPM/TPD (não por contexto)."""

    def __init__(self, detail: str):
        hint = _RETRY_HINT_PATTERN.search(detail)
        espera = f" (provedor sugere aguardar {hint.group(1).strip()})" if hint else ""
        super().__init__(
            f"Groq/provedor recusou por limite de taxa: {detail} "
            f"O que fazer: (1) aguarde{espera} e re-rode o job (o worker "
            f"tenta sozinho {1 + _retry_attempts()}x); (2) baixe LLM_MAX_TOKENS "
            f"ou defina LLM_TPM_LIMIT menor pra fatiar o prompt; "
            f"(3) suba de tier no provedor."
        )


_TOOL_OUTPUT_PATTERN = re.compile(
    r"tool_use_failed|failed to parse|did not call a tool|"
    r"failed_generation|no tool calls?|empty (response|generation|content)",
    re.IGNORECASE,
)


class ToolOutputError(RuntimeError):
    """O modelo respondeu mas a tool-call veio quebrada (JSON inválido,
    truncada no meio, ou vazia com 400). Geralmente transitório."""

    def __init__(self, detail: str):
        super().__init__(
            f"Tool-call malformada do modelo: {detail} "
            f"O que fazer: o worker tenta sozinho 2x; se persistir, (1) diminua "
            f"LLM_TPM_LIMIT pra janelas menores (menos clips por resposta = JSON "
            f"mais curto, sem truncar), (2) troque LLM_MODEL."
        )


def _translate_provider_error(err: Exception, est_tokens: int, limit: int, model: str) -> Exception:
    msg = str(err)
    if _RATE_LIMIT_PATTERN.search(msg):
        return RateLimitError(msg[:300])
    if _TOOL_OUTPUT_PATTERN.search(msg):
        return ToolOutputError(msg[:300])
    status = getattr(err, "status_code", None) or getattr(getattr(err, "response", None), "status_code", None)
    if status in (400, 413) and _CONTEXT_ERROR_PATTERN.search(msg):
        return ContextTooLongError(est_tokens, limit, model)
    return err


def _retry_attempts() -> int:
    try:
        return max(0, int(os.getenv("LLM_RETRY_ATTEMPTS", "2")))
    except ValueError:
        return 2


def _retry_delay_sec() -> float:
    try:
        return max(0.0, float(os.getenv("LLM_RETRY_DELAY_SEC", "60")))
    except ValueError:
        return 60.0


def effective_request_budget() -> int:
    """Teto de tokens de ENTRADA por request: o menor entre contexto do
    modelo e TPM do plano (LLM_TPM_LIMIT, ex: 8000 no free da Groq)."""
    limit = context_limit_for_model(config.LLM_MODEL)
    try:
        tpm = int((os.getenv("LLM_TPM_LIMIT") or "0").strip())
    except ValueError:
        tpm = 0
    if tpm > 0:
        limit = min(limit, tpm)
    return limit


def _call_llm(
    transcript: TranscriptArtifact,
    client: Any,
    provider: str,
    duration_preset: ClipDurationPreset,
    editorial_focus: Optional[str] = None,
    model: Optional[str] = None,
    extra_body: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    prompt = _build_user_prompt(transcript, duration_preset, editorial_focus)
    model = model or config.LLM_MODEL
    est_tokens = estimate_prompt_tokens(prompt)
    limit = context_limit_for_model(model)
    print(f"[Stage 2] Prompt: {len(prompt)} chars (~{est_tokens} tokens) "
          f"pro modelo {model} (contexto ~{limit}).")
    if est_tokens + config.LLM_MAX_TOKENS + 1000 > limit:
        raise ContextTooLongError(est_tokens, limit, model)

    started = time.monotonic()
    rate_attempts_left = 1 + _retry_attempts()
    tool_attempts_left = 2
    while True:
        try:
            if provider == "anthropic":
                raw = _call_anthropic(client, prompt, model=model)
            elif provider == "ollama":
                raw = _call_json_mode(client, prompt, model=model, extra_body=extra_body)
            else:
                raw = _call_openai_compatible(client, prompt, model=model, extra_body=extra_body)
            break
        except Exception as err:
            translated = _translate_provider_error(err, est_tokens, limit, model)
            if isinstance(translated, RateLimitError) and rate_attempts_left > 1:
                rate_attempts_left -= 1
                delay = _retry_delay_sec()
                print(f"[Stage 2] Rate limit ({rate_attempts_left} tentativas restantes): "
                      f"aguardando {delay:.0f}s...")
                time.sleep(delay)
                continue
            if isinstance(translated, ToolOutputError) and tool_attempts_left > 1:
                tool_attempts_left -= 1
                print("[Stage 2] Tool-call malformada, tentando de novo na hora...")
                continue
            raise translated from err
    elapsed = time.monotonic() - started
    print(f"[Stage 2] Resposta do LLM em {elapsed:.1f}s: {len(raw)} candidato(s) bruto(s).")
    return raw


def _fallback_configured() -> bool:
    return bool(config.LLM_FALLBACK_BASE_URL and config.LLM_FALLBACK_MODEL)


def _build_fallback_client() -> Any:
    from openai import OpenAI
    return OpenAI(
        api_key=config.LLM_FALLBACK_API_KEY or "not-needed",
        base_url=config.LLM_FALLBACK_BASE_URL,
        timeout=config.LLM_TIMEOUT_SEC,
    )


def _worth_fallback(err: Exception) -> bool:
    """Reserva só pra falha do provedor, não pra prompt inválido: cota
    esgotada, tool quebrada, contexto estourado no principal (o reserva pode
    ter contexto maior), modelo sumido do catálogo (404/410), 5xx ou erro
    de conexão/timeout."""
    if isinstance(err, (RateLimitError, ToolOutputError, ContextTooLongError)):
        return True
    status = getattr(err, "status_code", None) or getattr(getattr(err, "response", None), "status_code", None)
    if status in (404, 410, 429) or (isinstance(status, int) and status >= 500):
        return True
    return type(err).__name__ in ("APIConnectionError", "APITimeoutError", "ConnectError", "TimeoutException")


def _call_llm_with_fallback(
    transcript: TranscriptArtifact,
    client: Any,
    provider: str,
    duration_preset: ClipDurationPreset,
    editorial_focus: Optional[str] = None,
    allow_fallback: bool = False,
) -> List[Dict[str, Any]]:
    try:
        return _call_llm(transcript, client, provider, duration_preset, editorial_focus)
    except Exception as err:
        if not (allow_fallback and _fallback_configured() and _worth_fallback(err)):
            raise
        print(f"[Stage 2] Provedor principal falhou ({type(err).__name__}: {str(err)[:200]}). "
              f"Tentando reserva {config.LLM_FALLBACK_MODEL} em {config.LLM_FALLBACK_BASE_URL}...")
        return _call_llm(
            transcript, _build_fallback_client(), "openai_compatible",
            duration_preset, editorial_focus,
            model=config.LLM_FALLBACK_MODEL,
            extra_body=config.LLM_FALLBACK_EXTRA_BODY,
        )


def _split_transcript_for_budget(
    transcript: TranscriptArtifact, budget_tokens: int
) -> List[TranscriptArtifact]:
    """Fatia a transcrição em janelas que cabem no orçamento, com sobreposição
    de ~60s pra não perder corte na emenda. Timestamps continuam absolutos,
    então o resto do pipeline (validação, dedup por IoU) não muda."""
    prompt_overhead_tokens = 1200  # instruções fixas fora da transcrição
    usable = budget_tokens - config.LLM_MAX_TOKENS - 1000 - prompt_overhead_tokens
    if usable < 500:
        est_full = sum(len(s.text) + 16 for s in transcript.segments) // 4
        raise ContextTooLongError(est_full, budget_tokens, config.LLM_MODEL)

    max_chars = int(usable * _token_divisor())
    chunks: List[TranscriptArtifact] = []
    current: List[Any] = []
    current_chars = 0

    def _flush() -> None:
        if not current:
            return
        start = current[0].start
        end = max(s.end for s in current)
        chunks.append(TranscriptArtifact(
            source_video_path=transcript.source_video_path,
            duration_sec=round(end - start, 2),
            language=transcript.language,
            segments=list(current),
        ))

    for seg in transcript.segments:
        seg_chars = len(seg.text) + 16
        if current and current_chars + seg_chars > max_chars:
            _flush()
            # Sobreposição: recomeça 60s atrás pra corte na borda aparecer inteiro.
            cutoff = seg.start - 60.0
            current = [s for s in current if s.end >= cutoff] or []
            current_chars = sum(len(s.text) + 16 for s in current)
            if current_chars + seg_chars > max_chars:
                # Um único segmento já estoura: vai sozinho mesmo assim.
                _flush()
                current, current_chars = [], 0
        current.append(seg)
        current_chars += seg_chars
    _flush()
    return chunks


def select_clip_candidates(
    transcript: TranscriptArtifact,
    artifacts_dir: Optional[Path] = None,
    client: Optional[Any] = None,
    provider: Optional[str] = None,
    duration_preset: ClipDurationPreset = ClipDurationPreset.MEDIUM,
    editorial_focus: Optional[str] = None,
) -> CandidatePoolArtifact:
    if not transcript.segments:
        raise ValueError("Transcrição vazia — não é possível selecionar cortes sem fala reconhecida.")

    preset = DURATION_PRESETS[duration_preset]
    focus = config.effective_editorial_focus(editorial_focus)

    # Nome do cache carrega predefinição + versão do prompt + foco editorial --
    # do contrário, rodar o mesmo vídeo com outra predefinição ou outro foco
    # recarregaria os cortes da rodada anterior em vez de pedir uma nova
    # seleção ao modelo. Incremente PROMPT_VERSION ao mudar o prompt.
    focus_tag = hashlib.sha1(focus.encode("utf-8")).hexdigest()[:8]
    cache_path = (
        artifacts_dir / f"clip_candidates_{duration_preset.value}_v{PROMPT_VERSION}_{focus_tag}.json"
        if artifacts_dir else None
    )
    if cache_path and cache_path.exists():
        print(f"[Stage 2] Artefato {cache_path.name} encontrado em cache. Recarregando...")
        with open(cache_path, "r", encoding="utf-8") as f:
            return CandidatePoolArtifact(**json.load(f))

    provider = provider or config.LLM_PROVIDER
    allow_fallback = client is None
    if client is None:
        client = _build_client(provider)

    print(f"[Stage 2] Enviando transcrição ({len(transcript.segments)} segmentos) para julgamento por IA "
          f"(provedor: {provider}, modelo: {config.LLM_MODEL}, predefinição: {duration_preset.value})...")
    budget = effective_request_budget()
    probe_tokens = estimate_prompt_tokens(_format_transcript_for_prompt(transcript)) + 1200
    if probe_tokens + config.LLM_MAX_TOKENS + 1000 <= budget:
        raw_clips = _call_llm_with_fallback(transcript, client, provider, duration_preset, editorial_focus, allow_fallback=allow_fallback)
    else:
        # Vídeo longo e/ou plano com TPM baixo (ex: free da Groq): fatia em
        # janelas com sobreposição e julga cada uma. A fusão/dedup abaixo
        # já elimina duplicata na emenda (IoU), então o resto não muda.
        parts = _split_transcript_for_budget(transcript, budget)
        print(f"[Stage 2] Prompt grande (~{probe_tokens} tokens > orçamento {budget}): "
              f"dividindo em {len(parts)} janelas com sobreposição.")
        raw_clips = []
        failed_windows: List[int] = []
        try:
            chunk_delay = max(0.0, float(os.getenv("LLM_CHUNK_DELAY_SEC", "0")))
        except ValueError:
            chunk_delay = 0.0
        for n, part in enumerate(parts, 1):
            if n > 1 and chunk_delay > 0:
                print(f"[Stage 2] Pausa de {chunk_delay:.0f}s entre janelas (cota TPM)...")
                time.sleep(chunk_delay)
            print(f"[Stage 2] Janela {n}/{len(parts)} ({len(part.segments)} segmentos)...")
            try:
                raw_clips.extend(_call_llm_with_fallback(part, client, provider, duration_preset, editorial_focus, allow_fallback=allow_fallback))
            except (ToolOutputError, ContextTooLongError) as err:
                # Uma janela podre não pode matar o vídeo inteiro: pula com log
                # alto. Se TODAS falharem, o "nenhum corte válido" abaixo falha.
                failed_windows.append(n)
                print(f"[Stage 2]   janela {n} perdida ({type(err).__name__}): {err}")
        if failed_windows:
            print(f"[Stage 2]   aviso: {len(failed_windows)}/{len(parts)} janelas perdidas: {failed_windows}")
    print(f"[Stage 2] Modelo propôs {len(raw_clips)} candidato(s) bruto(s).")
    suggested_low, _ = _suggested_clip_range(transcript.duration_sec, preset.ideal_sec)
    if len(raw_clips) < suggested_low:
        print(f"[Stage 2]   aviso: modelo devolveu menos que o esperado "
              f"({len(raw_clips)} < {suggested_low}) — considere um modelo maior "
              f"ou re-rodar o job")

    sorted_words = sorted(
        (w for seg in transcript.segments for w in seg.words),
        key=lambda w: w.start,
    )

    candidates: List[ClipCandidate] = []
    for i, raw in enumerate(raw_clips):
        required_fields = (
            "start_sec", "end_sec", "title", "reason", "hook_strength",
            "payoff_clarity", "context_independence", "substance_density",
        )
        missing_fields = [field for field in required_fields if field not in raw]
        if missing_fields:
            print(f"[Stage 2]   descartado #{i+1}: campos ausentes ({', '.join(missing_fields)})")
            continue

        try:
            start_sec = max(0.0, float(raw["start_sec"]))
            end_sec = min(transcript.duration_sec, float(raw["end_sec"]))
        except (TypeError, ValueError):
            print(f"[Stage 2]   descartado #{i+1}: timestamps inválidos")
            continue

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

        title_raw = str(raw["title"]).strip()
        if _is_generic_reference_title(title_raw):
            print(f"[Stage 2]   descartado #{i+1} ({start_sec:.1f}s-{end_sec:.1f}s): "
                  f"título é só referência/rótulo ({title_raw!r}), não uma chamada")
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

        # Modelo pequeno com preguiça de julgar preenche a mesma nota nos 4
        # critérios (ex: tudo 0.9) — visto na prática com qwen2.5:7b. Sem
        # variância não há julgamento, então a nota perde peso.
        if hook == payoff == ctx == substance:
            quality_score -= FLAT_SCORE_PENALTY
            print(f"[Stage 2]   aviso #{i+1}: notas idênticas ({hook}), "
                  f"penalidade de {FLAT_SCORE_PENALTY} aplicada")

        candidates.append(ClipCandidate(
            candidate_id=f"cand_{i+1:02d}",
            start_sec=start_sec,
            end_sec=end_sec,
            duration_sec=round(duration_sec, 2),
            title=title_raw,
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
