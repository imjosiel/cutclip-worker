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
from pathlib import Path
from typing import Any, Dict, List, Optional

import config
from artifact_schemas import (
    CandidatePoolArtifact,
    ClipCandidate,
    TranscriptArtifact,
    WordTimestamp,
)

DURATION_TARGET_IDEAL_SEC = 42.0
DURATION_SIGMA_SEC = 25.0
WEIGHTS = {
    "context_independence": 0.25,
    "payoff_clarity": 0.25,
    "hook_strength": 0.25,
    "substance_density": 0.15,
    "duration_score": 0.10,
}
MAX_TEMPORAL_IOU = 0.40

_PROPOSE_CLIPS_TOOL = {
    "name": "propose_clips",
    "description": (
        "Propõe os melhores trechos autossuficientes de uma transcrição para "
        "virarem cortes curtos de vídeo vertical (TikTok/Shorts/Reels)."
    ),
    "input_schema": {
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


def _compute_duration_score(duration_sec: float) -> float:
    return math.exp(-((duration_sec - DURATION_TARGET_IDEAL_SEC) ** 2) / (2 * (DURATION_SIGMA_SEC ** 2)))


def _deduplicate_and_diversify(candidates: List[ClipCandidate], target_cut_count: int) -> List[ClipCandidate]:
    selected: List[ClipCandidate] = []
    for cand in candidates:
        if len(selected) >= target_cut_count:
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


def _call_llm(transcript: TranscriptArtifact, target_cut_count: int, client: Any) -> List[Dict[str, Any]]:
    transcript_text = _format_transcript_for_prompt(transcript)
    response = client.messages.create(
        model=config.LLM_MODEL,
        max_tokens=4096,
        tools=[_PROPOSE_CLIPS_TOOL],
        tool_choice={"type": "tool", "name": "propose_clips"},
        messages=[{
            "role": "user",
            "content": (
                f"Transcrição com timestamps em segundos, de um vídeo de "
                f"{transcript.duration_sec:.0f}s ({transcript.language}):\n\n"
                f"{transcript_text}\n\n"
                f"Identifique até {target_cut_count} trechos que funcionam sozinhos "
                "como cortes curtos: cada um precisa ter um gancho nos primeiros "
                "segundos, fazer sentido sem contexto externo, e fechar uma ideia "
                "(início e fim limpos). Não invente conteúdo fora da transcrição. "
                "start_sec e end_sec devem corresponder aos timestamps fornecidos."
            ),
        }],
    )

    tool_use = next((b for b in response.content if getattr(b, "type", None) == "tool_use"), None)
    if tool_use is None:
        raise RuntimeError("O modelo de seleção de cortes não retornou nenhuma proposta.")
    return tool_use.input.get("clips", [])


def select_clip_candidates(
    transcript: TranscriptArtifact,
    target_cut_count: int,
    artifacts_dir: Optional[Path] = None,
    client: Optional[Any] = None,
) -> CandidatePoolArtifact:
    if not transcript.segments:
        raise ValueError("Transcrição vazia — não é possível selecionar cortes sem fala reconhecida.")

    cache_path = artifacts_dir / "clip_candidates.json" if artifacts_dir else None
    if cache_path and cache_path.exists():
        print("[Stage 2] Artefato clip_candidates.json encontrado em cache. Recarregando...")
        with open(cache_path, "r", encoding="utf-8") as f:
            return CandidatePoolArtifact(**json.load(f))

    if client is None:
        if not config.ANTHROPIC_API_KEY:
            raise RuntimeError(
                "ANTHROPIC_API_KEY não configurada — necessária para o Stage 2 "
                "(seleção semântica de cortes) julgar a transcrição."
            )
        from anthropic import Anthropic
        client = Anthropic(api_key=config.ANTHROPIC_API_KEY)

    print(f"[Stage 2] Enviando transcrição ({len(transcript.segments)} segmentos) para julgamento por IA...")
    raw_clips = _call_llm(transcript, target_cut_count, client)

    candidates: List[ClipCandidate] = []
    for i, raw in enumerate(raw_clips):
        start_sec = max(0.0, float(raw["start_sec"]))
        end_sec = min(transcript.duration_sec, float(raw["end_sec"]))
        duration_sec = end_sec - start_sec

        if duration_sec < config.TARGET_CLIP_MIN_SEC or duration_sec > config.TARGET_CLIP_MAX_SEC:
            continue

        words = _collect_words_in_range(transcript, start_sec, end_sec)
        if not words:
            continue

        hook = float(raw["hook_strength"])
        payoff = float(raw["payoff_clarity"])
        ctx = float(raw["context_independence"])
        substance = float(raw["substance_density"])
        dur_score = _compute_duration_score(duration_sec)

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

    candidates.sort(key=lambda c: c.quality_score, reverse=True)
    final_candidates = _deduplicate_and_diversify(candidates, target_cut_count)

    artifact = CandidatePoolArtifact(
        source_video_path=transcript.source_video_path,
        candidates=final_candidates,
    )

    if cache_path:
        with open(cache_path, "w", encoding="utf-8") as f:
            f.write(artifact.model_dump_json(indent=2))

    print(f"[Stage 2] Concluído! {len(final_candidates)} cortes selecionados e julgados por IA.")
    return artifact
