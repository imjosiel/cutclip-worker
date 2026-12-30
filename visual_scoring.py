"""Stage 2.5 (opcional): nota visual + capa escolhida pelo modelo de visão.

A seleção da Stage 2 é cega — julga só a transcrição. Aqui extraímos 3
frames de cada candidato (15%/50%/85% do corte) e pedimos ao modelo
multimodal (Nemotron VL na NVIDIA ou no OpenRouter) uma nota visual por
candidato e qual frame serve de capa. A nota visual entra com peso
VISUAL_WEIGHT na quality_score e a lista é reordenada.

Tudo aqui é não-fatal: qualquer falha (sem ffmpeg, provedor fora, resposta
quebrada) devolve o pool intacto. Desliga com VISUAL_SCORING=off.
"""
import base64
import json
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import config
from artifact_schemas import CandidatePoolArtifact, ClipCandidate

VISUAL_WEIGHT = 0.20
FRAME_FRACTIONS = (0.15, 0.50, 0.85)
# Teto de candidatos por chamada: 3 imagens cada, payload continua leve.
MAX_CANDIDATES_PER_CALL = 12

_TOOL = {
    "type": "function",
    "function": {
        "name": "score_visuals",
        "description": "Nota visual e frame de capa por candidato",
        "parameters": {
            "type": "object",
            "properties": {
                "results": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "candidate_id": {"type": "string"},
                            "visual_score": {"type": "number", "minimum": 0, "maximum": 1},
                            "cover_frame": {"type": "integer", "minimum": 0, "maximum": 2},
                            "scene_type": {"type": "string"},
                            "visual_reason": {"type": "string"},
                        },
                        "required": ["candidate_id", "visual_score", "cover_frame",
                                     "scene_type", "visual_reason"],
                    },
                }
            },
            "required": ["results"],
        },
    },
}

_PROMPT = (
    "Você avalia cortes de vídeo vertical (sermão/palestra) só pela imagem. "
    "Para cada candidato, você recebe 3 frames em ordem (início, meio, fim do "
    "corte), precedidos pelo candidate_id e título. Dê visual_score de 0 a 1 "
    "considerando: expressão e energia de quem fala, gesto, contato visual "
    "com a câmera, enquadramento (rosto visível e bem posicionado) e se a "
    "imagem prende atenção num feed. Penalize forte: slide/tela parada, "
    "pessoa de costas ou fora de quadro, imagem escura ou borrada, plateia "
    "sem foco. Notas diferentes por candidato conforme o mérito real. "
    "cover_frame é o índice (0, 1 ou 2) do frame que melhor serve de capa: "
    "rosto visível, expressão marcante, sem piscada e sem texto por cima. "
    "scene_type em uma palavra (ex: pregador, slide, plateia, louvor, outro). "
    "visual_reason em uma frase curta em português."
)


def _extract_frame(video_path: Path, at_sec: float, out_path: Path) -> bool:
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-ss", f"{at_sec:.2f}", "-i", str(video_path),
        "-frames:v", "1", "-vf", "scale=360:-2", "-q:v", "4", str(out_path),
    ]
    try:
        subprocess.run(cmd, check=True, timeout=60, capture_output=True)
    except (subprocess.SubprocessError, OSError):
        return False
    return out_path.exists() and out_path.stat().st_size > 0


def _frame_timestamps(candidate: ClipCandidate) -> List[float]:
    span = max(0.0, candidate.end_sec - candidate.start_sec)
    return [round(candidate.start_sec + span * f, 2) for f in FRAME_FRACTIONS]


def _build_client() -> Tuple[Any, str, Dict[str, Any]]:
    """Cliente do modelo de visão: o principal configurado já é o Nemotron
    VL (NVIDIA ou OpenRouter). Sem base_url, não há como chamar."""
    if config.LLM_PROVIDER != "openai_compatible" or not config.LLM_BASE_URL:
        raise RuntimeError("VISUAL_SCORING requer LLM_PROVIDER=openai_compatible com LLM_BASE_URL")
    from openai import OpenAI
    client = OpenAI(api_key=config.LLM_API_KEY or "not-needed",
                    base_url=config.LLM_BASE_URL, timeout=config.LLM_TIMEOUT_SEC)
    return client, config.LLM_MODEL, config.LLM_EXTRA_BODY


def _call_vision(client: Any, model: str, extra_body: Dict[str, Any],
                 content: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    response = client.chat.completions.create(
        model=model, max_tokens=4096, temperature=0.2,
        tools=[_TOOL], tool_choice={"type": "function", "function": {"name": "score_visuals"}},
        messages=[{"role": "user", "content": content}],
        extra_body=extra_body,
    )
    tool_calls = response.choices[0].message.tool_calls
    if not tool_calls:
        raise RuntimeError("modelo de visão não retornou tool-call")
    return json.loads(tool_calls[0].function.arguments).get("results", [])


def apply_visual_scores(
    pool: CandidatePoolArtifact,
    video_path: Path,
    artifacts_dir: Path,
    client: Optional[Any] = None,
    model: Optional[str] = None,
    extra_body: Optional[Dict[str, Any]] = None,
    extract_frame: Callable[[Path, float, Path], bool] = _extract_frame,
) -> CandidatePoolArtifact:
    """Anota visual_score/cover em cada candidato e reordena o pool.
    Não-fatal: em qualquer falha, devolve o pool como veio."""
    if getattr(config, "VISUAL_SCORING", "auto") == "off" or not pool.candidates:
        return pool
    cache_path = Path(artifacts_dir) / "visual_scores.json"
    frames_dir = Path(artifacts_dir) / "visual_frames"
    covers_dir = Path(artifacts_dir) / "covers"
    try:
        results = _load_or_call(pool, Path(video_path), cache_path, frames_dir,
                                client, model, extra_body, extract_frame)
    except Exception as e:
        print(f"[Stage 2.5] aviso: nota visual pulada ({type(e).__name__}: {e}); "
              "mantendo ordem da Stage 2.")
        return pool

    by_id = {r.get("candidate_id"): r for r in results}
    scored = 0
    for cand in pool.candidates:
        r = by_id.get(cand.candidate_id)
        if not r:
            continue
        try:
            visual = min(1.0, max(0.0, float(r["visual_score"])))
            cover_idx = min(2, max(0, int(r["cover_frame"])))
        except (KeyError, TypeError, ValueError):
            continue
        cand.visual_score = round(visual, 3)
        cand.scene_type = str(r.get("scene_type", ""))[:40] or None
        cand.visual_reason = str(r.get("visual_reason", ""))[:300] or None
        cand.cover_timestamp_sec = _frame_timestamps(cand)[cover_idx]
        cand.quality_score = round(
            min(1.0, max(0.0, cand.quality_score * (1 - VISUAL_WEIGHT) + visual * VISUAL_WEIGHT)), 3)
        scored += 1
        # Capa em resolução maior que o frame de avaliação.
        covers_dir.mkdir(parents=True, exist_ok=True)
        cover_path = covers_dir / f"{cand.candidate_id}.jpg"
        if extract_frame(Path(video_path), cand.cover_timestamp_sec, cover_path):
            cand.cover_path = str(cover_path)

    if scored:
        pool.candidates.sort(key=lambda c: c.quality_score, reverse=True)
        print(f"[Stage 2.5] Nota visual aplicada a {scored}/{len(pool.candidates)} "
              f"candidatos (peso {VISUAL_WEIGHT:.0%}); pool reordenado.")
    return pool


def _load_or_call(pool, video_path, cache_path, frames_dir,
                  client, model, extra_body, extract_frame):
    if cache_path.exists():
        print(f"[Stage 2.5] Artefato {cache_path.name} encontrado em cache. Recarregando...")
        return json.loads(cache_path.read_text(encoding="utf-8"))

    if client is None:
        client, model, extra_body = _build_client()
    frames_dir.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, Any]] = []
    candidates = pool.candidates[:MAX_CANDIDATES_PER_CALL]
    content: List[Dict[str, Any]] = [{"type": "text", "text": _PROMPT}]
    sent = 0
    for cand in candidates:
        images = []
        for idx, ts in enumerate(_frame_timestamps(cand)):
            frame_path = frames_dir / f"{cand.candidate_id}_{idx}.jpg"
            if extract_frame(video_path, ts, frame_path):
                b64 = base64.b64encode(frame_path.read_bytes()).decode()
                images.append({"type": "image_url",
                               "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        if not images:
            continue
        content.append({"type": "text",
                        "text": f"Candidato {cand.candidate_id} — título: {cand.title}"})
        content.extend(images)
        sent += 1
    if not sent:
        raise RuntimeError("nenhum frame extraído (ffmpeg indisponível ou vídeo ilegível)")

    print(f"[Stage 2.5] Avaliando imagem de {sent} candidatos com {model}...")
    try:
        results = _call_vision(client, model, extra_body or {}, content)
    except Exception as e:
        # Ex. visto em 2026-12-30: NVIDIA devolveu 503 "content safety
        # screening is temporarily unavailable" pra entrada com imagem.
        # O reserva (OpenRouter, mesmo modelo VL) cobre esse buraco.
        if not (config.LLM_FALLBACK_BASE_URL and config.LLM_FALLBACK_MODEL):
            raise
        print(f"[Stage 2.5] Principal falhou ({type(e).__name__}: {str(e)[:160]}); "
              f"tentando reserva {config.LLM_FALLBACK_MODEL}...")
        from openai import OpenAI
        fallback = OpenAI(api_key=config.LLM_FALLBACK_API_KEY or "not-needed",
                          base_url=config.LLM_FALLBACK_BASE_URL,
                          timeout=config.LLM_TIMEOUT_SEC)
        results = _call_vision(fallback, config.LLM_FALLBACK_MODEL,
                               config.LLM_FALLBACK_EXTRA_BODY, content)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return results
