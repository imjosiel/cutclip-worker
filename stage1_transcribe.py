"""Stage 1 — Transcrição rápida do áudio via Faster-Whisper, com timestamps
palavra-por-palavra. Detecta o idioma automaticamente (não força português) —
o produto é genérico, não específico de um idioma ou tipo de conteúdo.

Diferente da versão anterior: se a transcrição falhar, o erro é propagado
(`raise`), nunca engolido. Um vídeo sem fala reconhecida é um job que falhou,
não um job "concluído com zero cortes" — fingir sucesso é o que fazia a
legenda virar o nome do arquivo lá na frente, no Stage 4.
"""
import json
import subprocess
from pathlib import Path

import config
from artifact_schemas import TranscriptArtifact, TranscriptSegment, WordTimestamp


def _probe_duration_sec(video_path: Path) -> float:
    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_entries", "format=duration", str(video_path),
    ]
    res = subprocess.check_output(cmd)
    duration = json.loads(res).get("format", {}).get("duration")
    if duration is None:
        raise RuntimeError(f"ffprobe não conseguiu ler a duração de {video_path}.")
    return float(duration)


def _load_whisper_model():
    from faster_whisper import WhisperModel

    if config.WHISPER_DEVICE == "cpu":
        return WhisperModel(config.WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")
    if config.WHISPER_DEVICE == "cuda":
        return WhisperModel(config.WHISPER_MODEL_SIZE, device="cuda", compute_type="float16")

    try:
        return WhisperModel(config.WHISPER_MODEL_SIZE, device="cuda", compute_type="float16")
    except Exception:
        print("[Stage 1] CUDA indisponível, utilizando Faster-Whisper na CPU (int8)...")
        return WhisperModel(config.WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")


def run_stage1_transcribe(video_path: Path, artifacts_dir: Path) -> TranscriptArtifact:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    transcript_json_path = artifacts_dir / "transcript.json"

    if transcript_json_path.exists():
        print("[Stage 1] Artefato transcript.json encontrado em cache. Recarregando...")
        with open(transcript_json_path, "r", encoding="utf-8") as f:
            return TranscriptArtifact(**json.load(f))

    print(f"[Stage 1] Transcrevendo áudio do vídeo: {video_path.name}...")
    duration_sec = _probe_duration_sec(video_path)

    model = _load_whisper_model()
    segments_raw, info = model.transcribe(str(video_path), word_timestamps=True)

    segments_list = []
    for idx, seg in enumerate(segments_raw):
        words_list = []
        for w in getattr(seg, "words", None) or []:
            w_text = w.word.strip().upper()
            if not w_text:
                continue
            words_list.append(WordTimestamp(
                word=w_text,
                start=float(w.start),
                end=float(w.end),
                confidence=getattr(w, "probability", None),
            ))
        if words_list:
            segments_list.append(TranscriptSegment(
                id=idx,
                start=float(seg.start),
                end=float(seg.end),
                text=seg.text.strip(),
                words=words_list,
            ))

    if not segments_list:
        raise RuntimeError(
            f"Nenhuma fala reconhecida em {video_path.name}. "
            "Verifique se o vídeo tem áudio com voz audível."
        )

    artifact = TranscriptArtifact(
        source_video_path=str(video_path),
        duration_sec=duration_sec,
        language=getattr(info, "language", None) or "unknown",
        segments=segments_list,
    )

    with open(transcript_json_path, "w", encoding="utf-8") as f:
        f.write(artifact.model_dump_json(indent=2))

    print(f"[Stage 1] Concluído! {len(segments_list)} segmentos extraídos "
          f"(idioma detectado: {artifact.language}).")
    return artifact
