import os
import json
import subprocess
from pathlib import Path
from artifact_schemas import TranscriptArtifact, TranscriptSegment, WordTimestamp

def run_stage1_transcribe(video_path: Path, artifacts_dir: Path) -> TranscriptArtifact:
    """
    Stage 1 — Fast Audio Indexing:
    Transcreve o áudio do vídeo via Faster-Whisper com timestamps palavra-por-palavra
    e salva o artefato transcript.json.
    """
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    transcript_json_path = artifacts_dir / "transcript.json"

    # Se o artefato já existe no cache, recarrega para evitar recomputação
    if transcript_json_path.exists():
        print(f"[Stage 1] Artefato transcript.json encontrado em cache. Recarregando...")
        with open(transcript_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return TranscriptArtifact(**data)

    print(f"[Stage 1] Transcrevendo áudio do vídeo: {video_path.name}...")

    # Inspeciona duração via ffprobe
    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_entries", "format=duration", str(video_path)
    ]
    try:
        res = subprocess.check_output(cmd)
        duration_sec = float(json.loads(res).get("format", {}).get("duration", 60.0))
    except Exception:
        duration_sec = 60.0

    segments_list = []
    try:
        from faster_whisper import WhisperModel
        try:
            model = WhisperModel("base", device="cuda", compute_type="float16")
        except Exception:
            print("[Stage 1] CUDA indisponível, utilizando Faster-Whisper na CPU (int8)...")
            model = WhisperModel("base", device="cpu", compute_type="int8")

        segments_raw, info = model.transcribe(str(video_path), word_timestamps=True, language="pt")

        for idx, seg in enumerate(segments_raw):
            words_list = []
            if hasattr(seg, "words") and seg.words:
                for w in seg.words:
                    w_text = w.word.strip().upper()
                    if w_text:
                        words_list.append(WordTimestamp(
                            word=w_text,
                            start=float(w.start),
                            end=float(w.end),
                            confidence=getattr(w, "probability", 1.0)
                        ))
            if words_list:
                segments_list.append(TranscriptSegment(
                    id=idx,
                    start=float(seg.start),
                    end=float(seg.end),
                    text=seg.text.strip(),
                    words=words_list
                ))
    except Exception as e:
        print(f"[!] Erro no Faster-Whisper: {e}")

    artifact = TranscriptArtifact(
        source_video_path=str(video_path),
        duration_sec=duration_sec,
        language="pt",
        segments=segments_list
    )

    # Dupa o artefato no formato JSON
    with open(transcript_json_path, "w", encoding="utf-8") as f:
        f.write(artifact.model_dump_json(indent=2))

    print(f"[Stage 1] Concluído! transcript.json salvo ({len(segments_list)} segmentos extraídos).")
    return artifact
