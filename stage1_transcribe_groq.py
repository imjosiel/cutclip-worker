"""Stage 1 na nuvem — transcrição via Groq Whisper (verbose_json com word
timestamps). O áudio é extraído uma vez em FLAC 16 kHz mono, fatiado em chunks
que cabem no limite de 25 MB do free tier, e cada chunk é transcrito
independentemente. Os timestamps são deslocados pelo início do chunk e a
sobreposição é descartada antes de montar o TranscriptArtifact.

Se qualquer chamada falhar, a exceção sobe e o chamador (stage1_transcribe)
cai para o faster-whisper local — o job não é lost nem fica com transcrição
parcial.
"""
import json
import math
import subprocess
import tempfile
from pathlib import Path

import config
from artifact_schemas import TranscriptArtifact, TranscriptSegment, WordTimestamp


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def _extract_audio_16k_mono(video_path: Path, dest: Path) -> None:
    _run([
        "ffmpeg", "-y", "-v", "error", "-i", str(video_path),
        "-vn", "-ac", "1", "-ar", "16000", "-c:a", "flac", str(dest),
    ])


def _cut_chunk(full_audio: Path, start: float, duration: float, dest: Path) -> None:
    # -ss depois de -i: decodifica desde o início, mas é exato em FLAC
    # (com -ss antes, o seek é por keyframe e pode errar alguns segundos).
    _run([
        "ffmpeg", "-y", "-v", "error", "-i", str(full_audio),
        "-ss", f"{start:.3f}", "-t", f"{duration:.3f}",
        "-c:a", "flac", str(dest),
    ])


def _word_obj(w: object) -> WordTimestamp | None:
    text = str(getattr(w, "word", "") or "").strip().upper()
    if not text:
        return None
    return WordTimestamp(
        word=text,
        start=float(getattr(w, "start", 0.0)),
        end=float(getattr(w, "end", getattr(w, "start", 0.0))),
        confidence=getattr(w, "confidence", None),
    )


def _group_segments(
    words: list[WordTimestamp], api_segments: list[object], offset: float, fallback_text: str,
) -> list[TranscriptSegment]:
    segments: list[TranscriptSegment] = []
    used = [False] * len(words)

    for idx, seg in enumerate(api_segments):
        seg_start = float(getattr(seg, "start", 0.0)) + offset
        seg_end = float(getattr(seg, "end", seg_start)) + offset
        in_seg: list[WordTimestamp] = []
        # Tolerância de 0.5s: timestamps de palavra e de segmento vêm de
        # alinhamentos diferentes e podem divergir um pouco.
        for i, w in enumerate(words):
            if used[i]:
                continue
            if w.start >= seg_start - 0.5 and w.start <= seg_end + 0.5:
                in_seg.append(w)
                used[i] = True
        if not in_seg:
            continue
        text = str(getattr(seg, "text", "") or "").strip() or fallback_text
        segments.append(TranscriptSegment(
            id=idx,
            start=min(w.start for w in in_seg),
            end=max(w.end for w in in_seg),
            text=text,
            words=in_seg,
        ))

    # Sem segmentos na resposta (ou palavras fora deles): agrupa por pausa.
    remaining = [w for i, w in enumerate(words) if not used[i]]
    if remaining and not segments:
        groups: list[list[WordTimestamp]] = []
        current: list[WordTimestamp] = []
        for w in remaining:
            if current and (w.start - current[-1].end) > 1.0:
                groups.append(current)
                current = []
            current.append(w)
        if current:
            groups.append(current)
        for idx, group in enumerate(groups):
            segments.append(TranscriptSegment(
                id=idx,
                start=group[0].start,
                end=group[-1].end,
                text=" ".join(w.word for w in group),
                words=group,
            ))

    # IDs sequenciais no artifact final (a numeração por chunk é reiniciada).
    for idx, seg in enumerate(segments):
        seg.id = idx
    return segments


def run_stage1_transcribe_groq(video_path: Path, artifacts_dir: Path, duration_sec: float) -> TranscriptArtifact:
    if not config.GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY não configurada (necessária com TRANSCRIBE_PROVIDER=groq).")

    artifacts_dir.mkdir(parents=True, exist_ok=True)

    from openai import OpenAI

    client = OpenAI(
        api_key=config.GROQ_API_KEY,
        base_url=config.GROQ_BASE_URL,
        timeout=config.GROQ_TRANSCRIBE_TIMEOUT_SEC,
        max_retries=3,
    )

    chunk_sec = max(10.0, config.GROQ_CHUNK_SEC)
    overlap = min(max(0.0, config.GROQ_CHUNK_OVERLAP_SEC), chunk_sec / 2.0)
    step = chunk_sec - overlap
    total_chunks = max(1, math.ceil(max(duration_sec - overlap, 0.0) / step))

    print(f"[Stage 1/Groq] Extraindo áudio 16 kHz mono de {video_path.name}...")
    with tempfile.TemporaryDirectory(prefix="cutclip-groq-") as tmp:
        tmpdir = Path(tmp)
        full_audio = tmpdir / "audio.flac"
        _extract_audio_16k_mono(video_path, full_audio)
        size_mb = full_audio.stat().st_size / (1024 * 1024)
        print(f"[Stage 1/Groq] Áudio extraído ({size_mb:.1f} MB). {total_chunks} chunk(s) de {chunk_sec:.0f}s.")

        all_segments: list[TranscriptSegment] = []
        language = "unknown"

        for n in range(total_chunks):
            start = n * step
            chunk_duration = min(chunk_sec, duration_sec - start)
            if chunk_duration <= 0:
                break
            chunk_path = tmpdir / f"chunk_{n:04d}.flac"
            _cut_chunk(full_audio, start, chunk_duration, chunk_path)
            chunk_mb = chunk_path.stat().st_size / (1024 * 1024)
            if chunk_mb > 24.0:
                raise RuntimeError(
                    f"Chunk {n+1} tem {chunk_mb:.1f} MB (limite do Groq free é 25 MB). "
                    "Reduza GROQ_CHUNK_SEC."
                )

            print(f"[Stage 1/Groq] Transcrevendo chunk {n+1}/{total_chunks} "
                  f"({start:.0f}s-{start + chunk_duration:.0f}s, {chunk_mb:.1f} MB)...")
            with open(chunk_path, "rb") as f:
                result = client.audio.transcriptions.create(
                    model=config.GROQ_TRANSCRIBE_MODEL,
                    file=f,
                    response_format="verbose_json",
                    timestamp_granularities=["word"],
                )

            if n == 0:
                language = str(getattr(result, "language", None) or "unknown")

            # Descarta a sobreposição: mantém só palavras que começam depois
            # do fim do chunk anterior (o começo do chunk atual + overlap).
            cutoff = start + overlap if n > 0 else 0.0
            words: list[WordTimestamp] = []
            raw_words = list(getattr(result, "words", None) or [])
            if not raw_words:
                for seg in getattr(result, "segments", None) or []:
                    raw_words.extend(list(getattr(seg, "words", None) or []))
            for w in raw_words:
                word = _word_obj(w)
                if word is None:
                    continue
                word.start += start
                word.end += start
                if word.start < cutoff:
                    continue
                words.append(word)
            words.sort(key=lambda w: w.start)

            if words:
                all_segments.extend(_group_segments(
                    words,
                    list(getattr(result, "segments", None) or []),
                    start,
                    str(getattr(result, "text", "") or ""),
                ))
            print(f"[Stage 1/Groq]   chunk {n+1}: {len(words)} palavra(s) aproveitada(s).")

    if not all_segments:
        raise RuntimeError("Nenhuma fala reconhecida pelo Groq. Verifique se o vídeo tem áudio com voz.")

    artifact = TranscriptArtifact(
        source_video_path=str(video_path),
        duration_sec=duration_sec,
        language=language,
        segments=all_segments,
    )
    transcript_json_path = artifacts_dir / "transcript.json"
    with open(transcript_json_path, "w", encoding="utf-8") as f:
        f.write(artifact.model_dump_json(indent=2))

    print(f"[Stage 1/Groq] Concluído! {len(all_segments)} segmentos extraídos "
          f"(idioma detectado: {language}).")
    return artifact
