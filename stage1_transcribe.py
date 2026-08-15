import json
import os
import subprocess
from pathlib import Path

from artifact_schemas import TranscriptArtifact, TranscriptSegment, WordTimestamp


def run_stage1_transcribe(video_path: Path, artifacts_dir: Path) -> TranscriptArtifact:
    """Stage 1: produce a durable word-timestamp transcript artifact."""
    if not video_path.exists():
        raise FileNotFoundError(f"Source video does not exist: {video_path}")

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    transcript_json_path = artifacts_dir / "transcript.json"

    if transcript_json_path.exists():
        with transcript_json_path.open("r", encoding="utf-8") as f:
            return TranscriptArtifact(**json.load(f))

    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_entries", "format=duration", str(video_path),
    ]
    try:
        result = subprocess.check_output(cmd)
        duration_sec = float(json.loads(result).get("format", {}).get("duration", 0.0))
    except Exception as exc:
        raise RuntimeError(f"Unable to determine video duration with ffprobe: {exc}") from exc

    from faster_whisper import WhisperModel

    model_name = os.getenv("WHISPER_MODEL", "base")
    try:
        model = WhisperModel(model_name, device="cuda", compute_type="float16")
    except Exception as exc:
        print(f"[Stage 1] CUDA unavailable ({exc}); falling back to CPU int8.")
        model = WhisperModel(model_name, device="cpu", compute_type="int8")

    segments_raw, info = model.transcribe(
        str(video_path),
        word_timestamps=True,
        language=os.getenv("WHISPER_LANGUAGE", "pt"),
    )

    segments_list = []
    for idx, seg in enumerate(segments_raw):
        words_list = []
        for word in getattr(seg, "words", None) or []:
            text = word.word.strip()
            if not text or word.start is None or word.end is None:
                continue
            words_list.append(
                WordTimestamp(
                    word=text,
                    start=float(word.start),
                    end=float(word.end),
                    confidence=getattr(word, "probability", None),
                )
            )

        if words_list:
            segments_list.append(
                TranscriptSegment(
                    id=idx,
                    start=float(seg.start),
                    end=float(seg.end),
                    text=seg.text.strip(),
                    words=words_list,
                )
            )

    if not segments_list:
        raise RuntimeError("Faster-Whisper produced no timestamped words")

    artifact = TranscriptArtifact(
        source_video_path=str(video_path),
        duration_sec=duration_sec,
        language=getattr(info, "language", os.getenv("WHISPER_LANGUAGE", "pt")),
        segments=segments_list,
    )
    transcript_json_path.write_text(artifact.model_dump_json(indent=2), encoding="utf-8")
    print(f"[Stage 1] transcript.json saved with {len(segments_list)} segments.")
    return artifact
