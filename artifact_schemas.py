"""Modelos internos da pipeline — cada estágio lê/escreve esses artefatos,
o que permite cache em disco e retomar de onde parou."""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# --- 1. TRANSCRIÇÃO ---
class WordTimestamp(BaseModel):
    word: str
    start: float
    end: float
    confidence: Optional[float] = None


class TranscriptSegment(BaseModel):
    id: int
    start: float
    end: float
    text: str
    words: List[WordTimestamp] = Field(default_factory=list)


class TranscriptArtifact(BaseModel):
    source_video_path: str
    duration_sec: float
    language: str
    segments: List[TranscriptSegment] = Field(default_factory=list)


# --- 2. SELEÇÃO DE CORTES (julgados por LLM) ---
class ClipCandidate(BaseModel):
    candidate_id: str
    start_sec: float
    end_sec: float
    duration_sec: float
    title: str
    reason: str
    hook_strength: float = Field(ge=0.0, le=1.0)
    payoff_clarity: float = Field(ge=0.0, le=1.0)
    context_independence: float = Field(ge=0.0, le=1.0)
    substance_density: float = Field(ge=0.0, le=1.0)
    quality_score: float = Field(ge=0.0, le=1.0)
    words: List[WordTimestamp] = Field(default_factory=list)
    # Stage 2.5 (visual_scoring): preenchidos quando o modelo de visão roda.
    visual_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    scene_type: Optional[str] = None
    visual_reason: Optional[str] = None
    cover_timestamp_sec: Optional[float] = None
    cover_path: Optional[str] = None
    # Nome do arquivo da capa no storage (04_capas/<candidate_id>.jpg),
    # preenchido no upload cloud; cover_path é só o caminho local efêmero.
    cover_filename: Optional[str] = None


def cut_metadata(candidate: "ClipCandidate") -> Dict[str, Any]:
    """Metadados do corte publicados pra API/UI (Fase 1): decomposição da
    nota, justificativa, trecho no original, transcrição e visual.
    Palavras com tempo relativo ao início do corte (base do .srt)."""
    words = [
        {
            "word": w.word,
            "start": round(max(0.0, w.start - candidate.start_sec), 3),
            "end": round(max(0.0, w.end - candidate.start_sec), 3),
        }
        for w in candidate.words
    ]
    return {
        "candidate_id": candidate.candidate_id,
        "reason": candidate.reason,
        "start_sec": candidate.start_sec,
        "end_sec": candidate.end_sec,
        "score_breakdown": {
            "hook": candidate.hook_strength,
            "context": candidate.context_independence,
            "substance": candidate.substance_density,
            "payoff": candidate.payoff_clarity,
        },
        "visual_score": candidate.visual_score,
        "scene_type": candidate.scene_type,
        "visual_reason": candidate.visual_reason,
        "cover_filename": candidate.cover_filename,
        "cover_timestamp_sec": candidate.cover_timestamp_sec,
        "transcript": " ".join(w["word"] for w in words).strip(),
        "words": words,
    }


class CandidatePoolArtifact(BaseModel):
    source_video_path: str
    candidates: List[ClipCandidate] = Field(default_factory=list)


# --- 3. RASTREAMENTO VISUAL & CÂMERA VIRTUAL ---
class SubjectBoundingBox(BaseModel):
    class_id: int = 0
    confidence: float
    bbox: List[float]
    center_x: float
    center_y: float


class FrameTrackingData(BaseModel):
    frame_index: int
    timestamp_sec: float
    detected_subjects: List[SubjectBoundingBox] = Field(default_factory=list)
    primary_subject_center_x: Optional[float] = None


class TrackingArtifact(BaseModel):
    candidate_id: str
    fps: float
    total_frames: int
    frames: List[FrameTrackingData] = Field(default_factory=list)


class CameraKeyframe(BaseModel):
    timestamp_sec: float
    crop_center_x: float
    crop_center_y: float
    crop_width: float
    crop_height: float
    zoom_factor: float = 1.0


class EditCompositionArtifact(BaseModel):
    candidate_id: str
    title: str
    subtitle_style: Dict[str, Any] = Field(default_factory=dict)
    camera_keyframes: List[CameraKeyframe] = Field(default_factory=list)
    fps: float
    output_mp4_filename: str
    output_xml_filename: str
