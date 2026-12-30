"""Contratos da fila de jobs — compartilhados (em forma, não em código) com o
DTO da API NestJS que publica esses jobs no Redis."""
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class JobStatusEnum(str, Enum):
    QUEUED = "QUEUED"
    TRANSCRIBING = "TRANSCRIBING"
    ANALYZING = "ANALYZING"
    AWAITING_TITLES = "AWAITING_TITLES"
    TRACKING = "TRACKING"
    RENDERING = "RENDERING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class StyleConfig(BaseModel):
    subtitle_color: str = Field(default="#00FF00", pattern=r"^#[0-9A-Fa-f]{6}$")
    title_cutout_enabled: bool = True
    font_name: str = "Arial Black"
    vertical_position: int = 1620


class ClipDurationPreset(str, Enum):
    """Predefinições de duração-alvo do corte, no estilo OpusClip -- o
    usuário escolhe uma faixa no formulário, não segundos exatos. Os valores
    reais de cada uma (mínimo/ideal/máximo/sigma) vivem em
    clip_selection.DURATION_PRESETS."""
    SHORT = "short"  # <30s
    MEDIUM = "medium"  # 30-60s
    LONG = "long"  # 60-90s
    EXTENDED = "extended"  # 90s+


class CreateJobPayload(BaseModel):
    job_id: str
    video_url_or_path: str
    style_config: StyleConfig = Field(default_factory=StyleConfig)
    duration_preset: ClipDurationPreset = ClipDurationPreset.MEDIUM
    # None = usa EDITORIAL_FOCUS do ambiente; "" = seleção neutra;
    # qualquer outro texto = foco editorial deste job.
    editorial_focus: Optional[str] = None


class RenderedCut(BaseModel):
    title: str
    duration_sec: float
    score: int
    mp4_filename: str
    xml_filename: str
    # Fase 1: metadados pra UI (decomposição, justificativa, transcrição,
    # visual/capa). Opcionais pra compatibilidade com payloads antigos.
    candidate_id: Optional[str] = None
    reason: Optional[str] = None
    start_sec: Optional[float] = None
    end_sec: Optional[float] = None
    score_breakdown: Optional[Dict[str, float]] = None
    visual_score: Optional[float] = None
    scene_type: Optional[str] = None
    visual_reason: Optional[str] = None
    cover_filename: Optional[str] = None
    cover_timestamp_sec: Optional[float] = None
    transcript: Optional[str] = None
    words: Optional[List[Dict[str, Any]]] = None


class DraftCut(BaseModel):
    """Corte proposto na Stage 2, antes da renderização — a UI permite editar
    o título enquanto o worker espera aprovação."""
    candidate_id: str
    title: str
    duration_sec: float
    score: int
    # Fase 1: metadados pra UI (decomposição, justificativa, transcrição,
    # visual/capa). Opcionais pra compatibilidade com payloads antigos.
    reason: Optional[str] = None
    start_sec: Optional[float] = None
    end_sec: Optional[float] = None
    score_breakdown: Optional[Dict[str, float]] = None
    visual_score: Optional[float] = None
    scene_type: Optional[str] = None
    visual_reason: Optional[str] = None
    cover_filename: Optional[str] = None
    cover_timestamp_sec: Optional[float] = None
    transcript: Optional[str] = None
    words: Optional[List[Dict[str, Any]]] = None


class JobStatusProgressPayload(BaseModel):
    job_id: str
    status: JobStatusEnum
    progress_percent: float = Field(default=0.0, ge=0.0, le=100.0)
    cuts: Optional[List[RenderedCut]] = None
    drafts: Optional[List[DraftCut]] = None
    error_message: Optional[str] = None
