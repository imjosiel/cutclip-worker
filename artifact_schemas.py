from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
from enum import Enum

# --- 1. TRANSCRIPT ARTIFACT SCHEMAS ---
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
    language: str = "pt"
    segments: List[TranscriptSegment] = Field(default_factory=list)


# --- 2. SENTENCE & NARRATIVE SCHEMAS ---
class Sentence(BaseModel):
    id: int
    start_sec: float
    end_sec: float
    text: str
    is_question: bool = False
    is_exclamation: bool = False
    words: List[WordTimestamp] = Field(default_factory=list)


# --- 3. LLM JUDGMENT & RANKING POLICY SCHEMAS ---
class CandidateJudgment(BaseModel):
    candidate_id: str
    is_clip_worthy: bool = True
    hook_strength: float = Field(default=0.8, ge=0.0, le=1.0)
    context_independence: float = Field(default=0.8, ge=0.0, le=1.0)
    narrative_coherence: float = Field(default=0.8, ge=0.0, le=1.0)
    substance_density: float = Field(default=0.8, ge=0.0, le=1.0)
    payoff_clarity: float = Field(default=0.8, ge=0.0, le=1.0)
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    needs_more_context_before: bool = False
    needs_more_context_after: bool = False
    reason: str = "Unidade narrativa coerente com contexto e fechamento."

class CandidateJudgmentsArtifact(BaseModel):
    source_video_path: str
    judgments: List[CandidateJudgment] = Field(default_factory=list)

class RankingPolicyConfig(BaseModel):
    policy_name: str = "default_balanced_v1"
    weights: Dict[str, float] = Field(default_factory=lambda: {
        "context_independence": 0.25,
        "payoff_clarity": 0.25,
        "hook_strength": 0.25,
        "substance_density": 0.15,
        "duration_score": 0.10
    })
    target_ideal_sec: float = 42.0
    sigma_sec: float = 25.0
    max_temporal_iou: float = 0.40


# --- 4. CANDIDATE & RANKING ARTIFACT SCHEMAS ---
class ContentCandidate(BaseModel):
    candidate_id: str
    start_sec: float
    end_sec: float
    duration_sec: float
    title: str
    summary: str
    candidate_quality_score: float = Field(ge=0.0, le=1.0)
    metrics: Dict[str, Any] = Field(default_factory=dict)
    reasons: List[str] = Field(default_factory=list)
    words: List[WordTimestamp] = Field(default_factory=list)

class CandidatePoolArtifact(BaseModel):
    source_video_path: str
    candidates: List[ContentCandidate] = Field(default_factory=list)


# --- 5. TRACKING & EDIT COMPOSITION ARTIFACT SCHEMAS ---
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
    output_mp4_filename: str
    output_xml_filename: str
