from enum import Enum
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field

class JobStatusEnum(str, Enum):
    QUEUED = "QUEUED"
    TRANSCRIBING = "TRANSCRIBING"
    TRACKING = "TRACKING"
    RENDERING = "RENDERING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"

class PositionConfig(BaseModel):
    x: float = Field(default=0.5, ge=0.0, le=1.0)
    y: float = Field(default=0.72, ge=0.0, le=1.0)
    anchor: str = "center"

class CaptionStyleConfig(BaseModel):
    enabled: bool = True
    active_color: str = Field(default="#00FF00", pattern=r"^#[0-9A-Fa-f]{6}$")
    font: str = "Arial Black"
    font_size: int = Field(default=70, ge=8, le=200)
    words_per_phrase: int = Field(default=4, ge=1, le=12)
    position: PositionConfig = Field(default_factory=PositionConfig)

class TitleStyleConfig(BaseModel):
    enabled: bool = True
    mode: str = Field(default="all", pattern=r"^(all|top_n|none)$")
    top_n: int = Field(default=5, ge=1, le=50)
    font: str = "Arial Black"
    font_size: int = Field(default=48, ge=8, le=200)
    duration: float = Field(default=3.5, ge=0.1, le=30.0)
    position: PositionConfig = Field(default_factory=lambda: PositionConfig(y=0.18))
    video_through_text: bool = True

class LanguageConfig(BaseModel):
    captions: str = Field(default="source", pattern=r"^(source|[a-z]{2,3}(?:-[A-Z]{2})?)$")
    title: str = Field(default="source", pattern=r"^(source|[a-z]{2,3}(?:-[A-Z]{2})?)$")

class StyleConfig(BaseModel):
    language: LanguageConfig = Field(default_factory=LanguageConfig)
    captions: CaptionStyleConfig = Field(default_factory=CaptionStyleConfig)
    title: TitleStyleConfig = Field(default_factory=TitleStyleConfig)

class CreateJobPayload(BaseModel):
    job_id: str
    video_url_or_path: str
    target_cut_count: int = Field(default=10, ge=1, le=50)
    style_config: StyleConfig = Field(default_factory=StyleConfig)

class JobStatusProgressPayload(BaseModel):
    job_id: str
    status: JobStatusEnum
    progress_percent: float = Field(default=0.0, ge=0.0, le=100.0)
    result_mp4_urls: Optional[List[str]] = None
    result_xml_urls: Optional[List[str]] = None
    result_cuts: Optional[List[Dict[str, Any]]] = None
    error_message: Optional[str] = None
