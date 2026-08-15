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

class StyleConfig(BaseModel):
    subtitle_color: str = Field(default="#00FF00", pattern=r"^#[0-9A-Fa-f]{6}$")
    title_cutout_enabled: bool = True
    font_name: str = "Arial Black"
    vertical_position: int = 1620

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
