import pytest
from pydantic import ValidationError
from schemas import CreateJobPayload, StyleConfig, JobStatusProgressPayload, JobStatusEnum

def test_valid_create_job_payload():
    data = {
        "job_id": "123e4567-e89b-12d3-a456-426614174000",
        "video_url_or_path": "c:/videos/sermao.mkv",
        "target_cut_count": 5,
        "style_config": {
            "subtitle_color": "#00FF00",
            "title_cutout_enabled": True
        }
    }
    payload = CreateJobPayload(**data)
    assert payload.job_id == "123e4567-e89b-12d3-a456-426614174000"
    assert payload.target_cut_count == 5
    assert payload.style_config.subtitle_color == "#00FF00"

def test_invalid_subtitle_color_fails_contract():
    data = {
        "job_id": "123",
        "video_url_or_path": "sermao.mkv",
        "style_config": {
            "subtitle_color": "INVALID_COLOR"
        }
    }
    with pytest.raises(ValidationError):
        CreateJobPayload(**data)

def test_job_status_progress_payload():
    payload = JobStatusProgressPayload(
        job_id="123",
        status=JobStatusEnum.RENDERING,
        progress_percent=45.5
    )
    assert payload.status == JobStatusEnum.RENDERING
    assert payload.progress_percent == 45.5
