import pytest
import json
from unittest.mock import MagicMock
from schemas import CreateJobPayload, JobStatusEnum
from worker import process_job

def test_process_job_publishes_valid_progress_payloads():
    mock_redis = MagicMock()
    
    payload = CreateJobPayload(
        job_id="test-job-777",
        video_url_or_path="c:/videos/test.mkv",
        target_cut_count=3
    )
    
    process_job(mock_redis, payload)
    
    # Verify set and publish were called for progress events
    assert mock_redis.set.call_count >= 5
    assert mock_redis.publish.call_count >= 5
    
    # Inspect final COMPLETED call
    last_call_args = mock_redis.publish.call_args_list[-1]
    channel = last_call_args[0][0]
    data = json.loads(last_call_args[0][1])
    
    assert channel == "opusclip:events:test-job-777"
    assert data["status"] == "COMPLETED"
    assert data["progress_percent"] == 100.0
