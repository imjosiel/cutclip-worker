import json
from unittest.mock import MagicMock, patch

from schemas import CreateJobPayload
from worker import process_job


def _payload():
    return CreateJobPayload(job_id="test-job-777", video_url_or_path="/videos/test.mkv", target_cut_count=3)


def test_process_job_publishes_completed_with_cuts_on_success():
    mock_redis = MagicMock()
    fake_cuts = [{"title": "Corte 1", "duration_sec": 20.0, "score": 91, "mp4_filename": "a.mp4", "xml_filename": "a.xml"}]

    with patch("worker.run_pipeline", return_value=fake_cuts) as mock_pipeline:
        process_job(mock_redis, _payload())

    mock_pipeline.assert_called_once()
    assert mock_redis.publish.call_count >= 2

    last_call_args = mock_redis.publish.call_args_list[-1]
    channel = last_call_args[0][0]
    data = json.loads(last_call_args[0][1])

    assert channel == "opusclip:events:test-job-777"
    assert data["status"] == "COMPLETED"
    assert data["progress_percent"] == 100.0
    assert data["cuts"][0]["title"] == "Corte 1"
    assert data["error_message"] is None


def test_process_job_publishes_failed_when_pipeline_raises():
    mock_redis = MagicMock()

    with patch("worker.run_pipeline", side_effect=RuntimeError("Nenhuma fala reconhecida")):
        process_job(mock_redis, _payload())

    last_call_args = mock_redis.publish.call_args_list[-1]
    data = json.loads(last_call_args[0][1])

    assert data["status"] == "FAILED"
    assert data["error_message"] == "Nenhuma fala reconhecida"
    assert data["cuts"] is None
