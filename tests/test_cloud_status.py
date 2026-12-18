import json
from unittest.mock import MagicMock, Mock

import cloud_status
from schemas import JobStatusEnum


def test_cloud_status_uses_current_redis_set_and_publish_contract():
    redis = MagicMock()

    cloud_status.publish_status(
        "job-1",
        JobStatusEnum.AWAITING_TITLES,
        40.0,
        drafts=[{
            "candidate_id": "cand_01",
            "title": "Título",
            "duration_sec": 30.0,
            "score": 90,
        }],
        client=redis,
    )

    status_key = redis.set.call_args.args[0]
    serialized = redis.set.call_args.args[1]
    assert status_key == "job:job-1:status"
    assert json.loads(serialized)["status"] == "AWAITING_TITLES"
    redis.publish.assert_called_once_with("opusclip:events:job-1", serialized)


def test_failed_publication_is_best_effort(monkeypatch):
    monkeypatch.setattr(
        cloud_status,
        "publish_status",
        Mock(side_effect=ConnectionError("Redis indisponível")),
    )

    original = RuntimeError("falha original")
    cloud_status.try_publish_failed("job-1", original)
