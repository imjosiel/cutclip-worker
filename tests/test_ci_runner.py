import json

import ci_runner


def test_analyze_stage_uses_job_payload(monkeypatch):
    job = {
        "job_id": "proj-1",
        "video_url_or_path": "s3://bucket/uploads/owner/video.mp4",
        "duration_preset": "medium",
        "style_config": {"subtitle_color": "#00FF00", "title_cutout_enabled": True},
    }
    monkeypatch.setenv("CUTCLIP_JOB_JSON", json.dumps(job))
    analysis = {"job_id": "proj-1", "source_uri": "s3://bucket/x"}
    called = {}
    monkeypatch.setattr(ci_runner, "analyze_job", lambda value: analysis)
    monkeypatch.setattr(
        ci_runner,
        "publish_awaiting_titles",
        lambda value: called.setdefault("analysis", value),
    )

    ci_runner.run_analyze()

    assert called["analysis"] == analysis


def test_render_stage_reads_analysis_and_approved_titles(monkeypatch):
    monkeypatch.setenv("CUTCLIP_JOB_JSON", json.dumps({"job_id": "proj-1"}))
    analysis = {"job_id": "proj-1"}
    titles = {"cand_01": "Título aprovado"}
    rendered = {"job_id": "proj-1", "result_uri": "s3://bucket/result.json"}
    monkeypatch.setattr(ci_runner, "_read_analysis", lambda job_id: analysis)
    monkeypatch.setattr(ci_runner, "_read_approved_titles", lambda job_id: titles)
    monkeypatch.setattr(
        ci_runner,
        "render_approved_job",
        lambda analysis_arg, titles_arg: rendered
        if analysis_arg == analysis and titles_arg == titles
        else None,
    )
    completed = {}
    monkeypatch.setattr(
        ci_runner,
        "publish_completed",
        lambda value: completed.setdefault("rendered", value),
    )

    ci_runner.run_render()

    assert completed["rendered"] == rendered


def test_approved_titles_are_read_from_redis_without_waiting(monkeypatch):
    class FakeRedis:
        def get(self, key):
            assert key == "job:proj-1:title_overrides"
            return json.dumps({"cand_01": "Título"}).encode("utf-8")

    monkeypatch.setattr(ci_runner, "create_redis_client", FakeRedis)

    assert ci_runner._read_approved_titles("proj-1") == {"cand_01": "Título"}
