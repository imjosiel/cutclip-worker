import asyncio
import copy
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

import config
import workflow
from artifact_schemas import CandidatePoolArtifact, ClipCandidate
from schemas import JobStatusEnum
from storage import candidate_pool_key, result_key


def _pool(title="Título original"):
    return CandidatePoolArtifact(
        source_video_path="s3://source-bucket/input.mp4",
        candidates=[
            ClipCandidate(
                candidate_id="cand_01",
                start_sec=1.0,
                end_sec=31.0,
                duration_sec=30.0,
                title=title,
                reason="Gancho e fechamento",
                hook_strength=0.9,
                payoff_clarity=0.9,
                context_independence=0.9,
                substance_density=0.9,
                quality_score=0.91,
                words=[],
            )
        ],
    )


def _analysis():
    return {
        "job_id": "job-1",
        "source_uri": "s3://source-bucket/input.mp4",
        "candidate_pool_uri": "s3://output-bucket/projects/job-1/artifacts/candidate_pool.json",
        "duration_preset": "medium",
        "candidate_count": 1,
    }


def _rendered():
    return {
        "job_id": "job-1",
        "result_uri": "s3://output-bucket/projects/job-1/result.json",
        "zip_uri": "s3://output-bucket/projects/job-1/cutclip-job-1.zip",
        "cut_count": 1,
    }


def _job():
    return {
        "job_id": "job-1",
        "video_url_or_path": "s3://source-bucket/input.mp4",
        "style_config": {"subtitle_color": "#00FF00"},
        "duration_preset": "medium",
    }


class FakeContext:
    def __init__(self, results, approval=None):
        self.results = results
        self.approval = approval
        self.calls = []

    async def step(self, name, fn, *args):
        self.calls.append((name, args))
        for arg in args:
            json.dumps(arg)  # o estado do flow precisa ser JSON serializável
        result = self.results[name]
        return copy.deepcopy(result)

    async def wait_for_signal(self, channel):
        self.calls.append(("signal", channel))
        return self.approval


def test_process_video_contract_orders_steps_and_keeps_state_small():
    approval = {"job_id": "job-1", "titles": {"cand_01": "Título aprovado"}}
    ctx = FakeContext(
        {
            "analyze": _analysis(),
            "publish_awaiting_titles": {"draft_count": 1},
            "render": _rendered(),
            "publish_completed": {"job_id": "job-1", "status": "COMPLETED"},
        },
        approval,
    )

    result = asyncio.run(workflow._process_video(ctx, _job()))

    assert [call[0] for call in ctx.calls] == [
        "analyze",
        "publish_awaiting_titles",
        "signal",
        "render",
        "publish_completed",
    ]
    assert ctx.calls[2] == ("signal", "titles-approved")
    render_titles = ctx.calls[3][1][1]
    assert render_titles == {"cand_01": "Título aprovado"}
    assert "__job_id__" not in render_titles
    assert "candidates" not in ctx.calls[3][1][0]
    assert result == {
        "job_id": "job-1",
        "status": "COMPLETED",
        "result_uri": _rendered()["result_uri"],
        "zip_uri": _rendered()["zip_uri"],
        "cut_count": 1,
    }


class ReplayContext:
    """Simula resultados duráveis de steps entre duas instâncias do flow."""

    def __init__(self, cache, handlers):
        self.cache = cache
        self.handlers = handlers

    async def step(self, name, fn, *args):
        if name in self.cache:
            return copy.deepcopy(self.cache[name])
        result = self.handlers[name](*args)
        self.cache[name] = copy.deepcopy(result)
        return result

    async def wait_for_signal(self, channel):
        return {"job_id": "job-1", "titles": {"cand_01": "Aprovado"}}


def test_completed_publish_retry_does_not_analyze_or_render_again():
    cache = {}
    calls = {"analyze": 0, "awaiting": 0, "render": 0, "completed": 0}

    def analyze(job):
        calls["analyze"] += 1
        return _analysis()

    def awaiting(analysis):
        calls["awaiting"] += 1
        return {"draft_count": 1}

    def render(analysis, titles):
        calls["render"] += 1
        return _rendered()

    def completed(rendered):
        calls["completed"] += 1
        if calls["completed"] == 1:
            raise ConnectionError("Redis indisponível")
        return {"job_id": "job-1", "status": "COMPLETED"}

    handlers = {
        "analyze": analyze,
        "publish_awaiting_titles": awaiting,
        "render": render,
        "publish_completed": completed,
    }
    with pytest.raises(ConnectionError):
        asyncio.run(workflow._process_video(ReplayContext(cache, handlers), _job()))

    result = asyncio.run(workflow._process_video(ReplayContext(cache, handlers), _job()))

    assert result["status"] == "COMPLETED"
    assert calls == {"analyze": 1, "awaiting": 1, "render": 1, "completed": 2}


class AnalyzeStore:
    def __init__(self):
        self.uploaded_json = []
        self.uploaded_files = []
        self.downloaded = []

    def download_to_workspace(self, source, workspace):
        self.downloaded.append(source)
        workspace.mkdir(parents=True, exist_ok=True)
        path = workspace / "source.mp4"
        path.write_bytes(b"video")
        return path

    def upload_file(self, key, path):
        self.uploaded_files.append((key, Path(path)))
        return f"s3://output-bucket/{key}"

    def upload_json(self, key, data):
        self.uploaded_json.append((key, data))
        return f"s3://output-bucket/{key}"


def test_analyze_persists_only_b2_uris_and_removes_scratch(tmp_path, monkeypatch):
    store = AnalyzeStore()
    monkeypatch.setattr(workflow, "S3Store", lambda: store)
    monkeypatch.setattr(workflow, "progress_callback", lambda job_id: lambda *args: None)
    monkeypatch.setenv("CLOUD_SCRATCH_DIR", str(tmp_path / "scratch"))
    monkeypatch.setattr(config, "RENDER_PROVIDER", "local")
    monkeypatch.setattr(config, "TRANSCRIBE_PROVIDER", "local")
    monkeypatch.setattr(config, "TRANSCRIBE_LOCAL_FALLBACK", True)
    observed = {}

    def fake_analysis(**kwargs):
        observed.update(kwargs)
        observed["providers"] = (
            config.RENDER_PROVIDER,
            config.TRANSCRIBE_PROVIDER,
            config.TRANSCRIBE_LOCAL_FALLBACK,
        )
        assert kwargs["video_path"].is_file()
        return _pool()

    monkeypatch.setattr(workflow, "run_analysis", fake_analysis)

    result = workflow.analyze_job(_job())

    assert observed["providers"] == ("kaggle", "groq", False)
    assert observed["editorial_focus"] is None
    assert store.uploaded_files == []
    assert store.uploaded_json[0][0] == candidate_pool_key("job-1")
    durable_pool = store.uploaded_json[0][1]
    assert durable_pool.source_video_path == "s3://source-bucket/input.mp4"
    assert result == _analysis()
    assert set(result) == {
        "job_id", "source_uri", "candidate_pool_uri", "duration_preset", "candidate_count"
    }
    assert not list((tmp_path / "scratch").iterdir())


def test_analyze_uploads_legacy_local_source_for_post_signal_replay(tmp_path, monkeypatch):
    store = AnalyzeStore()
    monkeypatch.setattr(workflow, "S3Store", lambda: store)
    monkeypatch.setattr(workflow, "progress_callback", lambda job_id: lambda *args: None)
    monkeypatch.setattr(workflow, "run_analysis", lambda **kwargs: _pool())
    monkeypatch.setenv("CLOUD_SCRATCH_DIR", str(tmp_path / "scratch"))
    job = {**_job(), "video_url_or_path": str(tmp_path / "legacy.mp4")}

    result = workflow.analyze_job(job)

    assert store.uploaded_files[0][0] == "projects/job-1/artifacts/source.mp4"
    assert result["source_uri"] == (
        "s3://output-bucket/projects/job-1/artifacts/source.mp4"
    )


def test_analyze_forwards_job_editorial_focus(tmp_path, monkeypatch):
    store = AnalyzeStore()
    monkeypatch.setattr(workflow, "S3Store", lambda: store)
    monkeypatch.setattr(workflow, "progress_callback", lambda job_id: lambda *args: None)
    observed = {}

    def fake_analysis(**kwargs):
        observed["editorial_focus"] = kwargs.get("editorial_focus")
        return _pool()

    monkeypatch.setattr(workflow, "run_analysis", fake_analysis)
    monkeypatch.setenv("CLOUD_SCRATCH_DIR", str(tmp_path / "scratch"))

    workflow.analyze_job({**_job(), "editorial_focus": "projeto de vida"})
    assert observed["editorial_focus"] == "projeto de vida"

    workflow.analyze_job({**_job(), "editorial_focus": ""})
    assert observed["editorial_focus"] == ""


class RenderStore:
    def __init__(self, pool=None, manifest=None):
        self.pool = pool or _pool()
        self.manifest = manifest
        self.events = []
        self.downloaded_sources = []

    def download_to_workspace(self, source, workspace):
        self.downloaded_sources.append(source)
        workspace.mkdir(parents=True, exist_ok=True)
        path = workspace / "source.mp4"
        path.write_bytes(b"video")
        return path

    def download_json(self, uri):
        self.events.append(("download", uri))
        if self.manifest is not None:
            return self.manifest
        return self.pool.model_dump(mode="json")

    def upload_outputs(self, job_id, output_dir):
        self.events.append(("outputs", job_id))
        return [f"s3://output-bucket/projects/{job_id}/output/01_clips_verticais/a.mp4"]

    def upload_zip(self, job_id, path):
        self.events.append(("zip", job_id))
        return f"s3://output-bucket/projects/{job_id}/cutclip-{job_id}.zip"

    def upload_json(self, key, data):
        self.events.append(("manifest", key, data))
        return f"s3://output-bucket/{key}"


def test_render_rematerializes_inputs_and_uploads_manifest_last(tmp_path, monkeypatch):
    store = RenderStore()
    monkeypatch.setattr(workflow, "S3Store", lambda: store)
    monkeypatch.setattr(workflow, "progress_callback", lambda job_id: lambda *args: None)
    monkeypatch.setenv("CLOUD_SCRATCH_DIR", str(tmp_path / "scratch"))
    observed = {}
    cuts = [{
        "title": "Título aprovado",
        "duration_sec": 30.0,
        "score": 91,
        "mp4_filename": "a.mp4",
        "xml_filename": "a.xml",
    }]

    def fake_render(**kwargs):
        observed.update(kwargs)
        return cuts

    monkeypatch.setattr(workflow, "run_post_approval_render", fake_render)
    titles = {"cand_01": "Título aprovado"}

    result = workflow.render_approved_job(_analysis(), titles)

    assert store.downloaded_sources == ["s3://source-bucket/input.mp4"]
    assert ("download", _analysis()["candidate_pool_uri"]) in store.events
    assert observed["titles"] is titles
    assert observed["job_id"] == "job-1"
    assert observed["include_kaggle_captions"] is True
    assert "__job_id__" not in observed["titles"]
    write_events = [event[0] for event in store.events if event[0] != "download"]
    assert write_events == ["outputs", "zip", "manifest"]
    manifest_event = store.events[-1]
    assert manifest_event[1] == result_key("job-1")
    assert manifest_event[2]["cuts"] == cuts
    assert manifest_event[2]["zip_uri"] == result["zip_uri"]
    assert result == _rendered()
    assert not list((tmp_path / "scratch").iterdir())


def test_analysis_failure_reports_failed_and_reraises(monkeypatch):
    monkeypatch.setattr(workflow, "S3Store", lambda: AnalyzeStore())
    monkeypatch.setattr(workflow, "progress_callback", lambda job_id: lambda *args: None)
    failed = Mock()
    monkeypatch.setattr(workflow, "try_publish_failed", failed)
    monkeypatch.setattr(workflow, "run_analysis", Mock(side_effect=RuntimeError("Groq falhou")))

    with pytest.raises(RuntimeError, match="Groq falhou"):
        workflow.analyze_job(_job())

    assert failed.call_args[0][0] == "job-1"
    assert str(failed.call_args[0][1]) == "Groq falhou"


def test_render_failure_reports_failed_and_reraises(tmp_path, monkeypatch):
    store = RenderStore()
    monkeypatch.setattr(workflow, "S3Store", lambda: store)
    monkeypatch.setattr(workflow, "progress_callback", lambda job_id: lambda *args: None)
    monkeypatch.setattr(workflow, "run_post_approval_render", Mock(side_effect=RuntimeError("Kaggle falhou")))
    monkeypatch.setenv("CLOUD_SCRATCH_DIR", str(tmp_path / "scratch"))
    failed = Mock()
    monkeypatch.setattr(workflow, "try_publish_failed", failed)

    with pytest.raises(RuntimeError, match="Kaggle falhou"):
        workflow.render_approved_job(_analysis(), {})

    assert failed.call_args[0][0] == "job-1"
    assert not list((tmp_path / "scratch").iterdir())


def test_awaiting_titles_is_published_from_b2_pool(monkeypatch):
    store = RenderStore()
    published = Mock()
    monkeypatch.setattr(workflow, "S3Store", lambda: store)
    monkeypatch.setattr(workflow, "publish_status", published)

    result = workflow.publish_awaiting_titles(_analysis())

    assert result == {"job_id": "job-1", "draft_count": 1}
    args, kwargs = published.call_args
    assert args[:3] == ("job-1", JobStatusEnum.AWAITING_TITLES, 40.0)
    draft = kwargs["drafts"][0]
    assert draft["candidate_id"] == "cand_01"
    assert draft["title"] == "Título original"
    assert draft["score"] == 91
    # Fase 1: decomposição, justificativa e trecho no original vão junto.
    assert draft["reason"] == "Gancho e fechamento"
    assert draft["start_sec"] == 1.0 and draft["end_sec"] == 31.0
    assert draft["score_breakdown"] == {
        "hook": 0.9, "context": 0.9, "substance": 0.9, "payoff": 0.9,
    }


def test_completed_is_published_from_manifest_without_render(monkeypatch):
    cuts = [{
        "title": "Corte",
        "duration_sec": 30.0,
        "score": 91,
        "mp4_filename": "a.mp4",
        "xml_filename": "a.xml",
    }]
    store = RenderStore(manifest={"cuts": cuts})
    published = Mock()
    monkeypatch.setattr(workflow, "S3Store", lambda: store)
    monkeypatch.setattr(workflow, "publish_status", published)

    result = workflow.publish_completed(_rendered())

    assert result["status"] == "COMPLETED"
    assert published.call_args.args[:3] == ("job-1", JobStatusEnum.COMPLETED, 100.0)
    assert published.call_args.kwargs["cuts"] == cuts


@pytest.mark.parametrize(
    "signal",
    [
        None,
        {},
        {"job_id": "other", "titles": {}},
        {"job_id": "job-1"},
        {"job_id": "job-1", "titles": []},
    ],
)
def test_invalid_approval_signal_is_rejected(signal):
    with pytest.raises(ValueError):
        workflow._validate_approval(signal, "job-1")
