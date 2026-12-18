from unittest.mock import Mock

import config
import pipeline
from artifact_schemas import CandidatePoolArtifact, ClipCandidate
from schemas import ClipDurationPreset


def _pool():
    return CandidatePoolArtifact(
        source_video_path="video.mp4",
        candidates=[ClipCandidate(
            candidate_id="cand_01",
            start_sec=0.0,
            end_sec=30.0,
            duration_sec=30.0,
            title="Original",
            reason="Motivo",
            hook_strength=0.8,
            payoff_clarity=0.8,
            context_independence=0.8,
            substance_density=0.8,
            quality_score=0.8,
        )],
    )


def test_run_pipeline_keeps_legacy_job_id_adapter(tmp_path, monkeypatch):
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video")
    pool = _pool()
    render = Mock(return_value=[])
    monkeypatch.setattr(pipeline, "run_analysis", Mock(return_value=pool))
    monkeypatch.setattr(pipeline, "run_post_approval_render", render)
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path / "output")

    pipeline.run_pipeline(
        str(video),
        lambda *args: None,
        approval_wait=lambda pool: {
            "cand_01": "Editado",
            "__job_id__": "legacy-job",
        },
    )

    kwargs = render.call_args.kwargs
    assert kwargs["job_id"] == "legacy-job"
    assert kwargs["titles"]["__job_id__"] == "legacy-job"
    assert kwargs["output_dir"] == config.OUTPUT_DIR


def test_post_approval_render_accepts_explicit_job_id_without_legacy_hack(tmp_path, monkeypatch):
    pool = _pool()
    kaggle_render = Mock(return_value=[])
    monkeypatch.setattr(config, "RENDER_PROVIDER", "kaggle")
    monkeypatch.setattr("kaggle_runner.render_job_on_kaggle", kaggle_render)
    titles = {"cand_01": "  Título aprovado  "}

    pipeline.run_post_approval_render(
        candidate_pool=pool,
        video_path=tmp_path / "video.mp4",
        titles=titles,
        job_id="cloud-job",
        progress_callback=lambda *args: None,
        duration_preset=ClipDurationPreset.MEDIUM,
        artifacts_dir=tmp_path / "artifacts",
        output_dir=tmp_path / "output",
    )

    kwargs = kaggle_render.call_args.kwargs
    assert kwargs["job_id"] == "cloud-job"
    assert kwargs["titles"] is titles
    assert "__job_id__" not in kwargs["titles"]
    assert pool.candidates[0].title == "Título aprovado"
