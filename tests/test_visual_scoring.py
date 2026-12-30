import json
from pathlib import Path
from types import SimpleNamespace

import config
from artifact_schemas import CandidatePoolArtifact, ClipCandidate
from visual_scoring import apply_visual_scores


def _cand(cid, start, quality):
    return ClipCandidate(
        candidate_id=cid, start_sec=start, end_sec=start + 40.0, duration_sec=40.0,
        title=f"título {cid}", reason="r", hook_strength=0.8, payoff_clarity=0.8,
        context_independence=0.8, substance_density=0.8, quality_score=quality,
    )


def _fake_extract(video, at_sec, out):
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_bytes(b"\xff\xd8fake-jpeg")
    return True


def _fake_client(results):
    def create(**kwargs):
        assert kwargs["tool_choice"]["function"]["name"] == "score_visuals"
        content = kwargs["messages"][0]["content"]
        assert any(p["type"] == "image_url" for p in content)
        msg = SimpleNamespace(tool_calls=[SimpleNamespace(
            function=SimpleNamespace(arguments=json.dumps({"results": results})))])
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def test_visual_score_reorders_and_sets_cover(tmp_path):
    pool = CandidatePoolArtifact(source_video_path="/v.mp4", candidates=[
        _cand("cand_01", 0.0, 0.90),   # texto ótimo, imagem morta (slide)
        _cand("cand_02", 100.0, 0.85), # texto bom, imagem forte
    ])
    client = _fake_client([
        {"candidate_id": "cand_01", "visual_score": 0.1, "cover_frame": 0,
         "scene_type": "slide", "visual_reason": "tela parada"},
        {"candidate_id": "cand_02", "visual_score": 0.95, "cover_frame": 2,
         "scene_type": "pregador", "visual_reason": "gesto e expressão fortes"},
    ])
    out = apply_visual_scores(pool, Path("/v.mp4"), tmp_path, client=client,
                              model="fake-vl", extract_frame=_fake_extract)
    assert [c.candidate_id for c in out.candidates] == ["cand_02", "cand_01"]
    top = out.candidates[0]
    assert top.visual_score == 0.95 and top.scene_type == "pregador"
    assert top.cover_timestamp_sec == 100.0 + 40.0 * 0.85
    assert top.cover_path and Path(top.cover_path).exists()
    assert (tmp_path / "visual_scores.json").exists()


def test_visual_failure_is_non_fatal(tmp_path):
    pool = CandidatePoolArtifact(source_video_path="/v.mp4",
                                 candidates=[_cand("cand_01", 0.0, 0.9)])
    def boom(**kwargs):
        raise RuntimeError("provedor fora")
    client = SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=boom)))
    out = apply_visual_scores(pool, Path("/v.mp4"), tmp_path, client=client,
                              model="fake-vl", extract_frame=_fake_extract)
    assert out.candidates[0].quality_score == 0.9
    assert out.candidates[0].visual_score is None


def test_visual_scoring_off_skips(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "VISUAL_SCORING", "off")
    pool = CandidatePoolArtifact(source_video_path="/v.mp4",
                                 candidates=[_cand("cand_01", 0.0, 0.9)])
    out = apply_visual_scores(pool, Path("/v.mp4"), tmp_path, client=None,
                              extract_frame=_fake_extract)
    assert out.candidates[0].visual_score is None
