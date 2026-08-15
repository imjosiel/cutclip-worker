from engine.vision_judge import CandidateVisionJudge


def test_parse_json_accepts_markdown_fence() -> None:
    data = CandidateVisionJudge._parse_json('```json\n{"visual_event_score": 0.8}\n```')
    assert data["visual_event_score"] == 0.8


def test_bounded_score_clamps_invalid_values() -> None:
    assert CandidateVisionJudge._bounded(2.0) == 1.0
    assert CandidateVisionJudge._bounded(-1.0) == 0.0
    assert CandidateVisionJudge._bounded("bad") == 0.0
