from engine.domain import Candidate, ClipSegment
from engine.vision_candidates import merge_visual_candidates


def candidate(candidate_id: str, start: float, end: float, **features: float) -> Candidate:
    return Candidate(candidate_id, ClipSegment(start, end), features=features)


def test_visual_candidate_merges_into_overlapping_semantic_candidate() -> None:
    semantic = [candidate("semantic-1", 10.0, 40.0)]
    visual = [candidate("visual-1", 20.0, 50.0, visual_event_score=0.9, visual_discovery=1.0)]

    merged = merge_visual_candidates(semantic, visual, iou_threshold=0.25)

    assert len(merged) == 1
    assert merged[0].candidate_id == "semantic-1"
    assert merged[0].features["visual_event_score"] == 0.9
    assert merged[0].features["visual_discovery"] == 1.0


def test_visual_candidate_is_kept_when_it_does_not_overlap() -> None:
    semantic = [candidate("semantic-1", 10.0, 30.0)]
    visual = [candidate("visual-1", 60.0, 75.0, visual_event_score=0.8, visual_discovery=1.0)]

    merged = merge_visual_candidates(semantic, visual)

    assert [item.candidate_id for item in merged] == ["semantic-1", "visual-1"]
