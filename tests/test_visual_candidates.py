from engine.domain import Candidate, ClipSegment, Word
from engine.vision_candidates import merge_visual_candidates


def test_visual_candidate_is_merged_when_temporally_overlapping() -> None:
    semantic = Candidate(
        candidate_id="semantic-1",
        segment=ClipSegment(10.0, 40.0, (Word("hello", 10.0, 10.5),)),
        features={"visual_motion_peak": 0.2},
    )
    visual = Candidate(
        candidate_id="visual-1",
        segment=ClipSegment(20.0, 35.0),
        features={"visual_event_score": 0.9, "visual_discovery": 1.0},
    )

    merged = merge_visual_candidates([semantic], [visual])

    assert len(merged) == 1
    assert merged[0].features["visual_event_score"] == 0.9


def test_visual_candidate_is_kept_when_not_overlapping() -> None:
    semantic = Candidate(candidate_id="semantic-1", segment=ClipSegment(0.0, 20.0))
    visual = Candidate(candidate_id="visual-1", segment=ClipSegment(40.0, 55.0))

    merged = merge_visual_candidates([semantic], [visual])

    assert len(merged) == 2
