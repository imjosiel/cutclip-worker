from engine.domain import Candidate, ClipSegment, Word
from engine.media_index import MediaSample, annotate_candidate_features


def test_media_features_are_attached_to_candidate() -> None:
    segment = ClipSegment(10.0, 20.0, (Word("momento", 10.0, 11.0),))
    candidate = Candidate("abc", segment)
    samples = [
        MediaSample(10.0, 0.2, 0.1, 0.3),
        MediaSample(15.0, 0.8, 0.4, 0.9),
        MediaSample(20.0, 0.4, 0.2, 0.5),
    ]

    enriched = annotate_candidate_features(candidate, samples)

    assert enriched.features["visual_motion_peak"] == 0.8
    assert enriched.features["audio_energy_peak"] == 0.9
    assert enriched.features["visual_change_peak"] == 0.4
