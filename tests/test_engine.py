from engine.candidates import generate_candidates
from engine.domain import Candidate, CandidateJudgment, ClipSegment, Word
from engine.ranking import RankConfig, rank_candidates
from engine.segmentation import segment_words


def words(text: str, start: float = 0.0, step: float = 0.4):
    result = []
    for i, token in enumerate(text.split()):
        s = start + i * step
        result.append(Word(token, s, s + 0.3, 0.99))
    return result


def test_segmentation_respects_pause_boundary():
    first = words("um dois tres quatro cinco", 0.0)
    second = words("seis sete oito nove dez", 3.0)
    segments = segment_words(first + second, pause_seconds=0.72)
    assert len(segments) == 2
    assert segments[0].end < segments[1].start


def test_candidate_generation_is_not_fixed_duration():
    a = ClipSegment(0.0, 22.0, tuple(words("a " * 10, 0.0)))
    b = ClipSegment(23.0, 58.0, tuple(words("b " * 10, 23.0)))
    candidates = generate_candidates([a, b])
    durations = {round(c.duration, 1) for c in candidates}
    assert 22.0 in durations
    assert 35.0 in durations


def test_rank_is_transparent_and_deduplicates_overlap():
    c1 = Candidate("a", ClipSegment(0, 40, tuple()))
    c2 = Candidate("b", ClipSegment(5, 42, tuple()))
    c3 = Candidate("c", ClipSegment(100, 140, tuple()))
    judgment = {
        c1.candidate_id: CandidateJudgment("a", True, .9, .9, .9, .9, .9, .9),
        c2.candidate_id: CandidateJudgment("b", True, .8, .8, .8, .8, .8, .8),
        c3.candidate_id: CandidateJudgment("c", True, .7, .7, .7, .7, .7, .7),
    }
    result = rank_candidates([c1, c2, c3], judgment, RankConfig(), max_results=3)
    assert [item[0].candidate_id for item in result] == ["a", "c"]
