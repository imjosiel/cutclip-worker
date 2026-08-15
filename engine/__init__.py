"""Content-first video clipping engine."""

from .candidates import generate_candidates
from .domain import Candidate, CandidateJudgment, ClipSegment, DurationPreference, QualityScore, Word
from .judge import CandidateSemanticJudge, JudgeConfig
from .ranking import RankConfig, rank_candidates
from .segmentation import segment_words

__all__ = [
    "Candidate",
    "CandidateJudgment",
    "CandidateSemanticJudge",
    "ClipSegment",
    "DurationPreference",
    "JudgeConfig",
    "QualityScore",
    "RankConfig",
    "Word",
    "generate_candidates",
    "rank_candidates",
    "segment_words",
]