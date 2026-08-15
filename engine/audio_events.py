from __future__ import annotations

from dataclasses import replace

from .domain import Candidate, ClipSegment
from .media_index import MediaSample


def _local_peaks(samples: list[MediaSample], *, threshold: float = 0.45) -> list[dict[str, float]]:
    """Find sudden, locally meaningful audio-energy events from the 1s media index."""
    if len(samples) < 2:
        return []

    energy = [max(0.0, min(1.0, sample.audio_rms)) for sample in samples]
    peaks: list[dict[str, float]] = []
    for i in range(1, len(samples) - 1):
        current = energy[i]
        previous = energy[i - 1]
        following = energy[i + 1]
        local_baseline = (previous + following) / 2.0
        # Absolute energy catches loud reactions; delta catches explosions,
        # screams and abrupt transitions even when the overall track is quiet.
        delta = max(0.0, current - local_baseline)
        score = min(1.0, 0.55 * current + 0.45 * min(1.0, delta * 2.5))
        if score >= threshold and current >= previous and current >= following:
            peaks.append({
                "timestamp": samples[i].timestamp,
                "score": score,
                "energy": current,
                "delta": min(1.0, delta * 2.5),
            })
    return peaks


def _collapse(peaks: list[dict[str, float]], *, min_separation: float = 4.0) -> list[dict[str, float]]:
    selected: list[dict[str, float]] = []
    for peak in sorted(peaks, key=lambda item: item["score"], reverse=True):
        if any(abs(peak["timestamp"] - existing["timestamp"]) < min_separation for existing in selected):
            continue
        selected.append(peak)
    return sorted(selected, key=lambda item: item["timestamp"])


def discover_audio_candidates(
    samples: list[MediaSample],
    *,
    duration: float,
    max_candidates: int = 24,
    threshold: float = 0.45,
) -> list[Candidate]:
    peaks = _collapse(_local_peaks(samples, threshold=threshold))
    peaks = sorted(peaks, key=lambda item: item["score"], reverse=True)[:max_candidates]
    candidates: list[Candidate] = []
    for rank, peak in enumerate(peaks, start=1):
        timestamp = peak["timestamp"]
        start = max(0.0, timestamp - 6.0)
        end = min(duration, max(start + 12.0, timestamp + 9.0))
        if end - start > 75.0:
            end = start + 75.0
        candidates.append(Candidate(
            candidate_id=f"audio-{rank:03d}-{int(start * 1000):010d}",
            segment=ClipSegment(start=start, end=end, words=tuple()),
            features={
                "audio_event_score": peak["score"],
                "audio_event_timestamp": timestamp,
                "audio_event_energy": peak["energy"],
                "audio_event_delta": peak["delta"],
                "audio_discovery": 1.0,
            },
        ))
    return candidates


def merge_audio_candidates(
    candidates: list[Candidate],
    audio_candidates: list[Candidate],
    *,
    iou_threshold: float = 0.35,
) -> list[Candidate]:
    merged = list(candidates)
    for candidate in audio_candidates:
        match_index = next((i for i, existing in enumerate(merged) if _iou(candidate, existing) >= iou_threshold), None)
        if match_index is None:
            merged.append(candidate)
            continue
        existing = merged[match_index]
        features = dict(existing.features)
        features.update({key: value for key, value in candidate.features.items() if key.startswith("audio_")})
        merged[match_index] = replace(existing, features=features)
    return merged


def _iou(a: Candidate, b: Candidate) -> float:
    intersection = max(0.0, min(a.end, b.end) - max(a.start, b.start))
    union = max(a.end, b.end) - min(a.start, b.start)
    return intersection / union if union > 0 else 0.0
