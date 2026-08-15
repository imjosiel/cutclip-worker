# OpusClip Worker — Core Rebuild

## Goal

Replace the prototype pipeline with a content-first, artifact-driven engine that separates content discovery from editing and rendering.

## Pipeline

1. Media indexing
   - ffprobe metadata
   - audio/VAD signals
   - Faster-Whisper word timestamps
   - raw `transcript.json`
2. Transcript normalization
   - preserve raw ASR
   - contextual punctuation/capitalization/correction
   - emit `normalized_transcript.json`
3. Semantic segmentation
   - sentence boundaries
   - pauses
   - discourse/topic boundaries
   - speaker boundaries when available
4. Candidate generation
   - multiple candidate windows around semantic boundaries
   - context expansion
   - no uniform time slicing
5. Cheap candidate scoring
   - speech density
   - boundary quality
   - question/answer structure
   - semantic novelty
   - duration preference
6. Semantic judge
   - optional local/cloud LLM adapter
   - evaluates only the reduced candidate set
   - outputs persisted judgments
7. Ranking
   - deterministic, configurable policy
   - temporal/semantic deduplication
   - diversity-aware selection
8. Vision/reframing
   - only final candidates
   - generic `SubjectDetector`
   - tracking and virtual camera
9. Edit plan
   - captions, crop, zoom, overlays, transitions
10. Rendering
   - FFmpeg/NVENC
   - NLE export

## Non-goals

- The LLM must not decide crop/zoom/rendering.
- YOLO must not decide whether content is interesting.
- Presets must not leak into the core engine.
- No absolute filesystem paths.
- No project state stored only in process memory.

## Artifact contract

Artifacts are immutable inputs to later stages and are safe to cache by content hash + pipeline version:

`media.json -> transcript.json -> normalized_transcript.json -> segments.json -> candidates.json -> candidate_judgments.json -> ranked_candidates.json -> tracking.json -> edits.json -> renders`

## Design rule

Every expensive operation must be preceded by a cheaper narrowing stage whenever practical.
