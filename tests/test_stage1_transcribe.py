from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from stage1_transcribe import run_stage1_transcribe


def _fake_word(word, start, end):
    return SimpleNamespace(word=word, start=start, end=end, probability=0.95)


def _fake_segment(text, start, end, words):
    return SimpleNamespace(text=text, start=start, end=end, words=words)


@pytest.fixture
def existing_video(tmp_path):
    video = tmp_path / "video.mp4"
    video.write_bytes(b"fake")
    return video


def test_run_stage1_transcribe_builds_artifact_with_detected_language(existing_video, tmp_path):
    fake_model = MagicMock()
    fake_model.transcribe.return_value = (
        [_fake_segment("ola mundo", 0.0, 1.2, [_fake_word("OLA", 0.0, 0.5), _fake_word("MUNDO", 0.5, 1.2)])],
        SimpleNamespace(language="pt"),
    )

    with patch("stage1_transcribe._probe_duration_sec", return_value=30.0), \
         patch("stage1_transcribe._load_whisper_model", return_value=fake_model):
        artifact = run_stage1_transcribe(existing_video, tmp_path / "artifacts")

    assert artifact.language == "pt"
    assert artifact.duration_sec == 30.0
    assert len(artifact.segments) == 1
    assert [w.word for w in artifact.segments[0].words] == ["OLA", "MUNDO"]


def test_run_stage1_transcribe_raises_when_no_speech_detected(existing_video, tmp_path):
    fake_model = MagicMock()
    fake_model.transcribe.return_value = ([], SimpleNamespace(language="en"))

    with patch("stage1_transcribe._probe_duration_sec", return_value=10.0), \
         patch("stage1_transcribe._load_whisper_model", return_value=fake_model):
        with pytest.raises(RuntimeError):
            run_stage1_transcribe(existing_video, tmp_path / "artifacts")


def test_run_stage1_transcribe_reloads_from_cache(existing_video, tmp_path):
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir()
    cache_file = artifacts_dir / "transcript.json"
    cache_file.write_text(
        '{"source_video_path": "x", "duration_sec": 5.0, "language": "pt", "segments": []}',
        encoding="utf-8",
    )

    with patch("stage1_transcribe._load_whisper_model") as mock_load:
        artifact = run_stage1_transcribe(existing_video, artifacts_dir)

    mock_load.assert_not_called()
    assert artifact.duration_sec == 5.0
