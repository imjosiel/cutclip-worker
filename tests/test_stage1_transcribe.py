import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import stage1_transcribe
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


def test_register_nvidia_dll_dirs_adds_each_bin_directory(tmp_path, monkeypatch):
    """Bug real: WhisperModel(...) construía sem erro, mas transcribe()
    falhava depois com "Library cublas64_12.dll is not found or cannot be
    loaded" -- o pacote pip estava instalado, a DLL existia em disco, mas a
    pasta nunca entrava no caminho de busca de DLL do Windows porque nada
    importa `nvidia.cublas` nesse fluxo (CTranslate2 carrega nativamente).
    Um segundo bug real pego depois: add_dll_directory() sozinho ainda não
    bastava -- o CTranslate2 (extensão C++ compilada) só respeitou a DLL
    depois de também entrar no PATH clássico."""
    monkeypatch.setattr(stage1_transcribe, "_nvidia_dll_dirs_registered", False)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(os, "environ", {"PATH": "C:\\already\\here"})

    nvidia_root = tmp_path / "nvidia"
    for sub in ("cublas", "cudnn", "cuda_nvrtc"):
        (nvidia_root / sub / "bin").mkdir(parents=True)

    added = []
    monkeypatch.setattr(os, "add_dll_directory", lambda p: added.append(p), raising=False)

    expected_dirs = {
        str(nvidia_root / "cublas" / "bin"),
        str(nvidia_root / "cudnn" / "bin"),
        str(nvidia_root / "cuda_nvrtc" / "bin"),
    }

    # `nvidia` de verdade é um namespace package (__file__ vem None; a
    # lista de diretórios fica em __path__) -- o fake replica isso.
    with patch.dict(sys.modules, {"nvidia": SimpleNamespace(__path__=[str(nvidia_root)])}):
        stage1_transcribe._register_nvidia_dll_dirs()

    assert set(added) == expected_dirs
    for bin_dir in expected_dirs:
        assert bin_dir in os.environ["PATH"]
    assert "C:\\already\\here" in os.environ["PATH"]


def test_register_nvidia_dll_dirs_only_runs_once(monkeypatch):
    monkeypatch.setattr(stage1_transcribe, "_nvidia_dll_dirs_registered", True)
    calls = []
    monkeypatch.setattr(os, "add_dll_directory", lambda p: calls.append(p), raising=False)

    stage1_transcribe._register_nvidia_dll_dirs()

    assert calls == []
