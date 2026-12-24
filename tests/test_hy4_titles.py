import json
from types import SimpleNamespace

import config
from hy4_titles import _system_hint, improve_titles


def test_system_hint_carries_default_focus_and_is_not_sermon_only():
    hint = _system_hint(config.EDITORIAL_FOCUS)
    assert config.EDITORIAL_FOCUS in hint
    assert " editor de Shorts/TikTok cristãos" not in hint
    assert "Foco editorial:" in hint


def test_system_hint_accepts_custom_focus_and_empty_disables_it():
    custom = "história da tecnologia e inventos"
    assert custom in _system_hint(custom)
    assert "Foco editorial:" not in _system_hint("")


def test_improve_titles_passes_job_focus_to_cli(monkeypatch):
    captured = {}

    def fake_run(cmd, **kwargs):
        captured["prompt"] = kwargs["input"] if "input" in kwargs else cmd[-1]
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps({"type": "text", "part": {"type": "text", "text": '{"titulos": {"cand_01": "Título A"}}'}}) + "\n",
            stderr="",
        )

    monkeypatch.setattr("hy4_titles.subprocess.run", fake_run)
    candidates = [SimpleNamespace(candidate_id="cand_01", quality_score=0.9, duration_sec=45.0, title="Antigo", reason="r")]

    assert improve_titles(candidates, editorial_focus="receitas rápidas") == {"cand_01": "Título A"}
    assert "Foco editorial: receitas rápidas" in captured["prompt"]

    assert improve_titles(candidates, editorial_focus="") == {"cand_01": "Título A"}
    assert "Foco editorial:" not in captured["prompt"]
