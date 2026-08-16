"""Orquestra as 4 etapas da pipeline. Qualquer falha em qualquer etapa
propaga como exceção — o chamador (`worker.py`) é responsável por publicar
o status FAILED. Nenhuma etapa finge sucesso silenciosamente."""
from pathlib import Path
from typing import Any, Callable, Dict, List

import config
from clip_selection import select_clip_candidates
from schemas import JobStatusEnum
from stage1_transcribe import run_stage1_transcribe
from stage4_render import run_stage4_render_edits
from subject_tracking import run_stage3_track_and_reframe

ProgressCallback = Callable[[JobStatusEnum, float], None]


def run_pipeline(video_path_str: str, target_cuts: int, progress_callback: ProgressCallback) -> List[Dict[str, Any]]:
    vpath = Path(video_path_str)
    if not vpath.exists():
        raise FileNotFoundError(f"Arquivo de vídeo não encontrado: {video_path_str}")

    artifacts_dir = config.OUTPUT_DIR / "artifacts" / vpath.stem
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    progress_callback(JobStatusEnum.TRANSCRIBING, 15.0)
    transcript = run_stage1_transcribe(vpath, artifacts_dir)

    progress_callback(JobStatusEnum.ANALYZING, 35.0)
    candidate_pool = select_clip_candidates(transcript, target_cuts, artifacts_dir)

    progress_callback(JobStatusEnum.TRACKING, 60.0)
    edits = run_stage3_track_and_reframe(candidate_pool, vpath, artifacts_dir)

    progress_callback(JobStatusEnum.RENDERING, 85.0)
    rendered_cuts = run_stage4_render_edits(candidate_pool, edits, vpath, config.OUTPUT_DIR)

    # O status terminal (COMPLETED, com os cortes) é publicado pelo chamador
    # (worker.py), que é o único lugar que decide entre COMPLETED e FAILED.
    return rendered_cuts
