"""Orquestra as etapas da pipeline. Qualquer falha em qualquer etapa
propaga como exceção — o chamador é responsável por publicar o status FAILED.

A análise e o render pós-aprovação também são expostos separadamente para o
workflow cloud. O `run_pipeline` continua sendo a API síncrona do worker local.
"""
from pathlib import Path
from typing import Any, Callable, Dict, List

import config
from artifact_schemas import CandidatePoolArtifact
from clip_selection import select_clip_candidates
from schemas import ClipDurationPreset, JobStatusEnum
from stage1_transcribe import run_stage1_transcribe

ProgressCallback = Callable[[JobStatusEnum, float], None]


def _kaggle_job_id(overrides: Dict[str, str]) -> str:
    """Compatibilidade do worker legado, que guarda o id nas overrides.

    O workflow cloud não usa essa chave reservada: passa `job_id` diretamente
    para `run_post_approval_render`.
    """
    return str(overrides.get("__job_id__", "kaggle-job"))


# Recebe o pool de candidatos e devolve {candidate_id: título_editado}.
# Chamado entre a Stage 2 e a Stage 3 — é a janela de revisão de títulos.
ApprovalWait = Callable[[Any], Dict[str, str]]


def run_analysis(
    video_path: Path,
    artifacts_dir: Path,
    progress_callback: ProgressCallback,
    duration_preset: ClipDurationPreset = ClipDurationPreset.MEDIUM,
    editorial_focus: str | None = None,
) -> CandidatePoolArtifact:
    """Executa Stage 1 + Stage 2 + reescrita Hy4, sem aguardar aprovação."""
    vpath = Path(video_path)
    if not vpath.exists():
        raise FileNotFoundError(f"Arquivo de vídeo não encontrado: {video_path}")

    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    progress_callback(JobStatusEnum.TRANSCRIBING, 15.0)
    # Transcrição (Stage 1) não depende da predefinição de duração -- fica no
    # nível do vídeo, reaproveitada por qualquer predefinição.
    transcript = run_stage1_transcribe(vpath, artifacts_dir)

    # Stage 2 em diante depende da predefinição escolhida (cortes diferentes
    # pra faixas de duração diferentes) -- cache isolado por predefinição
    # pra rodar o mesmo vídeo com faixas diferentes sem colidir.
    preset_artifacts_dir = artifacts_dir / duration_preset.value
    preset_artifacts_dir.mkdir(parents=True, exist_ok=True)

    progress_callback(JobStatusEnum.ANALYZING, 35.0)
    candidate_pool = select_clip_candidates(
        transcript, preset_artifacts_dir, duration_preset=duration_preset,
        editorial_focus=editorial_focus,
    )

    # Stage 2.5: nota visual + capa (opcional, não-fatal — ver visual_scoring).
    from visual_scoring import apply_visual_scores
    candidate_pool = apply_visual_scores(candidate_pool, vpath, preset_artifacts_dir)

    # Reescrita dos títulos com o Hy4 (opcional, antes da aprovação).
    if config.TITLE_PROVIDER == "hy4":
        from hy4_titles import improve_titles

        try:
            improved = improve_titles(candidate_pool.candidates, editorial_focus)
            for candidate in candidate_pool.candidates:
                edited = improved.get(candidate.candidate_id)
                if edited:
                    candidate.title = edited
        except Exception as e:
            print(f"[Stage 2] aviso: falha ao reescrever títulos com Hy4 ({e}); mantendo os originais.")

    return candidate_pool


def run_post_approval_render(
    candidate_pool: CandidatePoolArtifact,
    video_path: Path,
    titles: Dict[str, str],
    job_id: str,
    progress_callback: ProgressCallback,
    duration_preset: ClipDurationPreset,
    artifacts_dir: Path,
    output_dir: Path,
    kaggle_work_root: Path | None = None,
    include_kaggle_captions: bool = False,
) -> List[Dict[str, Any]]:
    """Aplica os títulos aprovados e executa o render local ou no Kaggle."""
    # Aplica os títulos editados ANTES da Stage 3: é daqui que saem o nome do
    # arquivo, o título da capa e o nome no FCPXML.
    for candidate in candidate_pool.candidates:
        edited = titles.get(candidate.candidate_id)
        if edited and edited.strip():
            candidate.title = edited.strip()

    if config.RENDER_PROVIDER == "kaggle":
        import kaggle_runner

        progress_callback(JobStatusEnum.RENDERING, 60.0)
        return kaggle_runner.render_job_on_kaggle(
            job_id=job_id,
            video_path=Path(video_path),
            candidate_pool=candidate_pool,
            duration_preset=duration_preset.value,
            titles=titles,
            work_root=kaggle_work_root,
            output_dir=Path(output_dir),
            include_caption_outputs=include_kaggle_captions,
        )

    # Dependências pesadas ficam fora do caminho de orquestração cloud. O
    # legado só as importa quando realmente executa Stage 3/4 localmente.
    from stage4_render import run_stage4_render_edits
    from subject_tracking import run_stage3_track_and_reframe

    preset_artifacts_dir = Path(artifacts_dir) / duration_preset.value
    preset_artifacts_dir.mkdir(parents=True, exist_ok=True)

    progress_callback(JobStatusEnum.TRACKING, 60.0)
    edits = run_stage3_track_and_reframe(
        candidate_pool, Path(video_path), preset_artifacts_dir, duration_preset
    )

    progress_callback(JobStatusEnum.RENDERING, 85.0)
    rendered_cuts = run_stage4_render_edits(
        candidate_pool, edits, Path(video_path), Path(output_dir)
    )

    # O status terminal (COMPLETED, com os cortes) é publicado pelo chamador,
    # que é o único lugar que decide entre COMPLETED e FAILED.
    return rendered_cuts


def run_pipeline(
    video_path_str: str,
    progress_callback: ProgressCallback,
    duration_preset: ClipDurationPreset = ClipDurationPreset.MEDIUM,
    approval_wait: ApprovalWait | None = None,
    editorial_focus: str | None = None,
) -> List[Dict[str, Any]]:
    """API legada: análise, aprovação bloqueante e render no mesmo processo."""
    vpath = Path(video_path_str)
    if not vpath.exists():
        raise FileNotFoundError(f"Arquivo de vídeo não encontrado: {video_path_str}")

    artifacts_dir = config.OUTPUT_DIR / "artifacts" / vpath.stem
    candidate_pool = run_analysis(
        vpath, artifacts_dir, progress_callback, duration_preset, editorial_focus
    )

    overrides: Dict[str, str] = {}
    if approval_wait is not None:
        overrides = approval_wait(candidate_pool) or {}

    return run_post_approval_render(
        candidate_pool=candidate_pool,
        video_path=vpath,
        titles=overrides,
        job_id=_kaggle_job_id(overrides),
        progress_callback=progress_callback,
        duration_preset=duration_preset,
        artifacts_dir=artifacts_dir,
        output_dir=config.OUTPUT_DIR,
    )
