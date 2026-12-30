"""Render Workflow: análise, aprovação por sinal e render remoto no Kaggle.

Contrato de entrada: um único dict `job` após o FlowContext, compatível com
POST /v1/flow-runs usando input:[{job_id, video_url_or_path, style_config,
duration_preset}]. O slug final é cutclip-worker/process_video.
"""
from pathlib import Path
from typing import Any

from render import FlowContext, Workflows

import config
from artifact_schemas import CandidatePoolArtifact, cut_metadata
from cloud_status import progress_callback, publish_status, try_publish_failed
from pipeline import run_analysis, run_post_approval_render
from schemas import ClipDurationPreset, CreateJobPayload, JobStatusEnum
from storage import (
    S3Store,
    analysis_key,
    candidate_pool_key,
    create_api_zip,
    output_key,
    is_s3_uri,
    parse_s3_uri,
    result_key,
    scratch_workspace,
    source_key,
    validate_job_id,
)

app = Workflows()
APPROVAL_CHANNEL = "titles-approved"


def _configure_cloud_providers() -> None:
    """O caminho cloud nunca inicia render/transcrição pesada no Render."""
    config.RENDER_PROVIDER = "kaggle"
    config.TRANSCRIBE_PROVIDER = "groq"
    config.TRANSCRIBE_LOCAL_FALLBACK = False


def _job_id_from(job: Any) -> str:
    return str(job.get("job_id", "unknown")) if isinstance(job, dict) else "unknown"


def analyze_job(job: dict) -> dict:
    """Step analyze: materializa a fonte e persiste somente o pool no B2."""
    job_id = _job_id_from(job)
    try:
        payload = CreateJobPayload(**job)
        job_id = validate_job_id(payload.job_id)
        _configure_cloud_providers()
        store = S3Store()
        with scratch_workspace(job_id, "analyze") as workspace:
            video_path = store.download_to_workspace(
                payload.video_url_or_path, workspace / "source"
            )
            if is_s3_uri(payload.video_url_or_path):
                source_uri = parse_s3_uri(payload.video_url_or_path).uri
            else:
                # Um caminho local legado não sobrevive à suspensão do flow;
                # copia-o uma única vez para uma chave determinística no B2.
                source_uri = store.upload_file(
                    source_key(job_id, video_path.suffix), video_path
                )

            pool = run_analysis(
                video_path=video_path,
                artifacts_dir=workspace / "artifacts",
                progress_callback=progress_callback(job_id),
                duration_preset=payload.duration_preset,
                editorial_focus=payload.editorial_focus,
            )
            # Capas da Stage 2.5 sobem pro storage (04_capas) pra API servir
            # na grade de cortes; falha aqui não derruba a análise.
            for candidate in pool.candidates:
                if candidate.cover_path:
                    cover_local = Path(candidate.cover_path)
                    if cover_local.is_file():
                        try:
                            filename = f"{candidate.candidate_id}.jpg"
                            store.upload_file(
                                output_key(job_id, "04_capas", filename), cover_local
                            )
                            candidate.cover_filename = filename
                        except Exception as cover_error:
                            print(f"[Stage 2.5] aviso: capa de {candidate.candidate_id} "
                                  f"não subiu ({cover_error}).")
            durable_pool = pool.model_copy(update={"source_video_path": source_uri})
            candidate_pool_uri = store.upload_json(
                candidate_pool_key(job_id), durable_pool
            )

        # Nenhum Path, transcrição ou candidate pool entra no estado do flow;
        # o GitHub Actions de render relê estes metadados do B2.
        analysis = {
            "job_id": job_id,
            "source_uri": source_uri,
            "candidate_pool_uri": candidate_pool_uri,
            "duration_preset": payload.duration_preset.value,
            "candidate_count": len(pool.candidates),
        }
        store.upload_json(analysis_key(job_id), analysis)
        return analysis
    except Exception as error:
        try_publish_failed(job_id, error)
        raise


def publish_awaiting_titles(analysis: dict) -> dict:
    """Step separado: relê o pool do B2 e publica AWAITING_TITLES + drafts."""
    job_id = validate_job_id(analysis["job_id"])
    pool = CandidatePoolArtifact(**S3Store().download_json(analysis["candidate_pool_uri"]))
    drafts = [
        {
            "candidate_id": candidate.candidate_id,
            "title": candidate.title,
            "duration_sec": candidate.duration_sec,
            "score": max(0, min(100, round(candidate.quality_score * 100))),
            **{k: v for k, v in cut_metadata(candidate).items()
               if k != "candidate_id"},
        }
        for candidate in pool.candidates
    ]
    publish_status(
        job_id,
        JobStatusEnum.AWAITING_TITLES,
        40.0,
        drafts=drafts,
    )
    return {"job_id": job_id, "draft_count": len(drafts)}


def render_approved_job(analysis: dict, titles: dict[str, str]) -> dict:
    """Step render: reconstrói todo o scratch após replay e envia o manifest por último."""
    job_id = _job_id_from(analysis)
    try:
        job_id = validate_job_id(job_id)
        _configure_cloud_providers()
        store = S3Store()
        source_uri = parse_s3_uri(analysis["source_uri"]).uri
        candidate_pool_uri = parse_s3_uri(analysis["candidate_pool_uri"]).uri
        duration_preset = ClipDurationPreset(analysis["duration_preset"])

        with scratch_workspace(job_id, "render") as workspace:
            video_path = store.download_to_workspace(source_uri, workspace / "source")
            pool = CandidatePoolArtifact(
                **store.download_json(candidate_pool_uri)
            )
            pool.source_video_path = str(video_path)
            output_dir = workspace / "output"
            cuts = run_post_approval_render(
                candidate_pool=pool,
                video_path=video_path,
                titles=titles,
                job_id=job_id,
                progress_callback=progress_callback(job_id),
                duration_preset=duration_preset,
                artifacts_dir=workspace / "artifacts",
                output_dir=output_dir,
                kaggle_work_root=workspace / "kaggle",
                include_kaggle_captions=True,
            )

            # Junta os metadados do candidato em cada corte renderizado
            # (o Kaggle devolve só título/duração/nota/arquivos).
            by_id = {c.candidate_id: c for c in pool.candidates}
            for index, cut in enumerate(cuts):
                candidate = by_id.get(cut.get("candidate_id")) or (
                    pool.candidates[index] if index < len(pool.candidates) else None
                )
                if candidate is not None:
                    for key, value in cut_metadata(candidate).items():
                        cut.setdefault(key, value)
            local_zip = create_api_zip(
                job_id, output_dir, workspace / f"cutclip-{job_id}.zip"
            )
            output_uris = store.upload_outputs(job_id, output_dir)
            zip_uri = store.upload_zip(job_id, local_zip)
            manifest = {
                "job_id": job_id,
                "status": JobStatusEnum.COMPLETED.value,
                "duration_preset": duration_preset.value,
                "cuts": cuts,
                "outputs": output_uris,
                "zip_uri": zip_uri,
                "candidate_pool_uri": candidate_pool_uri,
                "source_uri": source_uri,
            }
            # Contrato de publicação: result.json é o último objeto escrito.
            result_uri = store.upload_json(result_key(job_id), manifest)

        return {
            "job_id": job_id,
            "result_uri": result_uri,
            "zip_uri": zip_uri,
            "cut_count": len(cuts),
        }
    except Exception as error:
        try_publish_failed(job_id, error)
        raise


def publish_completed(rendered: dict) -> dict:
    """Step terminal isolado: uma falha de Redis nunca rerenderiza o job."""
    job_id = validate_job_id(rendered["job_id"])
    manifest = S3Store().download_json(rendered["result_uri"])
    cuts = manifest.get("cuts")
    if not isinstance(cuts, list):
        raise RuntimeError("result.json não contém uma lista de cortes.")
    publish_status(
        job_id,
        JobStatusEnum.COMPLETED,
        100.0,
        cuts=cuts,
    )
    return {"job_id": job_id, "status": JobStatusEnum.COMPLETED.value}


def _validate_approval(signal: Any, job_id: str) -> dict[str, str]:
    if not isinstance(signal, dict):
        raise ValueError("Sinal titles-approved deve conter um objeto JSON.")
    if signal.get("job_id") != job_id:
        raise ValueError("job_id do sinal titles-approved não corresponde ao job do flow.")
    titles = signal.get("titles")
    if not isinstance(titles, dict):
        raise ValueError("Sinal titles-approved deve conter titles:{candidate_id:title}.")
    return {str(candidate_id): str(title) for candidate_id, title in titles.items()}


async def _process_video(ctx: FlowContext, job: dict) -> dict:
    """Corpo testável do flow; toda operação com I/O está em um step."""
    # A validação também fica dentro do step para que uma entrada inválida de
    # análise siga o mesmo caminho de publicação FAILED.
    analysis = await ctx.step("analyze", analyze_job, job)
    await ctx.step("publish_awaiting_titles", publish_awaiting_titles, analysis)
    approval = await ctx.wait_for_signal(APPROVAL_CHANNEL)
    titles = _validate_approval(approval, analysis["job_id"])
    rendered = await ctx.step("render", render_approved_job, analysis, titles)
    completed = await ctx.step("publish_completed", publish_completed, rendered)
    return {
        "job_id": analysis["job_id"],
        "status": completed["status"],
        "result_uri": rendered["result_uri"],
        "zip_uri": rendered["zip_uri"],
        "cut_count": rendered["cut_count"],
    }


@app.flow(name="process_video", timeout_seconds=86400)
async def process_video(ctx: FlowContext, job: dict) -> dict:
    return await _process_video(ctx, job)


if __name__ == "__main__":
    app.start()
