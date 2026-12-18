"""Publicação Redis compartilhada pelos steps do workflow cloud."""
from typing import Any

import config
from schemas import DraftCut, JobStatusEnum, JobStatusProgressPayload, RenderedCut


def create_redis_client() -> Any:
    import redis

    return redis.Redis(
        host=config.REDIS_HOST,
        port=config.REDIS_PORT,
        db=0,
        password=config.REDIS_PASSWORD or None,
        ssl=config.REDIS_TLS,
        socket_keepalive=True,
        health_check_interval=30,
    )


def publish_status(
    job_id: str,
    status: JobStatusEnum,
    progress: float,
    *,
    cuts: list[dict] | None = None,
    drafts: list[dict] | None = None,
    error: str | None = None,
    client: Any | None = None,
) -> None:
    """Mantém exatamente o contrato atual: SET + PUBLISH no Redis."""
    payload = JobStatusProgressPayload(
        job_id=job_id,
        status=status,
        progress_percent=progress,
        cuts=[RenderedCut(**cut) for cut in cuts] if cuts else None,
        drafts=[DraftCut(**draft) for draft in drafts] if drafts else None,
        error_message=error,
    )
    redis_client = client if client is not None else create_redis_client()
    serialized = payload.model_dump_json()
    redis_client.set(f"job:{job_id}:status", serialized)
    redis_client.publish(f"opusclip:events:{job_id}", serialized)
    print(f"[Workflow Job #{job_id}] Status: {status.value} | Progresso: {progress:.1f}%")


def progress_callback(job_id: str, client: Any | None = None):
    redis_client = client

    def _callback(status: JobStatusEnum, progress: float, cuts=None, error=None, drafts=None):
        nonlocal redis_client
        if redis_client is None:
            redis_client = create_redis_client()
        publish_status(
            job_id,
            status,
            progress,
            cuts=cuts,
            drafts=drafts,
            error=error,
            client=redis_client,
        )

    return _callback


def try_publish_failed(job_id: str, error: BaseException) -> None:
    """Não mascara a falha original caso o Redis também esteja indisponível."""
    try:
        publish_status(job_id, JobStatusEnum.FAILED, 0.0, error=str(error))
    except Exception as publish_error:
        print(f"[!] Job #{job_id}: falha também ao publicar FAILED: {publish_error}")
