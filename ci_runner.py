"""Entrypoint das automações do GitHub Actions.

`analyze` roda quando o projeto é criado. `render` roda depois que a API grava
os títulos aprovados no Redis. `rerender` (Fase 2) re-renderiza um corte só
a partir do editor/kit de marca, reaproveitando os artefatos do B2. Nenhum
deles mantém uma instância viva enquanto o usuário revisa/edita.
"""
import argparse
import json
import os
import time
from typing import Any

from cloud_status import create_redis_client, try_publish_failed
from rerender import rerender_job
from storage import S3Store, analysis_key, validate_job_id
from workflow import (
    analyze_job,
    publish_awaiting_titles,
    publish_completed,
    render_approved_job,
)

TITLE_WAIT_TIMEOUT_SEC = 600.0
TITLE_POLL_INTERVAL_SEC = 2.0


def _job_payload() -> dict[str, Any]:
    raw = os.getenv("CUTCLIP_JOB_JSON")
    if not raw:
        raise RuntimeError("CUTCLIP_JOB_JSON não foi fornecido.")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise RuntimeError("CUTCLIP_JOB_JSON deve ser um objeto JSON.")
    return data


def _read_analysis(job_id: str) -> dict:
    data = S3Store().download_json(analysis_key(job_id))
    if not isinstance(data, dict):
        raise RuntimeError("analysis.json inválido no storage.")
    return data


def _read_approved_titles(job_id: str) -> dict[str, str]:
    """A API escreve as overrides antes de disparar o workflow de render."""
    client = create_redis_client()
    key = f"job:{job_id}:title_overrides"
    deadline = time.monotonic() + TITLE_WAIT_TIMEOUT_SEC
    while time.monotonic() < deadline:
        raw = client.get(key)
        if raw:
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise RuntimeError("Títulos aprovados inválidos no Redis.")
            return {str(k): str(v) for k, v in data.items()}
        time.sleep(TITLE_POLL_INTERVAL_SEC)
    raise RuntimeError("Tempo esgotado aguardando os títulos aprovados no Redis.")


def run_analyze() -> None:
    job = _job_payload()
    job_id = str(job.get("job_id", "unknown"))
    try:
        analysis = analyze_job(job)
        publish_awaiting_titles(analysis)
    except Exception as error:
        try_publish_failed(job_id, error)
        raise


def run_render() -> None:
    job = _job_payload()
    job_id = validate_job_id(str(job.get("job_id", "")))
    try:
        analysis = _read_analysis(job_id)
        titles = _read_approved_titles(job_id)
        rendered = render_approved_job(analysis, titles)
        publish_completed(rendered)
    except Exception as error:
        try_publish_failed(job_id, error)
        raise


def run_rerender() -> None:
    job = _job_payload()
    job_id = str(job.get("job_id", "unknown"))
    cut_id = str(job["cut_id"]) if job.get("cut_id") else None
    candidate_id = str(job["candidate_id"]) if job.get("candidate_id") else None
    try:
        rerender_job(job)
    except Exception as error:
        # FAILED só deste corte (ids no payload): os outros cortes e o
        # projeto continuam como estavam.
        try_publish_failed(
            job_id,
            error,
            rerender_cut_id=cut_id,
            rerender_candidate_id=candidate_id,
        )
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("analyze", "render", "rerender"))
    args = parser.parse_args()
    if args.stage == "analyze":
        run_analyze()
    elif args.stage == "rerender":
        run_rerender()
    else:
        run_render()


if __name__ == "__main__":
    main()
