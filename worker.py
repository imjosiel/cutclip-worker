import json
import time
from datetime import datetime, timezone
from pathlib import Path

import redis

import config
from artifact_schemas import cut_metadata
from pipeline import run_pipeline
from schemas import CreateJobPayload, DraftCut, JobStatusEnum, JobStatusProgressPayload, RenderedCut

POLL_INTERVAL_SEC = 1.0
ERROR_BACKOFF_SEC = 5.0


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"[{ts}] {msg}", flush=True)


def _dlq_name() -> str:
    return f"{config.QUEUE_NAME}:failed"


def cleanup_uploaded_video(video_path: str) -> None:
    path = Path(video_path).resolve()
    try:
        path.relative_to(config.UPLOAD_DIR)
    except ValueError:
        return

    if path.is_file():
        path.unlink()
        print(f"[+] Original removido após processamento: {path}")


def make_progress_callback(r: redis.Redis, job_id: str):
    def _cb(status: JobStatusEnum, progress: float, cuts=None, error: str = None, drafts=None):
        payload = JobStatusProgressPayload(
            job_id=job_id,
            status=status,
            progress_percent=progress,
            cuts=[RenderedCut(**c) for c in cuts] if cuts else None,
            drafts=[DraftCut(**d) for d in drafts] if drafts else None,
            error_message=error,
        )
        r.set(f"job:{job_id}:status", payload.model_dump_json())
        r.publish(f"opusclip:events:{job_id}", payload.model_dump_json())
        print(f"[Worker Job #{job_id}] Status: {status.value} | Progresso: {progress:.1f}%")
    return _cb


def process_job(r: redis.Redis, job_payload: CreateJobPayload) -> None:
    job_id = job_payload.job_id
    cb = make_progress_callback(r, job_id)

    print(f"\n[+] Executando pipeline de IA no vídeo: {job_payload.video_url_or_path} "
          f"(predefinição de duração: {job_payload.duration_preset.value})...")

    def _wait_for_titles(candidate_pool):
        """Publica os títulos propostos e bloqueia até a API gravar as
        edições aprovadas em `job:{job_id}:title_overrides` (um JSON
        {candidate_id: titulo}). Nada é renderizado antes disso."""
        drafts = [
            {
                "candidate_id": c.candidate_id,
                "title": c.title,
                "duration_sec": c.duration_sec,
                "score": max(0, min(100, round(c.quality_score * 100))),
                **{k: v for k, v in cut_metadata(c).items() if k != "candidate_id"},
            }
            for c in candidate_pool.candidates
        ]
        cb(JobStatusEnum.AWAITING_TITLES, 40.0, drafts=drafts)

        key = f"job:{job_id}:title_overrides"
        deadline = time.monotonic() + config.TITLE_APPROVAL_TIMEOUT_SEC
        while time.monotonic() < deadline:
            raw = r.get(key)
            if raw is not None:
                try:
                    overrides = json.loads(raw)
                    if not isinstance(overrides, dict):
                        raise ValueError("esperado um objeto {candidate_id: titulo}")
                    result = {str(k): str(v) for k, v in overrides.items()}
                    # Chave reservada: o pipeline precisa do id pra nomear o
                    # dataset/notebook no Kaggle sem receber outro parâmetro.
                    result["__job_id__"] = job_id
                    return result
                except (TypeError, ValueError) as e:
                    raise RuntimeError(f"Títulos aprovados inválidos: {e}") from e
            time.sleep(1.0)
        raise RuntimeError("Tempo esgotado aguardando a aprovação dos títulos.")

    try:
        # O QUEUED tem que ficar DENTRO do try: ele escreve no Redis, e se
        # essa escrita falhar (conexão ociosa que expirou, por exemplo), o
        # job já saiu da fila pelo BLPOP -- sem isso aqui a exceção sobe pro
        # loop de main(), vira uma linha de log, e o job desaparece sem
        # nunca ser processado nem devolvido pra fila.
        cb(JobStatusEnum.QUEUED, 5.0)
        cuts = run_pipeline(
            job_payload.video_url_or_path,
            cb,
            duration_preset=job_payload.duration_preset,
            approval_wait=_wait_for_titles,
            editorial_focus=job_payload.editorial_focus,
        )
    except Exception as e:
        print(f"[!] Job #{job_id} falhou: {e}")
        try:
            cb(JobStatusEnum.FAILED, 0.0, error=str(e))
        except Exception as cb_error:
            # Publicar o FAILED também depende do Redis. Se nem isso passa,
            # pelo menos não engole o job em silêncio no log.
            print(f"[!] Job #{job_id}: falha também ao publicar o status FAILED: {cb_error}")
        return

    cb(JobStatusEnum.COMPLETED, 100.0, cuts=cuts)
    try:
        cleanup_uploaded_video(job_payload.video_url_or_path)
    except OSError as e:
        print(f"[!] Não foi possível remover o original {job_payload.video_url_or_path}: {e}")
    print(f"[OK] Job #{job_id} concluído! {len(cuts)} cortes gerados com sucesso.")


def main():
    print("CutClip GPU Worker ativo.")
    print(f"Escutando a fila '{config.QUEUE_NAME}' no Redis ({config.REDIS_HOST}:{config.REDIS_PORT})...")
    print(f"[Boot] LLM provider={config.LLM_PROVIDER} model={config.LLM_MODEL} "
          f"base_url={config.LLM_BASE_URL or '-'} output={config.OUTPUT_DIR}")

    r = redis.Redis(
        host=config.REDIS_HOST,
        port=config.REDIS_PORT,
        db=0,
        password=config.REDIS_PASSWORD or None,
        ssl=config.REDIS_TLS,
        socket_keepalive=True,
        health_check_interval=30,
    )

    while True:
        try:
            # LPOP + sleep em vez de BLPOP: o port-forward do Docker Desktop
            # no Windows não entrega a resposta de comandos BLOQUEANTES do
            # Redis. Medido: com item na fila o BLPOP volta em 0.00s, mas na
            # fila vazia um `BLPOP timeout=5` trava ~59s e estoura com
            # "Timeout reading from socket" -- que é o estado normal de um
            # worker ocioso. Pior: se um job chega durante essa leitura
            # quebrada, o servidor tira ele da fila mas a resposta se perde,
            # e o job some sem nunca ser processado. Comando não-bloqueante
            # atravessa o proxy normalmente; o custo é até POLL_INTERVAL_SEC
            # de latência pra pegar um job, irrelevante num pipeline de
            # render de vídeo.
            job_data = r.lpop(config.QUEUE_NAME)
            if job_data is None:
                time.sleep(POLL_INTERVAL_SEC)
                continue
            try:
                data_dict = json.loads(job_data.decode("utf-8"))
                job_payload = CreateJobPayload(**data_dict)
            except Exception as e:
                # Mensagem envenenada: sem isso ela seria perdida em silêncio
                # ou travaria o loop. Vai pra DLQ pra inspeção manual.
                log(f"[!] Payload inválido, movendo pra DLQ {_dlq_name()}: {e}")
                try:
                    r.rpush(_dlq_name(), job_data)
                except Exception as dlq_e:
                    log(f"[!] Falha ao gravar na DLQ: {dlq_e}")
                continue
            process_job(r, job_payload)
        except KeyboardInterrupt:
            log("\n[!] Encerrando worker...")
            break
        except redis.ConnectionError as e:
            log(f"[!] Redis fora do ar, retry em {ERROR_BACKOFF_SEC}s: {e}")
            time.sleep(ERROR_BACKOFF_SEC)
        except Exception as e:
            log(f"[!] Erro no loop do worker: {e}")
            time.sleep(ERROR_BACKOFF_SEC)


if __name__ == "__main__":
    main()
