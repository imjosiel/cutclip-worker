import json
import time

import redis

import config
from pipeline import run_pipeline
from schemas import CreateJobPayload, JobStatusEnum, JobStatusProgressPayload, RenderedCut


def make_progress_callback(r: redis.Redis, job_id: str):
    def _cb(status: JobStatusEnum, progress: float, cuts=None, error: str = None):
        payload = JobStatusProgressPayload(
            job_id=job_id,
            status=status,
            progress_percent=progress,
            cuts=[RenderedCut(**c) for c in cuts] if cuts else None,
            error_message=error,
        )
        r.set(f"job:{job_id}:status", payload.model_dump_json())
        r.publish(f"opusclip:events:{job_id}", payload.model_dump_json())
        print(f"[Worker Job #{job_id}] Status: {status.value} | Progresso: {progress:.1f}%")
    return _cb


def process_job(r: redis.Redis, job_payload: CreateJobPayload) -> None:
    job_id = job_payload.job_id
    cb = make_progress_callback(r, job_id)
    cb(JobStatusEnum.QUEUED, 5.0)

    print(f"\n[+] Executando pipeline de IA no vídeo: {job_payload.video_url_or_path} "
          f"(predefinição de duração: {job_payload.duration_preset.value})...")
    try:
        cuts = run_pipeline(job_payload.video_url_or_path, cb, duration_preset=job_payload.duration_preset)
    except Exception as e:
        print(f"[!] Job #{job_id} falhou: {e}")
        cb(JobStatusEnum.FAILED, 0.0, error=str(e))
        return

    cb(JobStatusEnum.COMPLETED, 100.0, cuts=cuts)
    print(f"[OK] Job #{job_id} concluído! {len(cuts)} cortes gerados com sucesso.")


def main():
    print("CutClip GPU Worker ativo.")
    print(f"Escutando a fila '{config.QUEUE_NAME}' no Redis ({config.REDIS_HOST}:{config.REDIS_PORT})...")

    r = redis.Redis(host=config.REDIS_HOST, port=config.REDIS_PORT, db=0)

    while True:
        try:
            job_raw = r.blpop(config.QUEUE_NAME, timeout=5)
            if job_raw:
                _, job_data = job_raw
                data_dict = json.loads(job_data.decode("utf-8"))
                job_payload = CreateJobPayload(**data_dict)
                process_job(r, job_payload)
        except KeyboardInterrupt:
            print("\n[!] Encerrando worker...")
            break
        except Exception as e:
            print(f"[!] Erro no loop do worker: {e}")
            time.sleep(1)


if __name__ == "__main__":
    main()
