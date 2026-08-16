import os
import time
import json
import redis
from dotenv import load_dotenv

load_dotenv()

from schemas import CreateJobPayload, JobStatusProgressPayload, JobStatusEnum
from real_pipeline import run_real_ai_pipeline

REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
QUEUE_NAME = "cutclip:media_jobs"


def publish_status(r: redis.Redis, job_id: str, status: JobStatusEnum, progress: float,
                   error: str = None, mp4_urls=None, xml_urls=None, result_cuts=None):
    payload = JobStatusProgressPayload(
        job_id=job_id,
        status=status,
        progress_percent=progress,
        result_mp4_urls=mp4_urls,
        result_xml_urls=xml_urls,
        result_cuts=result_cuts,
        error_message=error,
    )
    encoded = payload.model_dump_json()
    r.set(f"job:{job_id}:status", encoded)
    r.publish(f"cutclip:events:{job_id}", encoded)
    print(f"[Worker Job #{job_id}] Status: {status.value} | Progresso: {progress:.1f}%")


def publish_progress_callback(r: redis.Redis, job_id: str):
    def _cb(status: JobStatusEnum, progress: float, error: str = None):
        publish_status(r, job_id, status, progress, error=error)
    return _cb


def process_job(r: redis.Redis, job_payload: CreateJobPayload):
    job_id = job_payload.job_id
    video_src = job_payload.video_url_or_path

    print(f"\n[+] Executando Pipeline de IA no vídeo: {video_src}...")
    publish_status(r, job_id, JobStatusEnum.QUEUED, 0)

    try:
        cb = publish_progress_callback(r, job_id)
        cuts = run_real_ai_pipeline(video_src, job_payload.target_cut_count, cb, style_config=job_payload.style_config)

        mp4_urls = [cut.get("mp4_url", "") for cut in cuts if cut.get("mp4_url")]
        xml_urls = [cut.get("xml_url", "") for cut in cuts if cut.get("xml_url")]
        publish_status(
            r,
            job_id,
            JobStatusEnum.COMPLETED,
            100,
            mp4_urls=mp4_urls,
            xml_urls=xml_urls,
            result_cuts=cuts,
        )
        print(f"[✓] Job #{job_id} concluído! {len(cuts)} cortes gerados com sucesso.")
    except Exception as exc:
        publish_status(r, job_id, JobStatusEnum.FAILED, 0, error=str(exc))
        print(f"[!] Job #{job_id} falhou: {exc}")


def main():
    print("🚀 CutClip GPU Worker ativo (YOLOv8 + Whisper CUDA).")
    print(f"Escutando a fila '{QUEUE_NAME}' no Redis ({REDIS_HOST}:{REDIS_PORT})...")

    r = redis.Redis(
        host=REDIS_HOST,
        port=REDIS_PORT,
        db=0,
        socket_connect_timeout=5,
        socket_timeout=None,
        health_check_interval=30,
    )

    while True:
        try:
            job_raw = r.blpop(QUEUE_NAME, timeout=5)
            if job_raw:
                _, job_data = job_raw
                data_dict = json.loads(job_data.decode("utf-8"))
                job_payload = CreateJobPayload(**data_dict)
                process_job(r, job_payload)
        except KeyboardInterrupt:
            print("\n[!] Encerrando worker...")
            break
        except redis.exceptions.TimeoutError:
            # BLPOP may time out while the queue is idle. This is normal.
            continue
        except Exception as exc:
            print(f"[!] Erro no loop do worker: {exc}")
            time.sleep(1)


if __name__ == "__main__":
    main()
