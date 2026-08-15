import os
import sys
import time
import json
import redis
from schemas import CreateJobPayload, JobStatusProgressPayload, JobStatusEnum
from real_pipeline import run_real_ai_pipeline

REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
QUEUE_NAME = "opusclip:media_jobs"

def publish_progress_callback(r: redis.Redis, job_id: str):
    def _cb(status: JobStatusEnum, progress: float, error: str = None):
        payload = JobStatusProgressPayload(
            job_id=job_id,
            status=status,
            progress_percent=progress,
            error_message=error
        )
        r.set(f"job:{job_id}:status", payload.model_dump_json())
        r.publish(f"opusclip:events:{job_id}", payload.model_dump_json())
        print(f"[Worker Job #{job_id}] Status: {status.value} | Progresso: {progress:.1f}%")
    return _cb

def process_job(r: redis.Redis, job_payload: CreateJobPayload):
    job_id = job_payload.job_id
    video_src = job_payload.video_url_or_path
    
    print(f"\n[+] Executando Pipeline de IA no vídeo: {video_src}...")
    cb = publish_progress_callback(r, job_id)
    
    cuts = run_real_ai_pipeline(video_src, job_payload.target_cut_count, cb)
    print(f"[✓] Job #{job_id} concluído! {len(cuts)} cortes gerados com sucesso.")

def main():
    print(f"🚀 OpusClip GPU Worker ativo (YOLOv8 + Whisper CUDA).")
    print(f"Escutando a fila '{QUEUE_NAME}' no Redis ({REDIS_HOST}:{REDIS_PORT})...")
    
    r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=0)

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
        except Exception as e:
            print(f"[!] Erro no worker: {e}")
            time.sleep(1)

if __name__ == "__main__":
    main()
