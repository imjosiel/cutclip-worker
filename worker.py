import json
import time

import redis

import config
from pipeline import run_pipeline
from schemas import CreateJobPayload, JobStatusEnum, JobStatusProgressPayload, RenderedCut

POLL_INTERVAL_SEC = 1.0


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

    print(f"\n[+] Executando pipeline de IA no vídeo: {job_payload.video_url_or_path} "
          f"(predefinição de duração: {job_payload.duration_preset.value})...")
    try:
        # O QUEUED tem que ficar DENTRO do try: ele escreve no Redis, e se
        # essa escrita falhar (conexão ociosa que expirou, por exemplo), o
        # job já saiu da fila pelo BLPOP -- sem isso aqui a exceção sobe pro
        # loop de main(), vira uma linha de log, e o job desaparece sem
        # nunca ser processado nem devolvido pra fila.
        cb(JobStatusEnum.QUEUED, 5.0)
        cuts = run_pipeline(job_payload.video_url_or_path, cb, duration_preset=job_payload.duration_preset)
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
    print(f"[OK] Job #{job_id} concluído! {len(cuts)} cortes gerados com sucesso.")


def main():
    print("CutClip GPU Worker ativo.")
    print(f"Escutando a fila '{config.QUEUE_NAME}' no Redis ({config.REDIS_HOST}:{config.REDIS_PORT})...")

    r = redis.Redis(
        host=config.REDIS_HOST,
        port=config.REDIS_PORT,
        db=0,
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
