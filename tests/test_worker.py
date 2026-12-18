import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from schemas import CreateJobPayload
from worker import cleanup_uploaded_video, main, process_job


def _payload():
    return CreateJobPayload(job_id="test-job-777", video_url_or_path="/videos/test.mkv")


def test_process_job_publishes_completed_with_cuts_on_success():
    mock_redis = MagicMock()
    fake_cuts = [{"title": "Corte 1", "duration_sec": 20.0, "score": 91, "mp4_filename": "a.mp4", "xml_filename": "a.xml"}]

    with patch("worker.run_pipeline", return_value=fake_cuts) as mock_pipeline:
        process_job(mock_redis, _payload())

    mock_pipeline.assert_called_once()
    assert mock_redis.publish.call_count >= 2

    last_call_args = mock_redis.publish.call_args_list[-1]
    channel = last_call_args[0][0]
    data = json.loads(last_call_args[0][1])

    assert channel == "opusclip:events:test-job-777"
    assert data["status"] == "COMPLETED"
    assert data["progress_percent"] == 100.0
    assert data["cuts"][0]["title"] == "Corte 1"
    assert data["error_message"] is None


def test_process_job_removes_uploaded_original_after_success(tmp_path):
    original = tmp_path / "uploads" / "video.mkv"
    original.parent.mkdir()
    original.write_bytes(b"video")
    payload = CreateJobPayload(job_id="test-job-upload", video_url_or_path=str(original))
    mock_redis = MagicMock()

    with patch("worker.config.UPLOAD_DIR", original.parent), patch("worker.run_pipeline", return_value=[]):
        process_job(mock_redis, payload)

    assert not original.exists()


def test_cleanup_does_not_remove_external_original(tmp_path):
    original = tmp_path / "video.mkv"
    original.write_bytes(b"video")

    with patch("worker.config.UPLOAD_DIR", tmp_path / "uploads"):
        cleanup_uploaded_video(str(original))

    assert original.exists()


def test_process_job_publishes_failed_when_pipeline_raises():
    mock_redis = MagicMock()

    with patch("worker.run_pipeline", side_effect=RuntimeError("Nenhuma fala reconhecida")):
        process_job(mock_redis, _payload())

    last_call_args = mock_redis.publish.call_args_list[-1]
    data = json.loads(last_call_args[0][1])

    assert data["status"] == "FAILED"
    assert data["error_message"] == "Nenhuma fala reconhecida"
    assert data["cuts"] is None


def test_process_job_does_not_let_a_redis_failure_on_queued_escape():
    """Bug real: o BLPOP já tirou o job da fila quando process_job começa.
    O cb(QUEUED) escreve no Redis, e essa escrita ficava FORA do try -- se
    a conexão estivesse morta (acontecia direto: "Timeout reading from
    socket" numa conexão ociosa), a exceção subia pro loop de main(), virava
    uma linha de log, e o job sumia sem ser processado nem devolvido."""
    mock_redis = MagicMock()
    mock_redis.set.side_effect = ConnectionError("Timeout reading from socket")

    with patch("worker.run_pipeline") as mock_pipeline:
        process_job(mock_redis, _payload())  # não pode propagar

    mock_pipeline.assert_not_called()


def test_process_job_survives_redis_failing_on_the_failed_publish_too():
    """Se o Redis está fora, publicar o FAILED também falha -- isso não pode
    virar uma segunda exceção não tratada em cima da primeira."""
    mock_redis = MagicMock()
    mock_redis.set.side_effect = ConnectionError("Timeout reading from socket")

    with patch("worker.run_pipeline", side_effect=RuntimeError("falha original")):
        process_job(mock_redis, _payload())  # não pode propagar


def test_main_polls_with_non_blocking_lpop_not_blpop():
    """Bug real, medido: o port-forward do Docker Desktop no Windows não
    entrega a resposta de comandos bloqueantes do Redis. Um
    `BLPOP timeout=5` numa fila vazia (estado normal de worker ocioso)
    travava ~59s e estourava "Timeout reading from socket"; se um job
    chegasse durante essa leitura quebrada, saía da fila e sumia. O loop
    tem que usar LPOP não-bloqueante + sleep."""
    mock_redis = MagicMock()
    job_json = json.dumps({"job_id": "j1", "video_url_or_path": "/v.mkv"}).encode()
    # Primeiro ciclo: fila vazia (dorme). Segundo: um job. Depois, para o loop.
    mock_redis.lpop.side_effect = [None, job_json, KeyboardInterrupt()]

    with patch("worker.redis.Redis", return_value=mock_redis), \
         patch("worker.process_job") as mock_process, \
         patch("worker.time.sleep") as mock_sleep:
        main()

    mock_redis.blpop.assert_not_called()
    assert mock_redis.lpop.call_count == 3
    mock_sleep.assert_called()  # dormiu no ciclo de fila vazia
    mock_process.assert_called_once()
    assert mock_process.call_args[0][1].job_id == "j1"
