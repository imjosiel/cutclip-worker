"""Ponte Kaggle: dataset privado como storage temporário + notebook com GPU
para as etapas pesadas (Stage 3 YOLO + Stage 4 NVENC).

O dataset é criado com o vídeo e um `job.json` (títulos aprovados, preset e
id), o notebook lê de `/kaggle/input/<slug>/`, grava os cortes em
`/kaggle/working/out/`, e a API baixa o output. Tudo é privado e apagado no
fim — sem storage de terceiros, sem R2, sem Telegram.
"""
import json
import os
import shutil
import time
from pathlib import Path

import config

DATASET_STATUS_TIMEOUT_SEC = 900.0
KERNEL_STATUS_TIMEOUT_SEC = 43200.0
POLL_INTERVAL_SEC = 15.0


def _api():
    if not config.KAGGLE_API_TOKEN:
        raise RuntimeError("KAGGLE_API_TOKEN não configurado (.env do worker).")
    os.environ["KAGGLE_API_TOKEN"] = config.KAGGLE_API_TOKEN
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    return api


def _dataset_slug(job_id: str) -> str:
    owner = config.KAGGLE_USERNAME or "scryter"
    return f"{owner}/cutclip-{job_id.replace('-', '')[:24]}"


def _dataset_dir_name(job_id: str) -> str:
    return _dataset_slug(job_id).split("/")[-1]


def prepare_job_folder(
    work_dir: Path, job_id: str, video_path: Path, job_info: dict
) -> Path:
    """Monta a pasta que vira o dataset privado: vídeo + job.json + metadata."""
    folder = work_dir / "dataset"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    shutil.copyfile(video_path, folder / "video.mp4")

    with open(folder / "job.json", "w", encoding="utf-8") as f:
        json.dump(job_info, f, ensure_ascii=False, indent=2)

    slug = _dataset_slug(job_id)
    metadata = {
        "title": f"CutClip {job_id[:8]}",
        "subtitle": "Dataset privado temporario para renderizacao CutClip",
        "description": "Video e parametros de um job CutClip. Apagado apos o processamento.",
        "id": slug,
        "licenses": [{"name": "CC0-1.0"}],
    }
    with open(folder / "dataset-metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    return folder


def create_dataset(api, folder: Path, job_id: str) -> str:
    slug = _dataset_slug(job_id)
    print(f"[Kaggle] Criando dataset privado {slug}...")
    try:
        # dir_mode="zip" empacota subpastas (worker_code/) — o Kaggle
        # descompacta automaticamente e o notebook encontra os .py.
        api.dataset_create_new(
            str(folder), public=False, quiet=True, convert_to_csv=False, dir_mode="zip"
        )
    except Exception as e:
        # Se o dataset já existe (retry após timeout), atualiza a versão em vez
        # de falhar — evita duplicar upload.
        print(f"[Kaggle] dataset_create_new falhou ({e}); tentando nova versão...")
        api.dataset_create_version(
            str(folder), "retry", quiet=True, convert_to_csv=False,
            delete_old_versions=True, dir_mode="zip"
        )
    deadline = time.monotonic() + DATASET_STATUS_TIMEOUT_SEC
    while time.monotonic() < deadline:
        try:
            status = str(api.dataset_status(slug) or "").lower()
        except Exception as e:
            # Logo após criar, o endpoint de status pode responder 403/404
            # enquanto o processamento não registra o dataset — retry.
            status = f"aguardando ({str(e)[:80]})"
        if "complete" in status or "active" in status or "ready" in status:
            print(f"[Kaggle] Dataset {slug} pronto ({status}).")
            return slug
        if "fail" in status or "error" in status or "cancel" in status:
            raise RuntimeError(f"Dataset {slug} falhou no processamento: {status}")
        time.sleep(POLL_INTERVAL_SEC)
    raise RuntimeError(f"Timeout esperando o dataset {slug} ficar pronto.")


def push_kernel(api, work_dir: Path, job_id: str, code_file: Path, timeout_sec: int = 43200) -> str:
    folder = work_dir / "kernel"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    shutil.copyfile(code_file, folder / "cutclip_render.py")

    safe = job_id.replace("-", "")[:24]
    slug = _dataset_slug(job_id)
    kernel_slug = f"{config.KAGGLE_USERNAME or 'scryter'}/cutclip-render-{safe}"
    # O título tem que slugificar exatamente pro id, senão a API devolve 409.
    metadata = {
        "id": kernel_slug,
        "title": f"Cutclip Render {safe}",
        "code_file": "cutclip_render.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [slug],
    }
    with open(folder / "kernel-metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"[Kaggle] Enviando notebook {kernel_slug} (GPU T4, timeout {timeout_sec}s)...")
    api.kernels_push(str(folder), timeout=str(timeout_sec))
    return kernel_slug


def wait_kernel(api, kernel_slug: str, timeout_sec: float = KERNEL_STATUS_TIMEOUT_SEC) -> str:
    deadline = time.monotonic() + timeout_sec
    last = ""
    while time.monotonic() < deadline:
        try:
            status = str(api.kernels_status(kernel_slug) or "")
        except Exception as e:
            status = f"erro ao consultar: {e}"
        if status != last:
            print(f"[Kaggle] Notebook {kernel_slug}: {status}")
            last = status
        try:
            parsed = json.loads(status)
            state = str(parsed.get("status", status)).lower()
        except (TypeError, ValueError):
            state = status.lower()
        if "complete" in state:
            return "COMPLETE"
        if "error" in state or "fail" in state or "cancel" in state:
            try:
                logs = api.kernels_logs(kernel_slug)
                print(f"[Kaggle] Logs:\n{str(logs)[-6000:]}")
            except Exception:
                pass
            raise RuntimeError(f"Notebook {kernel_slug} falhou: {status}")
        time.sleep(POLL_INTERVAL_SEC)
    raise RuntimeError(f"Timeout esperando o notebook {kernel_slug}.")


def download_output(api, kernel_slug: str, dest_dir: Path) -> list[str]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Kaggle] Baixando output de {kernel_slug} para {dest_dir}...")
    files, _ = api.kernels_output(kernel_slug, str(dest_dir), force=True, quiet=True)
    # A API devolve caminhos como "<dest>/out/arquivo" (mantém a estrutura
    # de /kaggle/working). Normaliza pra lista de nomes e garante que os
    # arquivos estejam em dest_dir/out/.
    names: list[str] = []
    for f in files:
        p = Path(f)
        names.append(str(p.relative_to(dest_dir)).replace("\\", "/"))
    print(f"[Kaggle] {len(names)} arquivo(s) baixado(s): {names}")
    return names


WORKER_CODE_FILES = [
    "config.py", "artifact_schemas.py", "schemas.py", "clip_naming.py",
    "subject_tracking.py", "stage4_render.py", "ffmpeg_render.py", "title_card.py",
    "captions.py", "export_nle_xml.py", "clip_selection.py",
]
KAGGLE_CODE_DIR = Path(__file__).parent


def prepare_render_dataset(
    work_dir: Path,
    job_id: str,
    video_path: Path,
    candidate_pool,
    duration_preset: str,
    titles: dict[str, str],
) -> Path:
    """Monta o dataset privado com tudo que o notebook de render precisa."""
    folder = work_dir / "dataset"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)

    shutil.copyfile(video_path, folder / "video.mp4")

    with open(folder / "job.json", "w", encoding="utf-8") as f:
        json.dump({
            "job_id": job_id,
            "duration_preset": duration_preset,
            "titles": titles,
        }, f, ensure_ascii=False, indent=2)

    with open(folder / "candidate_pool.json", "w", encoding="utf-8") as f:
        f.write(candidate_pool.model_dump_json(indent=2))

    code_dir = folder / "worker_code"
    code_dir.mkdir()
    missing = []
    for name in WORKER_CODE_FILES:
        src = KAGGLE_CODE_DIR / name
        if src.exists():
            shutil.copyfile(src, code_dir / name)
        else:
            missing.append(name)
    if missing:
        raise RuntimeError(f"Arquivos do worker ausentes: {missing}")

    yolo = KAGGLE_CODE_DIR / "yolov8n.pt"
    if yolo.exists():
        shutil.copyfile(yolo, folder / "yolov8n.pt")

    slug = _dataset_slug(job_id)
    metadata = {
        "title": f"CutClip {job_id[:8]}",
        "subtitle": "Dataset privado temporario para renderizacao CutClip",
        "description": "Video, candidatos e titulos aprovados. Apagado apos o processamento.",
        "id": slug,
        "licenses": [{"name": "CC0-1.0"}],
    }
    with open(folder / "dataset-metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    return folder


def render_job_on_kaggle(
    job_id: str,
    video_path: Path,
    candidate_pool,
    duration_preset: str,
    titles: dict[str, str],
    work_root: Path | None = None,
    output_dir: Path | None = None,
    include_caption_outputs: bool = False,
) -> list[dict]:
    """Orquestra o render remoto e devolve os cortes no formato da API,
    copiando os arquivos baixados para o OUTPUT_DIR local."""
    api = _api()
    work_dir = work_root or (Path(config.OUTPUT_DIR) / "_kaggle_jobs" / job_id)
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)

    folder = prepare_render_dataset(
        work_dir, job_id, video_path, candidate_pool, duration_preset, titles
    )
    size_mb = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()) / (1024 * 1024)
    print(f"[Kaggle] Dataset de render preparado ({size_mb:.1f} MB).")

    slug = create_dataset(api, folder, job_id)
    kernel = push_kernel(
        api, work_dir, job_id, KAGGLE_CODE_DIR / "kaggle_render.py"
    )
    # NÃO usar try/finally aqui: se o download falhar, o kernel/dataset
    # precisam ficar no Kaggle pra permitir retry manual. O cleanup só
    # acontece depois que todos os arquivos foram copiados com sucesso.
    wait_kernel(api, kernel)
    dest = work_dir / "output"
    files = download_output(api, kernel, dest)

    result_path = dest / "out" / "result.json"
    if not result_path.exists():
        # compat: versões antigas gravavam na raiz
        result_path = dest / "result.json"
    if not result_path.exists():
        raise RuntimeError("result.json não veio no output do Kaggle.")

    with open(result_path, encoding="utf-8") as f:
        result = json.load(f)
    cuts = result.get("cuts", [])
    if not cuts:
        raise RuntimeError("Nenhum corte renderizado no output do Kaggle.")

    # Copia MP4/XML pro OUTPUT_DIR local (onde a API os serve). O workflow
    # cloud informa outro destino temporário e também precisa das legendas.
    # O kernels_output preserva a estrutura de /kaggle/working, então os
    # arquivos podem estar em out/, output/01_clips_verticais/, etc.
    target_output = Path(output_dir) if output_dir is not None else Path(config.OUTPUT_DIR)
    for sub, key in (
        ("01_clips_verticais", "mp4_filename"),
        ("02_xml_premiere_davinci", "xml_filename"),
    ):
        target = target_output / sub
        target.mkdir(parents=True, exist_ok=True)
        for cut in cuts:
            name = Path(cut[key]).name
            matches = [p for p in dest.rglob(name) if p.is_file()]
            src = matches[0] if matches else None
            if src is None:
                raise RuntimeError(f"Arquivo {name} não veio no output do Kaggle.")
            shutil.copyfile(src, target / name)

    if include_caption_outputs:
        target = target_output / "03_legendas_ass"
        target.mkdir(parents=True, exist_ok=True)
        caption_names = [
            Path(name).name for name in result.get("files", [])
            if str(name).endswith((".ass", ".title.png"))
        ]
        for name in caption_names:
            matches = [p for p in dest.rglob(name) if p.is_file()]
            src = matches[0] if matches else None
            if src is None:
                raise RuntimeError(f"Arquivo {name} não veio no output do Kaggle.")
            shutil.copyfile(src, target / name)

    print(f"[Kaggle] {len(cuts)} corte(s) copiado(s) para {target_output}.")
    # Só apaga kernel/dataset depois que tudo foi baixado e copiado com sucesso.
    # Se falhar antes, eles ficam no Kaggle pra retry manual.
    cleanup(api, job_id, kernel)
    return cuts


def cleanup(api, job_id: str, kernel_slug: str) -> None:
    for label, fn in (
        ("notebook", lambda: api.kernels_delete(kernel_slug, no_confirm=True)),
        ("dataset", lambda: api.dataset_delete(None, _dataset_slug(job_id).split("/")[-1], no_confirm=True)),
    ):
        try:
            fn()
            print(f"[Kaggle] {label} removido.")
        except Exception as e:
            print(f"[Kaggle] aviso: falha ao remover {label}: {e}")
