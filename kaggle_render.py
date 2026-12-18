"""Notebook que roda no Kaggle (GPU T4) — Stage 3 + Stage 4.

Recebe do dataset privado:
  - video.mp4
  - job.json        {job_id, duration_preset, titles: {candidate_id: titulo}}
  - candidate_pool.json
  - worker_code/    (código do worker: config, stage3, stage4, etc.)
  - yolov8n.pt      (peso do YOLO)
  - font.ttf        (opcional, fonte Arial Black / DejaVu)

Grava em /kaggle/working/out/:
  - os MP4s, XMLs e .ass com os nomes finais ({nota} - {titulo} - Rev. Fabricio)
  - result.json com a lista de cortes no formato do RenderedCut da API
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")


def _find_dataset_dir() -> Path:
    matches = list(INPUT.rglob("job.json"))
    if not matches:
        raise RuntimeError("job.json não encontrado em /kaggle/input")
    return matches[0].parent


data_dir = _find_dataset_dir()
print("[Kaggle Render] dataset:", data_dir)
print("[Kaggle Render] arquivos:", [p.name for p in data_dir.iterdir()])

with open(data_dir / "job.json", encoding="utf-8") as f:
    job = json.load(f)

# Config do worker sem .env: tudo por variável de ambiente.
os.environ["OUTPUT_DIR"] = str(WORK / "output")
os.environ["UPLOAD_DIR"] = str(data_dir)
# Se a imagem de orquestração não incluir o peso, o Ultralytics baixa o
# yolov8n.pt oficial dentro do Kaggle (que tem internet), nunca no Render.
yolo_path = data_dir / "yolov8n.pt"
os.environ["YOLO_MODEL_PATH"] = str(yolo_path) if yolo_path.exists() else "yolov8n.pt"
if (data_dir / "font.ttf").exists():
    os.environ["FONT_PATH"] = str(data_dir / "font.ttf")

# O Kaggle descompacta diretórios do dataset automaticamente: o worker_code
# chega como pasta OU como worker_code.zip, dependendo do dir_mode usado.
import zipfile  # noqa: E402

worker_code = data_dir / "worker_code"
if not worker_code.exists():
    zipped = data_dir / "worker_code.zip"
    if not zipped.exists():
        raise RuntimeError(f"worker_code não encontrado em {data_dir}")
    worker_code = WORK / "worker_code"
    with zipfile.ZipFile(zipped) as zf:
        zf.extractall(WORK)
sys.path.insert(0, str(worker_code))
print("[Kaggle Render] worker_code:", sorted(p.name for p in worker_code.iterdir()))

import config  # noqa: E402
from artifact_schemas import CandidatePoolArtifact  # noqa: E402
from schemas import ClipDurationPreset  # noqa: E402
from subject_tracking import run_stage3_track_and_reframe  # noqa: E402
from stage4_render import run_stage4_render_edits  # noqa: E402

with open(data_dir / "candidate_pool.json", encoding="utf-8") as f:
    pool = CandidatePoolArtifact(**json.load(f))

# Aplica os títulos aprovados pelo usuário antes de qualquer renderização.
overrides = job.get("titles") or {}
for cand in pool.candidates:
    edited = overrides.get(cand.candidate_id)
    if edited and str(edited).strip():
        cand.title = str(edited).strip()

preset = ClipDurationPreset(job.get("duration_preset", "medium"))
video_path = data_dir / "video.mp4"
artifacts_dir = WORK / "artifacts"
artifacts_dir.mkdir(parents=True, exist_ok=True)

# O Stage 3 usa YOLO — garantir ultralytics instalado (internet habilitada).
try:
    import ultralytics  # noqa: F401
except ImportError:
    print("[Kaggle Render] instalando ultralytics...")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "ultralytics"],
        check=True,
    )

print(f"[Kaggle Render] Stage 3: {len(pool.candidates)} corte(s), preset={preset.value}")
edits = run_stage3_track_and_reframe(pool, video_path, artifacts_dir, preset)

print("[Kaggle Render] Stage 4: renderizando...")
cuts = run_stage4_render_edits(pool, edits, video_path, config.OUTPUT_DIR)

# Copia tudo pra /kaggle/working/out (é o que o kernels_output baixa).
out = WORK / "out"
out.mkdir(parents=True, exist_ok=True)
copied = []
for sub, exts in (
    ("01_clips_verticais", (".mp4", ".cmd.txt")),
    ("02_xml_premiere_davinci", (".xml",)),
    ("03_legendas_ass", (".ass", ".title.png")),
):
    src_dir = config.OUTPUT_DIR / sub
    if not src_dir.exists():
        continue
    for p in src_dir.iterdir():
        if p.is_file() and p.name.endswith(exts):
            shutil.copyfile(p, out / p.name)
            copied.append(p.name)

result = {"job_id": job["job_id"], "cuts": cuts, "files": copied}
with open(out / "result.json", "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)

print(f"[Kaggle Render] OK: {len(cuts)} corte(s), {len(copied)} arquivo(s).")
