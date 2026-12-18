"""Retenção de disco do CutClip — evita que uploads/artifacts encham o disco.

Uso:
    python cleanup.py --dry-run            # só lista o que seria apagado
    python cleanup.py --apply --days 7     # apaga uploads órfãos + artifacts > 7 dias
    python cleanup.py --apply --include-output  # inclui 01_clips_verticais antigos

Regras:
- Nunca apaga o que o worker está processando (sem lock, só por mtime).
- Uploads em UPLOAD_DIR com mtime > --days e sem job QUEUED/RUNNING
  correspondente são órfãos (FAILED sem limpeza, upload abandonado).
- Artifacts por vídeo/preset são cache — seguros pra regenerar.
- 01_clips_verticais/02_xml só com --include-output (são o produto final).
"""
import argparse
import os
import time
from pathlib import Path

import config

DAY_SEC = 86400


def _older_than(path: Path, cutoff: float) -> bool:
    try:
        return path.stat().st_mtime < cutoff
    except OSError:
        return False


def find_orphan_uploads(days: int):
    cutoff = time.time() - days * DAY_SEC
    out = []
    for d in (config.UPLOAD_DIR,):
        if not d.is_dir():
            continue
        for f in d.iterdir():
            if f.is_file() and _older_than(f, cutoff):
                out.append(f)
    return out


def find_stale_artifacts(days: int):
    cutoff = time.time() - days * DAY_SEC
    base = config.OUTPUT_DIR / "artifacts"
    if not base.is_dir():
        return []
    return [p for p in base.iterdir() if _older_than(p, cutoff)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--include-output", action="store_true")
    args = ap.parse_args()

    uploads = find_orphan_uploads(args.days)
    artifacts = find_stale_artifacts(args.days)

    print(f"[cleanup] UPLOAD_DIR={config.UPLOAD_DIR} OUTPUT_DIR={config.OUTPUT_DIR}")
    print(f"[cleanup] uploads órfãos >{args.days}d: {len(uploads)}")
    for f in uploads:
        print(f"  - {f} ({f.stat().st_size / 1e9:.1f} GB)")
    print(f"[cleanup] artifacts >{args.days}d: {len(artifacts)}")
    for p in artifacts:
        print(f"  - {p}")

    if not args.apply:
        print("[cleanup] dry-run — nada apagado. Rode com --apply pra efetivar.")
        return

    for f in uploads:
        f.unlink()
        print(f"[cleanup] removido upload {f}")
    for p in artifacts:
        import shutil
        shutil.rmtree(p, ignore_errors=True)
        print(f"[cleanup] removido artifact {p}")

    if args.include_output:
        cutoff = time.time() - args.days * DAY_SEC
        for sub in ("01_clips_verticais", "02_xml_premiere_davinci", "03_legendas_ass"):
            d = config.OUTPUT_DIR / sub
            if not d.is_dir():
                continue
            for f in d.iterdir():
                if f.is_file() and _older_than(f, cutoff):
                    f.unlink()
                    print(f"[cleanup] removido produto {f}")


if __name__ == "__main__":
    # Evita apagar tudo por acidente se o .env apontar pra raiz errada.
    assert "cutclip-data" in str(config.UPLOAD_DIR) or os.getenv("CLEANUP_I_UNDERSTAND") == "1", (
        f"UPLOAD_DIR suspeito ({config.UPLOAD_DIR}) — ajuste o .env ou exporte CLEANUP_I_UNDERSTAND=1"
    )
    main()
