"""Limpeza automática: apaga vídeos originais (uploads/) com mais de 7 dias.

O B2 não aceitou regra de lifecycle pela API S3 com a chave atual, então a
limpeza roda como workflow agendado no próprio worker, usando as mesmas
credenciais de storage. Cortes e artefatos fora de uploads/ não são tocados.
"""
import os
from datetime import datetime, timedelta, timezone

import config  # noqa: F401  (carrega .env e limpa S3_* vazias)
from storage import S3Store

RETENTION_DAYS = int(os.getenv("UPLOAD_RETENTION_DAYS", "7"))
# Teto do plano grátis do B2: 10 GB de armazenamento. Margem de segurança.
FREE_STORAGE_LIMIT_BYTES = int(os.getenv("FREE_STORAGE_LIMIT_GB", "9")) * 1024**3


def main() -> None:
    store = S3Store()
    cutoff = datetime.now(timezone.utc) - timedelta(days=RETENTION_DAYS)
    removed = 0
    for obj in store.list_objects("uploads/"):
        modified = obj.get("LastModified")
        if modified and modified < cutoff:
            store.delete_object(obj["Key"])
            removed += 1
            print(f"removido {obj['Key']} ({modified.isoformat()})")
    # Além da retenção: se o bucket passar do teto grátis, apaga os vídeos
    # originais mais antigos até voltar pra baixo do limite. Cortes ficam.
    total = sum(obj.get("Size", 0) for obj in store.list_objects(""))
    if total > FREE_STORAGE_LIMIT_BYTES:
        uploads = sorted(
            store.list_objects("uploads/"),
            key=lambda o: o.get("LastModified") or cutoff,
        )
        for obj in uploads:
            if total <= FREE_STORAGE_LIMIT_BYTES:
                break
            store.delete_object(obj["Key"])
            total -= obj.get("Size", 0)
            removed += 1
            print(f"removido por teto grátis {obj['Key']}")
    print(f"Limpeza concluída: {removed} objeto(s) removido(s), retenção de {RETENTION_DAYS} dias, "
          f"bucket em {total / 1024**3:.2f} GB (teto grátis {FREE_STORAGE_LIMIT_BYTES / 1024**3:.0f} GB).")


if __name__ == "__main__":
    main()
