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
    print(f"Limpeza concluída: {removed} objeto(s) removido(s), retenção de {RETENTION_DAYS} dias.")


if __name__ == "__main__":
    main()
