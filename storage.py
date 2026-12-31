"""Storage S3/B2 e scratch efêmero para o workflow cloud.

O estado durável fica no object storage; nenhum caminho local precisa sobreviver
a um step. As chaves são determinísticas para que retries sobrescrevam o mesmo
objeto, e o manifest é sempre enviado depois dos demais artefatos pelo chamador.
"""
import json
import mimetypes
import os
import random
import re
import shutil
import tempfile
import time
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterator
from urllib.parse import urlsplit

OUTPUT_DIRECTORIES = (
    "01_clips_verticais",
    "02_xml_premiere_davinci",
    "03_legendas_ass",
    "04_capas",
)
_JOB_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_SUFFIX_RE = re.compile(r"\.[A-Za-z0-9]{1,10}")
# O B2 limita requisições por conta/IP (SlowDown/503), especialmente em
# downloads multipart de vídeos grandes logo após uploads em lote. O cliente
# boto3 sozinho faz só alguns retries curtos; aqui adicionamos backoff com
# jitter e limitamos o paralelismo do s3transfer.
_THROTTLE_CODES = frozenset({
    "SlowDown", "503", "RequestLimitExceeded", "Throttling", "ThrottlingException",
})
_BACKOFF_BASE_SEC = 2.0
_BACKOFF_MAX_SEC = 30.0


def _is_throttle_error(error: Exception) -> bool:
    response = getattr(error, "response", None)
    if not isinstance(response, dict):
        return False
    details = response.get("Error") or {}
    code = str(details.get("Code", ""))
    status = (response.get("ResponseMetadata") or {}).get("HTTPStatusCode")
    return code in _THROTTLE_CODES or status in (429, 503)


@dataclass(frozen=True)
class S3Uri:
    bucket: str
    key: str

    @property
    def uri(self) -> str:
        return f"s3://{self.bucket}/{self.key}"


def parse_s3_uri(value: str) -> S3Uri:
    """Valida e separa uma URI no formato s3://BUCKET/KEY."""
    if not isinstance(value, str):
        raise ValueError("URI S3 deve ser uma string.")
    parsed = urlsplit(value)
    if parsed.scheme.lower() != "s3":
        raise ValueError(f"URI S3 inválida (scheme esperado: s3): {value!r}")
    if parsed.query or parsed.fragment:
        raise ValueError("URI S3 não pode conter query string ou fragmento.")
    bucket = parsed.netloc
    key = parsed.path[1:] if parsed.path.startswith("/") else parsed.path
    if not bucket or any(c in bucket for c in "/\\@:") or any(c.isspace() for c in bucket):
        raise ValueError(f"Bucket S3 inválido: {bucket!r}")
    if not key or key.startswith("/") or "\\" in key or any(ord(c) < 32 for c in key):
        raise ValueError(f"Chave S3 inválida: {key!r}")
    return S3Uri(bucket=bucket, key=key)


def is_s3_uri(value: str) -> bool:
    return isinstance(value, str) and value.lower().startswith("s3://")


def validate_job_id(job_id: str) -> str:
    if not isinstance(job_id, str) or not _JOB_ID_RE.fullmatch(job_id) or job_id in {".", ".."}:
        raise ValueError(
            "job_id cloud deve ter 1-128 caracteres e conter apenas letras, "
            "números, ponto, underscore ou hífen."
        )
    return job_id


def project_prefix(job_id: str) -> str:
    return f"projects/{validate_job_id(job_id)}"


def candidate_pool_key(job_id: str) -> str:
    return f"{project_prefix(job_id)}/artifacts/candidate_pool.json"


def analysis_key(job_id: str) -> str:
    """Metadados pequenos que ligam o trabalho de análise ao de render."""
    return f"{project_prefix(job_id)}/artifacts/analysis.json"


def result_key(job_id: str) -> str:
    return f"{project_prefix(job_id)}/result.json"


def zip_key(job_id: str) -> str:
    job_id = validate_job_id(job_id)
    return f"{project_prefix(job_id)}/cutclip-{job_id}.zip"


def source_key(job_id: str, suffix: str = "") -> str:
    suffix = suffix if _SUFFIX_RE.fullmatch(suffix or "") else ""
    return f"{project_prefix(job_id)}/artifacts/source{suffix}"


def _safe_relative_key(filename: str) -> str:
    if not isinstance(filename, str) or not filename or "\\" in filename:
        raise ValueError(f"Nome relativo inválido: {filename!r}")
    path = PurePosixPath(filename)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"Nome relativo inválido: {filename!r}")
    return path.as_posix()


def output_key(job_id: str, category: str, filename: str) -> str:
    if category not in OUTPUT_DIRECTORIES:
        raise ValueError(f"Categoria de output desconhecida: {category!r}")
    relative = _safe_relative_key(filename)
    return f"{project_prefix(job_id)}/output/{category}/{relative}"


def _safe_suffix(filename: str) -> str:
    suffix = PurePosixPath(filename).suffix
    return suffix if _SUFFIX_RE.fullmatch(suffix or "") else ""


class S3Store:
    """Pequena fachada boto3, com cliente lazy e injetável nos testes."""

    def __init__(self, bucket: str | None = None, client: Any | None = None):
        self.bucket = bucket if bucket is not None else os.getenv("S3_BUCKET", "")
        self._client = client
        self._owns_client = False

    @property
    def client(self) -> Any:
        if self._client is None:
            import boto3
            from botocore.config import Config

            force_path = os.getenv("S3_FORCE_PATH_STYLE", "true").lower() == "true"
            self._client = boto3.client(
                "s3",
                endpoint_url=os.getenv("S3_ENDPOINT") or None,
                region_name=os.getenv("S3_REGION") or None,
                aws_access_key_id=os.getenv("S3_ACCESS_KEY_ID") or None,
                aws_secret_access_key=os.getenv("S3_SECRET_ACCESS_KEY") or None,
                config=Config(
                    s3={"addressing_style": "path" if force_path else "auto"},
                    retries={"max_attempts": 8, "mode": "standard"},
                ),
            )
            self._owns_client = True
        return self._client

    def _transfer_kwargs(self) -> dict[str, Any]:
        """Limita o paralelismo do s3transfer quando usamos o cliente boto3 real."""
        if not self._owns_client:
            return {}
        try:
            from boto3.s3.transfer import TransferConfig
        except ImportError:
            return {}
        concurrency = max(1, int(os.getenv("S3_MAX_CONCURRENCY", "2") or "2"))
        return {"Config": TransferConfig(max_concurrency=concurrency, num_download_attempts=3)}

    def _with_throttle_retry(self, label: str, operation: Callable[[], None]) -> None:
        try:
            attempts = max(1, int(os.getenv("S3_DOWNLOAD_ATTEMPTS", "6") or "6"))
        except ValueError:
            attempts = 6
        for attempt in range(1, attempts + 1):
            try:
                operation()
                return
            except Exception as error:
                if not _is_throttle_error(error) or attempt == attempts:
                    raise
                delay = min(_BACKOFF_MAX_SEC, _BACKOFF_BASE_SEC * (2 ** (attempt - 1)))
                delay += random.uniform(0, 1)
                print(f"[S3] SlowDown/503 ao {label} (tentativa {attempt}/{attempts}): "
                      f"aguardando {delay:.1f}s...")
                time.sleep(delay)

    def _own_uri(self, key: str) -> S3Uri:
        if not self.bucket:
            raise RuntimeError("S3_BUCKET não configurado.")
        return parse_s3_uri(f"s3://{self.bucket}/{key}")

    def _resolve(self, uri_or_key: str) -> S3Uri:
        return parse_s3_uri(uri_or_key) if is_s3_uri(uri_or_key) else self._own_uri(uri_or_key)

    def download_to_workspace(self, source: str, workspace: Path) -> Path:
        """Materializa uma fonte B2 ou copia uma fonte local para o scratch."""
        workspace = Path(workspace)
        workspace.mkdir(parents=True, exist_ok=True)
        destination = workspace / f"source{_safe_suffix(source)}"
        if is_s3_uri(source):
            uri = parse_s3_uri(source)
            kwargs = self._transfer_kwargs()
            self._with_throttle_retry(
                f"baixar {uri.key}",
                lambda: self.client.download_file(uri.bucket, uri.key, str(destination), **kwargs),
            )
        else:
            local = Path(source)
            if not local.is_file():
                raise FileNotFoundError(f"Arquivo de vídeo não encontrado: {source}")
            shutil.copy2(local, destination)
        if not destination.is_file():
            raise RuntimeError(f"Fonte não foi materializada em {destination}.")
        return destination


    def list_objects(self, prefix: str) -> list[dict[str, Any]]:
        paginator = self.client.get_paginator("list_objects_v2")
        objects: list[dict[str, Any]] = []
        for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
            objects.extend(page.get("Contents", []))
        return objects

    def delete_object(self, key: str) -> None:
        self.client.delete_object(Bucket=self.bucket, Key=key)

    def upload_file(self, key: str, local_path: Path, content_type: str | None = None) -> str:
        uri = self._own_uri(key)
        local_path = Path(local_path)
        if not local_path.is_file():
            raise FileNotFoundError(f"Arquivo para upload não encontrado: {local_path}")
        content_type = content_type or mimetypes.guess_type(local_path.name)[0]
        extra = {"ContentType": content_type} if content_type else None
        kwargs = {"ExtraArgs": extra} if extra else {}
        self._with_throttle_retry(
            f"enviar {uri.key}",
            lambda: self.client.upload_file(str(local_path), uri.bucket, uri.key, **kwargs),
        )
        return uri.uri

    def upload_json(self, key: str, data: Any) -> str:
        uri = self._own_uri(key)
        if hasattr(data, "model_dump"):
            data = data.model_dump(mode="json")
        body = json.dumps(
            data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
        ).encode("utf-8")
        self.client.put_object(
            Bucket=uri.bucket,
            Key=uri.key,
            Body=body,
            ContentType="application/json; charset=utf-8",
        )
        return uri.uri

    def download_json(self, uri_or_key: str) -> Any:
        uri = self._resolve(uri_or_key)
        response = self.client.get_object(Bucket=uri.bucket, Key=uri.key)
        body = response["Body"].read()
        if isinstance(body, bytes):
            body = body.decode("utf-8")
        return json.loads(body)

    def upload_outputs(self, job_id: str, output_dir: Path) -> list[str]:
        """Faz upload recursivo somente das três categorias do contrato."""
        output_dir = Path(output_dir)
        uploaded: list[str] = []
        for category in OUTPUT_DIRECTORIES:
            base = output_dir / category
            if not base.is_dir():
                continue
            files = sorted(
                (p for p in base.rglob("*") if p.is_file() and not p.is_symlink()),
                key=lambda p: p.relative_to(base).as_posix(),
            )
            for local_path in files:
                relative = local_path.relative_to(base).as_posix()
                uploaded.append(self.upload_file(output_key(job_id, category, relative), local_path))
        return uploaded

    def upload_zip(self, job_id: str, local_zip: Path) -> str:
        return self.upload_file(zip_key(job_id), local_zip, "application/zip")


def create_api_zip(job_id: str, output_dir: Path, destination: Path) -> Path:
    """Cria o ZIP consumido pela API, com entradas mp4/ e xml/ apenas."""
    validate_job_id(job_id)
    output_dir = Path(output_dir)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    groups = (
        ("01_clips_verticais", "mp4", ".mp4"),
        ("02_xml_premiere_davinci", "xml", ".xml"),
    )
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for source_dir, archive_dir, extension in groups:
            base = output_dir / source_dir
            if not base.is_dir():
                continue
            files = sorted(
                (p for p in base.rglob("*") if p.is_file() and p.suffix.lower() == extension),
                key=lambda p: p.relative_to(base).as_posix(),
            )
            for local_path in files:
                relative = local_path.relative_to(base).as_posix()
                info = zipfile.ZipInfo(f"{archive_dir}/{relative}", date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                info.file_size = local_path.stat().st_size
                with local_path.open("rb") as src, archive.open(info, "w", force_zip64=True) as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
    return destination


@contextmanager
def scratch_workspace(job_id: str, step_name: str) -> Iterator[Path]:
    """Cria scratch exclusivo do step e o remove mesmo quando há exceção."""
    job_id = validate_job_id(job_id)
    safe_step = re.sub(r"[^A-Za-z0-9_-]", "-", step_name)[:40] or "step"
    configured_root = os.getenv("CLOUD_SCRATCH_DIR") or None
    if configured_root:
        Path(configured_root).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f"cutclip-{job_id}-{safe_step}-", dir=configured_root
    ) as temporary:
        yield Path(temporary)
