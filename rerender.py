"""Fase 2 — Re-render de UM corte (editor + kit de marca).

Contrato de entrada (job JSON do repository_dispatch `cutclip-rerender`,
montado pela API a partir do editor):

    {
      "job_id": "<projectId>",
      "cut_id": "<id do Cut na API>",
      "candidate_id": "<candidate_id do corte>",
      "title": "título editado",
      "start_sec": 12.0, "end_sec": 42.0,   // absolutos, trim já aplicado
      "style_config": {subtitle_color, font_name, vertical_position,
                       title_cutout_enabled, subtitle_preset?, font_size?,
                       highlight_color?, ...extras aceitos},
      "framing": {"center_x": 0-1, "center_y": 0-1, "zoom": >=1},  // opcional
      "words": [{"word", "start", "end"}],  // opcional, absolutos/corrigidas
      "brand": {"logo_url", "watermark_position", "watermark_opacity",
                "intro_url", "outro_url", "primary_color"},        // opcional
      "vocabulary": ["..."]                                          // opcional
    }

Comportamento: reaproveita os artefatos do projeto no B2 (analysis.json ->
vídeo original; candidate_pool.json -> transcrição/nota/metadados do
candidato) SEM refazer análise, seleção ou LLM, e renderiza só esse corte
localmente com FFmpeg (CPU do GitHub Actions; sem Kaggle/YOLO — sem
framing manual o enquadramento é o central, porque o tracking do Stage 3
não é persistido no B2). Publica RENDERING e depois COMPLETED com um único
corte (mesmos campos do render atual + `cut_id`) e os ids de re-render no
payload, pra API atualizar só o Cut existente. Falha sobe como exceção e o
chamador publica FAILED também com os ids — os outros cortes não são
tocados.

Limitações honestas:
- `vocabulary` é só registrado em log: sem retranscrever, ele não tem onde
  agir (a legenda sai das `words` corrigidas ou da transcrição salva).
- Logo/intro/outro que não baixam ou não concatenam viram aviso
  (`warnings` no status) e o corte sai sem eles, em vez de falhar tudo.
- O FCPXML continua referenciando o trecho do vídeo original (trim), sem
  vinheta — é o material bruto pra reconformar no editor.
- Projeto antigo sem analysis.json/candidate_pool.json no B2 (ou sem o
  vídeo original) falha com mensagem clara em português no status.
"""
import urllib.request
from pathlib import Path
from typing import Any, Callable, List, Optional
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from artifact_schemas import CandidatePoolArtifact, ClipCandidate, WordTimestamp, cut_metadata
from captions import generate_karaoke_ass
from clip_naming import build_clip_basename
from cloud_status import publish_status
from export_nle_xml import export_fcpxml_sequence
from ffmpeg_render import Framing, concat_brand_segments, probe_duration_sec, render_vertical_clip
from schemas import JobStatusEnum, StyleConfig
from storage import (
    S3Store,
    analysis_key,
    candidate_pool_key,
    is_s3_uri,
    output_key,
    result_key,
    scratch_workspace,
    validate_job_id,
)

MAX_CUT_DURATION_SEC = 900.0
_LOGO_MAX_BYTES = 10 * 1024 * 1024
_VINHETA_MAX_BYTES = 100 * 1024 * 1024


class FramingConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    center_x: float = Field(default=0.5, ge=0.0, le=1.0)
    center_y: float = Field(default=0.5, ge=0.0, le=1.0)
    zoom: float = Field(default=1.0, ge=1.0, le=4.0)


class BrandConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    logo_url: Optional[str] = None
    watermark_position: Optional[str] = None
    watermark_opacity: float = Field(default=0.85, ge=0.0, le=1.0)
    intro_url: Optional[str] = None
    outro_url: Optional[str] = None
    primary_color: Optional[str] = Field(default=None, pattern=r"^#[0-9A-Fa-f]{6}$")


class RerenderJob(BaseModel):
    model_config = ConfigDict(extra="allow")

    job_id: str
    cut_id: Optional[str] = None
    candidate_id: str
    title: str
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)
    style_config: StyleConfig = Field(default_factory=StyleConfig)
    framing: Optional[FramingConfig] = None
    # None = usa a transcrição salva; [] = usuário apagou a legenda.
    words: Optional[List[WordTimestamp]] = None
    brand: Optional[BrandConfig] = None
    vocabulary: Optional[List[str]] = None

    @field_validator("title")
    @classmethod
    def _title_nao_vazio(cls, value: str) -> str:
        value = (value or "").strip()
        if not value:
            raise ValueError("o título do corte não pode ser vazio")
        return value

    @model_validator(mode="after")
    def _trim_valido(self) -> "RerenderJob":
        if self.end_sec <= self.start_sec:
            raise ValueError(
                "o fim do corte precisa ser maior que o início "
                f"(início {self.start_sec:.2f}s, fim {self.end_sec:.2f}s)"
            )
        if self.end_sec - self.start_sec > MAX_CUT_DURATION_SEC:
            raise ValueError(
                f"o corte ficou longo demais ({self.end_sec - self.start_sec:.0f}s); "
                f"o limite do re-render é {MAX_CUT_DURATION_SEC:.0f}s"
            )
        return self

    @property
    def duration_sec(self) -> float:
        return self.end_sec - self.start_sec


def parse_rerender_job(job: dict) -> RerenderJob:
    """Valida o job JSON; erro vira mensagem em português pro status."""
    if not isinstance(job, dict):
        raise RuntimeError("Job de re-render inválido: esperava um objeto JSON.")
    try:
        parsed = RerenderJob(**job)
        validate_job_id(parsed.job_id)
        return parsed
    except ValidationError as error:
        detalhes = "; ".join(
            f"{'.'.join(str(p) for p in item['loc'])}: {item['msg']}"
            for item in error.errors()
        )
        raise RuntimeError(f"Job de re-render inválido: {detalhes}") from error
    except ValueError as error:
        raise RuntimeError(f"Job de re-render inválido: {error}") from error


def resolve_words(
    job: RerenderJob, candidate: Optional[ClipCandidate]
) -> List[WordTimestamp]:
    """Palavras da legenda: corrigidas do editor ou da transcrição salva.

    Recorta pra janela do trim (tempos absolutos) e prende cada palavra
    dentro dela, pra legenda nunca vazar pra fora do corte.
    """
    source = job.words if job.words is not None else (
        candidate.words if candidate is not None else []
    )
    resolved: List[WordTimestamp] = []
    for word in source or []:
        text = (word.word or "").strip()
        if not text:
            continue
        if word.end <= job.start_sec or word.start >= job.end_sec:
            continue
        start = max(job.start_sec, word.start)
        end = min(job.end_sec, max(word.end, start + 0.05))
        resolved.append(
            WordTimestamp(word=text, start=start, end=end, confidence=word.confidence)
        )
    return sorted(resolved, key=lambda w: w.start)


def build_updated_candidate(
    job: RerenderJob,
    candidate: Optional[ClipCandidate],
    words: List[WordTimestamp],
) -> ClipCandidate:
    """Candidato com título/trim/palavras novos e nota/metadados preservados."""
    if candidate is None:
        candidate = ClipCandidate(
            candidate_id=job.candidate_id,
            start_sec=job.start_sec,
            end_sec=job.end_sec,
            duration_sec=job.duration_sec,
            title=job.title,
            reason="",
            hook_strength=0.0,
            payoff_clarity=0.0,
            context_independence=0.0,
            substance_density=0.0,
            quality_score=0.0,
        )
    updated = candidate.model_copy(deep=True)
    updated.title = job.title
    updated.start_sec = job.start_sec
    updated.end_sec = job.end_sec
    updated.duration_sec = job.duration_sec
    updated.words = words
    return updated


def download_brand_asset(
    store: Any, url: str, destination_dir: Path, stem: str, max_bytes: int
) -> Path:
    """Baixa logo/vinheta de http(s) ou de uma URI s3:// do próprio storage."""
    destination_dir.mkdir(parents=True, exist_ok=True)
    if is_s3_uri(url):
        downloaded = store.download_to_workspace(url, destination_dir / stem)
        return Path(downloaded)
    scheme = urlsplit(url).scheme.lower()
    if scheme not in {"http", "https"}:
        raise RuntimeError(f"URL de marca não suportada ({scheme or 'sem esquema'}): {url}")
    suffix = Path(urlsplit(url).path).suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg", ".webp", ".mp4", ".mov", ".webm", ".mkv"}:
        suffix = ".bin"
    destination = destination_dir / f"{stem}{suffix}"
    request = urllib.request.Request(url, headers={"User-Agent": "CutclipWorker/2.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        total = 0
        with destination.open("wb") as handle:
            while True:
                chunk = response.read(1024 * 256)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    handle.close()
                    destination.unlink(missing_ok=True)
                    raise RuntimeError(
                        f"arquivo de marca grande demais (limite {max_bytes // (1024 * 1024)} MB)"
                    )
                handle.write(chunk)
    if not destination.is_file() or destination.stat().st_size == 0:
        raise RuntimeError("download do arquivo de marca veio vazio")
    return destination


def _read_json_or_none(store: Any, key: str) -> Optional[Any]:
    try:
        return store.download_json(key)
    except Exception:
        return None


def _update_result_manifest(store: Any, job: RerenderJob, cut: dict, warnings: List[str]) -> None:
    """Troca a entrada do corte no result.json (se ele existir)."""
    manifest = _read_json_or_none(store, result_key(job.job_id))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("cuts"), list):
        print(f"[Re-render] result.json ausente pro projeto {job.job_id}; só o status foi publicado.")
        return
    replaced = False
    for index, existing in enumerate(manifest["cuts"]):
        if isinstance(existing, dict) and existing.get("candidate_id") == job.candidate_id:
            manifest["cuts"][index] = cut
            replaced = True
            break
    if not replaced:
        manifest["cuts"].append(cut)
    outputs = manifest.get("outputs")
    if isinstance(outputs, list):
        for category, filename in (
            ("01_clips_verticais", cut["mp4_filename"]),
            ("02_xml_premiere_davinci", cut["xml_filename"]),
        ):
            uri = f"s3://{store.bucket}/{output_key(job.job_id, category, filename)}" if getattr(store, "bucket", "") else None
            if uri and uri not in outputs:
                outputs.append(uri)
    try:
        store.upload_json(result_key(job.job_id), manifest)
    except Exception as error:  # status já carrega o corte; manifest é espelho
        warnings.append(f"Não consegui atualizar o result.json do projeto: {error}")


def rerender_job(
    job: dict,
    *,
    store: Any | None = None,
    publish: Callable[..., None] = publish_status,
    render_fn: Callable[..., Path] = render_vertical_clip,
    concat_fn: Callable[..., Path] = concat_brand_segments,
    download_asset_fn: Callable[..., Path] = download_brand_asset,
) -> dict:
    """Executa o re-render de um corte e publica RENDERING -> COMPLETED.

    Qualquer falha sobe como exceção (o chamador publica FAILED com os ids
    do corte); nada dos outros cortes é lido ou alterado além da entrada
    deste candidato no candidate_pool/result.
    """
    parsed = parse_rerender_job(job)
    store = store if store is not None else S3Store()
    warnings: List[str] = []

    if parsed.vocabulary:
        print(
            f"[Re-render] vocabulário personalizado recebido "
            f"({len(parsed.vocabulary)} termo(s)); sem retranscrição ele não "
            "altera a legenda — registrado e ignorado."
        )

    publish(
        parsed.job_id,
        JobStatusEnum.RENDERING,
        60.0,
        rerender_cut_id=parsed.cut_id,
        rerender_candidate_id=parsed.candidate_id,
    )

    analysis = _read_json_or_none(store, analysis_key(parsed.job_id))
    if not isinstance(analysis, dict) or not analysis.get("source_uri"):
        raise RuntimeError(
            "Não encontrei os artefatos deste projeto no armazenamento "
            "(analysis.json/vídeo original). Projetos antigos, criados antes "
            "desse registro, não podem ser re-renderizados — crie um novo "
            "projeto com o mesmo vídeo para editar os cortes."
        )
    source_uri = str(analysis["source_uri"])

    pool: Optional[CandidatePoolArtifact] = None
    candidate: Optional[ClipCandidate] = None
    pool_data = _read_json_or_none(
        store, str(analysis.get("candidate_pool_uri") or candidate_pool_key(parsed.job_id))
    )
    if isinstance(pool_data, dict):
        try:
            pool = CandidatePoolArtifact(**pool_data)
            candidate = next(
                (c for c in pool.candidates if c.candidate_id == parsed.candidate_id),
                None,
            )
        except Exception as error:
            warnings.append(f"candidate_pool.json ilegível, seguindo sem metadados salvos: {error}")
            pool = None
    if candidate is None and parsed.words is None:
        raise RuntimeError(
            "Não encontrei a transcrição salva deste corte no armazenamento "
            "(candidate_pool.json) e o job não trouxe as palavras corrigidas. "
            "Sem transcrição não dá pra remontar a legenda — reabra o editor "
            "ou crie um novo projeto com o mesmo vídeo."
        )
    if candidate is None:
        warnings.append(
            "Candidato não encontrado no candidate_pool salvo; nota e "
            "metadados originais não puderam ser preservados."
        )

    words = resolve_words(parsed, candidate)
    updated = build_updated_candidate(parsed, candidate, words)
    score = max(0, min(100, round(updated.quality_score * 100)))
    clip_name = build_clip_basename(score, parsed.title)
    mp4_filename = f"{clip_name}.mp4"
    xml_filename = f"{clip_name}.xml"

    with scratch_workspace(parsed.job_id, "rerender") as workspace:
        try:
            video_path = store.download_to_workspace(source_uri, workspace / "source")
        except Exception as error:
            raise RuntimeError(
                "Não consegui baixar o vídeo original deste projeto do "
                f"armazenamento ({error}). Sem o vídeo original o corte não "
                "pode ser re-renderizado."
            ) from error

        output_dir = workspace / "output"
        clips_dir = output_dir / "01_clips_verticais"
        xml_dir = output_dir / "02_xml_premiere_davinci"
        captions_dir = output_dir / "03_legendas_ass"
        for directory in (clips_dir, xml_dir, captions_dir):
            directory.mkdir(parents=True, exist_ok=True)

        ass_path: Optional[Path] = None
        if words:
            ass_path = captions_dir / f"{clip_name}.ass"
            generate_karaoke_ass(words, parsed.start_sec, ass_path, style=parsed.style_config)
        else:
            print("[Re-render] sem palavras na janela do corte; renderizando sem legenda.")

        title_png_path: Optional[Path] = None
        if parsed.style_config.title_cutout_enabled:
            from title_card import generate_title_card_png

            title_png_path = captions_dir / f"{clip_name}.title.png"
            generate_title_card_png(
                parsed.title,
                title_png_path,
                fill_color=parsed.brand.primary_color if parsed.brand else None,
            )

        watermark_path: Optional[Path] = None
        if parsed.brand and parsed.brand.logo_url:
            try:
                watermark_path = download_asset_fn(
                    store, parsed.brand.logo_url, workspace / "brand", "logo", _LOGO_MAX_BYTES
                )
            except Exception as error:
                warnings.append(f"Logo da marca não pôde ser baixada e ficou fora do corte: {error}")
                watermark_path = None

        framing = (
            Framing(
                center_x=parsed.framing.center_x,
                center_y=parsed.framing.center_y,
                zoom=parsed.framing.zoom,
            )
            if parsed.framing is not None
            else None
        )

        main_mp4 = clips_dir / mp4_filename
        render_target = main_mp4
        vinheta_segments: dict[str, Path] = {}
        if parsed.brand and (parsed.brand.intro_url or parsed.brand.outro_url):
            # Renderiza o corte num arquivo temporário e concatena depois.
            render_target = workspace / "corte-sem-vinheta.mp4"
            for label, url in (
                ("intro", parsed.brand.intro_url),
                ("outro", parsed.brand.outro_url),
            ):
                if not url:
                    continue
                try:
                    vinheta_segments[label] = download_asset_fn(
                        store, url, workspace / "brand", label, _VINHETA_MAX_BYTES
                    )
                except Exception as error:
                    warnings.append(
                        f"Vinheta de {'abertura' if label == 'intro' else 'encerramento'} "
                        f"não pôde ser baixada e ficou fora do corte: {error}"
                    )

        render_fn(
            video_path=Path(video_path),
            start_sec=parsed.start_sec,
            duration_sec=parsed.duration_sec,
            title_png_path=title_png_path,
            ass_path=ass_path,
            camera_keyframes=[],
            output_path=render_target,
            framing=framing,
            watermark_path=watermark_path,
            watermark_position=parsed.brand.watermark_position if parsed.brand else None,
            watermark_opacity=parsed.brand.watermark_opacity if parsed.brand else 0.85,
        )

        duration_sec = parsed.duration_sec
        if vinheta_segments:
            segments: List[Path] = []
            if "intro" in vinheta_segments:
                segments.append(vinheta_segments["intro"])
            segments.append(render_target)
            if "outro" in vinheta_segments:
                segments.append(vinheta_segments["outro"])
            try:
                concat_fn(segments, main_mp4)
                duration_sec = probe_duration_sec(main_mp4) or duration_sec
            except Exception as error:
                warnings.append(
                    f"Não consegui concatenar a vinheta ao corte; entreguei só o corte: {error}"
                )
                render_target.replace(main_mp4)
        elif render_target != main_mp4:
            render_target.replace(main_mp4)

        export_fcpxml_sequence(
            source_video_path=str(video_path),
            start_time_sec=parsed.start_sec,
            end_time_sec=parsed.end_sec,
            clip_name=clip_name,
            xml_output_path=xml_dir / xml_filename,
            srt_subtitle_path=str(ass_path) if ass_path else None,
        )

        store.upload_outputs(parsed.job_id, output_dir)

    # Espelha a edição nos artefatos salvos pra próximos re-renders partirem
    # do estado atual (título/trim/palavras), sem tocar nos outros cortes.
    if pool is not None and candidate is not None:
        pool.candidates = [
            updated if c.candidate_id == parsed.candidate_id else c
            for c in pool.candidates
        ]
        try:
            store.upload_json(candidate_pool_key(parsed.job_id), pool)
        except Exception as error:
            warnings.append(f"Não consegui atualizar o candidate_pool salvo: {error}")

    cut = {
        "title": parsed.title,
        "duration_sec": duration_sec,
        "score": score,
        "mp4_filename": mp4_filename,
        "xml_filename": xml_filename,
        "cut_id": parsed.cut_id,
        **cut_metadata(updated),
    }
    _update_result_manifest(store, parsed, cut, warnings)

    publish(
        parsed.job_id,
        JobStatusEnum.COMPLETED,
        100.0,
        cuts=[cut],
        rerender_cut_id=parsed.cut_id,
        rerender_candidate_id=parsed.candidate_id,
        warnings=warnings or None,
    )
    print(
        f"[Re-render] corte {parsed.candidate_id} do projeto {parsed.job_id} "
        f"re-renderizado: {mp4_filename} ({duration_sec:.1f}s)"
    )
    return {
        "job_id": parsed.job_id,
        "cut_id": parsed.cut_id,
        "candidate_id": parsed.candidate_id,
        "cut": cut,
        "warnings": warnings,
    }
