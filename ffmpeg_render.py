"""Stage 4 (parte 1) — Renderização do corte vertical 9:16 com FFmpeg.

O recorte segue os `camera_keyframes` já calculados no Stage 3 — nenhuma
detecção roda de novo aqui.

Fase 2 (re-render de um corte): o enquadramento pode vir manual do editor
(`framing`: centro normalizado 0-1 + zoom >= 1, com prioridade sobre os
keyframes), o cartão de título e a legenda são opcionais e a marca d'água
do kit de marca entra como overlay com posição/opacidade. Vinheta de
abertura/encerramento (intro/outro) é concatenada num segundo passe
(`concat_brand_segments`), normalizando cada trecho pra 1080x1920.
"""
import json
import re
import subprocess
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

from artifact_schemas import CameraKeyframe

WATERMARK_WIDTH_PX = 216  # 20% da largura final (1080)
WATERMARK_MARGIN_PX = 36


@dataclass(frozen=True)
class Framing:
    """Enquadramento manual do editor: centro 0-1 no quadro original."""

    center_x: float = 0.5
    center_y: float = 0.5
    zoom: float = 1.0


def _probe(video_path: Path) -> dict:
    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_streams", "-show_format", str(video_path),
    ]
    return json.loads(subprocess.check_output(cmd))


def _get_video_info(video_path: Path):
    data = _probe(video_path)
    w, h, fps = 1280, 720, 30.0
    for s in data.get("streams", []):
        if s.get("codec_type") == "video":
            w = int(s.get("width", w))
            h = int(s.get("height", h))
            r_str = s.get("r_frame_rate", "30/1")
            if "/" in r_str:
                num, den = r_str.split("/")
                fps = float(num) / float(den) if float(den) > 0 else fps
            else:
                fps = float(r_str)
            break
    return w, h, fps


def probe_duration_sec(video_path: Path) -> float:
    data = _probe(video_path)
    try:
        return float((data.get("format") or {}).get("duration") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _has_audio(video_path: Path) -> bool:
    return any(
        s.get("codec_type") == "audio" for s in _probe(video_path).get("streams", [])
    )


def _write_sendcmd_from_keyframes(keyframes: List[CameraKeyframe], clip_start_sec: float, sendcmd_path: Path) -> Path:
    lines = []
    for kf in keyframes:
        t_rel = max(0.0, kf.timestamp_sec - clip_start_sec)
        crop_x = int(round(kf.crop_center_x - kf.crop_width / 2.0))
        lines.append(f"{t_rel:.3f} crop x {max(0, crop_x)};")
    sendcmd_path.write_text("\n".join(lines), encoding="utf-8")
    return sendcmd_path


def _escape_ffmpeg_path(path: Path) -> str:
    return str(path).replace("\\", "/").replace(":", "\\:")


def _even(value: float) -> int:
    return max(2, int(round(value)) // 2 * 2)


def compute_crop(
    in_w: int, in_h: int, framing: Optional[Framing] = None
) -> tuple[int, int, int, int]:
    """Retângulo 9:16 (w, h, x, y) dentro do quadro original.

    Sem framing: maior retângulo 9:16 centralizado (fallback histórico).
    Com framing: o retângulo encolhe pelo zoom e centra no ponto pedido,
    sempre preso dentro do quadro (centro na borda não vaza).
    """
    framing = framing or Framing()
    zoom = max(1.0, float(framing.zoom or 1.0))
    # Maior retângulo 9:16 que cabe no quadro (vale pra fonte vertical também).
    if in_w * 16 >= in_h * 9:
        base_w, base_h = in_h * 9.0 / 16.0, float(in_h)
    else:
        base_w, base_h = float(in_w), in_w * 16.0 / 9.0
    crop_w = min(in_w, _even(base_w / zoom))
    crop_h = min(in_h, _even(base_h / zoom))
    center_x = max(0.0, min(1.0, float(framing.center_x))) * in_w
    center_y = max(0.0, min(1.0, float(framing.center_y))) * in_h
    x = int(round(max(0.0, min(in_w - crop_w, center_x - crop_w / 2.0))))
    y = int(round(max(0.0, min(in_h - crop_h, center_y - crop_h / 2.0))))
    return crop_w, crop_h, x, y


_WATERMARK_POSITIONS = {
    "top-left": ("{m}", "{m}"),
    "topo-esquerda": ("{m}", "{m}"),
    "superior-esquerdo": ("{m}", "{m}"),
    "top-right": ("W-w-{m}", "{m}"),
    "topo-direita": ("W-w-{m}", "{m}"),
    "superior-direito": ("W-w-{m}", "{m}"),
    "bottom-left": ("{m}", "H-h-{m}"),
    "inferior-esquerdo": ("{m}", "H-h-{m}"),
    "bottom-right": ("W-w-{m}", "H-h-{m}"),
    "inferior-direito": ("W-w-{m}", "H-h-{m}"),
    "center": ("(W-w)/2", "(H-h)/2"),
    "centro": ("(W-w)/2", "(H-h)/2"),
    "top-center": ("(W-w)/2", "{m}"),
    "bottom-center": ("(W-w)/2", "H-h-{m}"),
}


def watermark_overlay_xy(position: Optional[str]) -> tuple[str, str]:
    """Expressões x/y do overlay da marca d'água (default: inferior direito)."""
    text = unicodedata.normalize("NFKD", position or "")
    text = "".join(c for c in text if not unicodedata.combining(c))
    key = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    x_expr, y_expr = _WATERMARK_POSITIONS.get(
        key, _WATERMARK_POSITIONS["bottom-right"]
    )
    return (
        x_expr.format(m=WATERMARK_MARGIN_PX),
        y_expr.format(m=WATERMARK_MARGIN_PX),
    )


def build_filter_graph(
    *,
    crop_filter: str,
    title_input_index: Optional[int] = None,
    watermark_input_index: Optional[int] = None,
    watermark_position: Optional[str] = None,
    watermark_opacity: float = 0.85,
    ass_path: Optional[Path] = None,
) -> str:
    """Monta o filter_complex do corte (função pura, testável sem FFmpeg)."""
    parts = [f"[0:v]{crop_filter},scale=1080:1920[v_scaled]"]
    current = "v_scaled"
    if title_input_index is not None:
        parts.append(f"[{title_input_index}:v]format=rgba[title_mask]")
        parts.append(
            f"[{current}][title_mask]overlay=x=0:y=0:enable='between(t,0,3.5)'[v_titled]"
        )
        current = "v_titled"
    if watermark_input_index is not None:
        opacity = max(0.0, min(1.0, float(watermark_opacity)))
        x_expr, y_expr = watermark_overlay_xy(watermark_position)
        parts.append(
            f"[{watermark_input_index}:v]scale={WATERMARK_WIDTH_PX}:-1,"
            f"format=rgba,colorchannelmixer=aa={opacity:.3f}[watermark]"
        )
        parts.append(f"[{current}][watermark]overlay=x={x_expr}:y={y_expr}[v_branded]")
        current = "v_branded"
    if ass_path is not None:
        parts.append(f"[{current}]subtitles='{_escape_ffmpeg_path(ass_path)}'[v_final]")
    else:
        parts.append(f"[{current}]null[v_final]")
    return ";".join(parts)


def _run_with_encoder_fallback(nvenc_cmd: List[str], cpu_cmd: List[str], label: str) -> None:
    try:
        subprocess.run(nvenc_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        print(f"[+] {label} com NVENC")
    except subprocess.CalledProcessError as first_error:
        detail = (first_error.stderr or b"").decode("utf-8", errors="replace").strip()[-1000:]
        if detail:
            print(f"[+] NVENC indisponível, tentando CPU: {detail.splitlines()[-1]}")
        try:
            subprocess.run(cpu_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            print(f"[+] {label} com libx264 (fallback CPU)")
        except subprocess.CalledProcessError as cpu_error:
            cpu_detail = (cpu_error.stderr or b"").decode("utf-8", errors="replace").strip()[-1500:]
            raise RuntimeError(f"FFmpeg falhou no NVENC e no fallback CPU:\n{cpu_detail}") from cpu_error


def render_vertical_clip(
    video_path: Path,
    start_sec: float,
    duration_sec: float,
    title_png_path: Optional[Path],
    ass_path: Optional[Path],
    camera_keyframes: List[CameraKeyframe],
    output_path: Path,
    *,
    framing: Optional[Framing] = None,
    watermark_path: Optional[Path] = None,
    watermark_position: Optional[str] = None,
    watermark_opacity: float = 0.85,
) -> Path:
    in_w, in_h, fps = _get_video_info(video_path)

    sendcmd_file = None
    if framing is not None:
        # Enquadramento manual do editor ganha do tracking automático.
        crop_w, crop_h, crop_x, crop_y = compute_crop(in_w, in_h, framing)
        crop_filter = f"crop=w={crop_w}:h={crop_h}:x={crop_x}:y={crop_y}"
    elif camera_keyframes:
        crop_w = int(round(in_h * 9.0 / 16.0))
        sendcmd_file = output_path.with_suffix(".cmd.txt")
        _write_sendcmd_from_keyframes(camera_keyframes, start_sec, sendcmd_file)
        crop_filter = f"sendcmd=f='{_escape_ffmpeg_path(sendcmd_file)}',crop=w={crop_w}:h={in_h}:x=0:y=0"
    else:
        crop_w, crop_h, crop_x, crop_y = compute_crop(in_w, in_h)
        crop_filter = f"crop=w={crop_w}:h={crop_h}:x={crop_x}:y={crop_y}"

    # Entradas extras na ordem: título, depois marca d'água.
    extra_inputs: List[Path] = []
    title_input_index = watermark_input_index = None
    if title_png_path is not None:
        title_input_index = 1 + len(extra_inputs)
        extra_inputs.append(Path(title_png_path))
    if watermark_path is not None:
        watermark_input_index = 1 + len(extra_inputs)
        extra_inputs.append(Path(watermark_path))

    filter_graph = build_filter_graph(
        crop_filter=crop_filter,
        title_input_index=title_input_index,
        watermark_input_index=watermark_input_index,
        watermark_position=watermark_position,
        watermark_opacity=watermark_opacity,
        ass_path=ass_path,
    )

    base_cmd = [
        "ffmpeg", "-y",
        "-ss", str(start_sec),
        "-t", str(duration_sec),
        "-i", str(video_path),
    ]
    for extra in extra_inputs:
        base_cmd += ["-i", str(extra)]
    base_cmd += [
        "-filter_complex", filter_graph,
        "-map", "[v_final]",
        # "?" = áudio opcional: fonte sem trilha de áudio não derruba o render.
        "-map", "0:a?",
    ]
    audio_args = ["-c:a", "aac", "-b:a", "192k"]
    nvenc_cmd = base_cmd + [
        "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20", "-b:v", "6M",
    ] + audio_args + [str(output_path)]
    cpu_cmd = base_cmd + [
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-b:v", "6M",
    ] + audio_args + [str(output_path)]

    try:
        _run_with_encoder_fallback(nvenc_cmd, cpu_cmd, f"Renderizado: {output_path.name}")
    finally:
        if sendcmd_file and sendcmd_file.exists():
            sendcmd_file.unlink()

    return output_path


def build_concat_command(
    segments: Sequence[Path],
    segment_has_audio: Sequence[bool],
    output_path: Path,
    *,
    encoder: str = "libx264",
    segment_durations: Optional[Sequence[float]] = None,
) -> List[str]:
    """Comando que normaliza e concatena intro + corte + outro (função pura).

    Cada trecho vira 1080x1920 (contain + pad preto), 30fps, yuv420p e
    áudio AAC estéreo 48kHz — trecho sem áudio ganha silêncio pra o
    concat não quebrar.
    """
    cmd = ["ffmpeg", "-y"]
    for segment in segments:
        cmd += ["-i", str(segment)]
    parts = []
    concat_inputs = []
    for index, has_audio in enumerate(segment_has_audio):
        parts.append(
            f"[{index}:v]scale=1080:1920:force_original_aspect_ratio=decrease,"
            f"pad=1080:1920:(ow-iw)/2:(oh-ih)/2:black,fps=30,format=yuv420p,"
            f"setsar=1[v{index}]"
        )
        if has_audio:
            parts.append(
                f"[{index}:a]aresample=48000,aformat=sample_fmts=fltp:"
                f"channel_layouts=stereo[a{index}]"
            )
        else:
            # Silêncio exatamente da duração do trecho, senão o concat
            # estica o segmento até o fim do áudio gerado.
            duration = (
                segment_durations[index]
                if segment_durations and segment_durations[index] > 0
                else 1.0
            )
            parts.append(
                f"anullsrc=channel_layout=stereo:sample_rate=48000,"
                f"atrim=0:{duration:.3f}[a{index}]"
            )
        concat_inputs.append(f"[v{index}][a{index}]")
    parts.append(
        "".join(concat_inputs)
        + f"concat=n={len(segments)}:v=1:a=1[v_final][a_final]"
    )
    encoder_args = (
        ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20", "-b:v", "6M"]
        if encoder == "h264_nvenc"
        else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-b:v", "6M"]
    )
    return cmd + [
        "-filter_complex", ";".join(parts),
        "-map", "[v_final]", "-map", "[a_final]",
        *encoder_args,
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
        str(output_path),
    ]


def concat_brand_segments(segments: Sequence[Path], output_path: Path) -> Path:
    """Concatena vinheta(s) e corte já renderizado num MP4 só."""
    if len(segments) < 2:
        raise ValueError("concat_brand_segments requer pelo menos dois trechos.")
    has_audio = [_has_audio(Path(segment)) for segment in segments]
    durations = [probe_duration_sec(Path(segment)) for segment in segments]
    nvenc_cmd = build_concat_command(
        segments, has_audio, output_path,
        encoder="h264_nvenc", segment_durations=durations,
    )
    cpu_cmd = build_concat_command(
        segments, has_audio, output_path, segment_durations=durations
    )
    _run_with_encoder_fallback(nvenc_cmd, cpu_cmd, f"Vinheta concatenada: {output_path.name}")
    return output_path
