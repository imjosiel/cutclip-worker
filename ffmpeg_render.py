"""Stage 4 (parte 1) — Renderização do corte vertical 9:16 com FFmpeg.

O recorte segue os `camera_keyframes` já calculados no Stage 3 — nenhuma
detecção roda de novo aqui.
"""
import json
import subprocess
from pathlib import Path
from typing import List

from artifact_schemas import CameraKeyframe


def _get_video_info(video_path: Path):
    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_streams", "-show_format", str(video_path),
    ]
    data = json.loads(subprocess.check_output(cmd))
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


def render_vertical_clip(
    video_path: Path,
    start_sec: float,
    duration_sec: float,
    title_png_path: Path,
    ass_path: Path,
    camera_keyframes: List[CameraKeyframe],
    output_path: Path,
) -> Path:
    in_w, in_h, fps = _get_video_info(video_path)
    crop_w = int(round(in_h * 9.0 / 16.0))

    if camera_keyframes:
        sendcmd_file = output_path.with_suffix(".cmd.txt")
        _write_sendcmd_from_keyframes(camera_keyframes, start_sec, sendcmd_file)
        crop_filter = f"sendcmd=f='{_escape_ffmpeg_path(sendcmd_file)}',crop=w={crop_w}:h={in_h}:x=0:y=0"
    else:
        sendcmd_file = None
        default_x = max(0, (in_w - crop_w) // 2)
        crop_filter = f"crop=w={crop_w}:h={in_h}:x={default_x}:y=0"

    filter_graph = (
        f"[0:v]{crop_filter},scale=1080:1920[v_scaled];"
        f"[1:v]format=rgba[title_mask];"
        f"[v_scaled][title_mask]overlay=x=0:y=0:enable='between(t,0,3.5)'[v_titled];"
        f"[v_titled]subtitles='{_escape_ffmpeg_path(ass_path)}'[v_final]"
    )

    base_cmd = [
        "ffmpeg", "-y",
        "-ss", str(start_sec),
        "-t", str(duration_sec),
        "-i", str(video_path),
        "-i", str(title_png_path),
        "-filter_complex", filter_graph,
        "-map", "[v_final]",
        "-map", "0:a",
    ]
    audio_args = ["-c:a", "aac", "-b:a", "192k"]
    nvenc_cmd = base_cmd + [
        "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20", "-b:v", "6M",
    ] + audio_args + [str(output_path)]
    cpu_cmd = base_cmd + [
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-b:v", "6M",
    ] + audio_args + [str(output_path)]

    try:
        subprocess.run(nvenc_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        print(f"[+] Renderizado com NVENC: {output_path.name}")
    except subprocess.CalledProcessError as first_error:
        detail = (first_error.stderr or b"").decode("utf-8", errors="replace").strip()[-1000:]
        if detail:
            print(f"[+] NVENC indisponível, tentando CPU: {detail.splitlines()[-1]}")
        try:
            subprocess.run(cpu_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            print(f"[+] Renderizado com libx264 (fallback CPU): {output_path.name}")
        except subprocess.CalledProcessError as cpu_error:
            cpu_detail = (cpu_error.stderr or b"").decode("utf-8", errors="replace").strip()[-1500:]
            raise RuntimeError(f"FFmpeg falhou no NVENC e no fallback CPU:\n{cpu_detail}") from cpu_error

    if sendcmd_file and sendcmd_file.exists():
        sendcmd_file.unlink()

    return output_path
