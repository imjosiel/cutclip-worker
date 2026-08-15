from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Sequence

from .domain import Word
from .vision import CameraPoint


def _ass_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    whole = int(seconds % 60)
    centiseconds = int(round((seconds - int(seconds)) * 100))
    if centiseconds >= 100:
        whole += 1
        centiseconds = 0
    return f"{hours}:{minutes:02d}:{whole:02d}.{centiseconds:02d}"


def write_ass(words: Sequence[Word], clip_start: float, clip_end: float, path: Path, *, style: dict | None = None) -> None:
    style = style or {}
    font = style.get("font", "Arial")
    font_size = int(style.get("font_size", 72))
    primary = style.get("primary_color", "&H00FFFFFF")
    outline = int(style.get("outline", 4))
    margin_v = int(style.get("margin_v", 180))
    lines = [
        "[Script Info]", "ScriptType: v4.00+", "PlayResX: 1080", "PlayResY: 1920", "",
        "[V4+ Styles]", "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Default,{font},{font_size},{primary},&H000000FF,&H00000000,&H80000000,1,0,0,0,100,100,0,0,1,{outline},0,2,60,60,{margin_v},1", "",
        "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    for word in words:
        start = max(word.start, clip_start)
        end = min(word.end, clip_end)
        if end <= start:
            continue
        text = word.text.replace("{", "\\{").replace("}", "\\}").strip()
        if text:
            lines.append(f"Dialogue: 0,{_ass_time(start - clip_start)},{_ass_time(end - clip_start)},Default,,0,0,0,,{text}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _camera_x_expression(camera: Sequence[CameraPoint], clip_start: float, crop_width_expr: str) -> str:
    """Build a piecewise-linear FFmpeg expression for the horizontal camera."""
    points = sorted(camera, key=lambda point: point.timestamp)
    fallback = f"(iw-({crop_width_expr}))/2"
    if not points:
        return fallback

    normalized = [(max(0.0, point.timestamp - clip_start), point.center_x) for point in points]
    expression = f"({normalized[-1][1]:.3f})"
    for index in range(len(normalized) - 2, -1, -1):
        t0, x0 = normalized[index]
        t1, x1 = normalized[index + 1]
        if t1 <= t0:
            continue
        center = f"({x0:.3f}+({x1:.3f}-{x0:.3f})*(t-{t0:.3f})/{t1-t0:.3f})"
        expression = f"if(lt(t\\,{t1:.3f})\\,{center}\\,{expression})"

    crop_width = f"({crop_width_expr})"
    return f"clip(({expression})-({crop_width})/2\\,0\\,max(0\\,iw-({crop_width})))"


def render_vertical_clip(
    video_path: Path,
    output_path: Path,
    start: float,
    end: float,
    subtitle_path: Path | None = None,
    *,
    camera: Sequence[CameraPoint] | None = None,
    width: int = 1080,
    height: int = 1920,
    encoder: str = "h264_nvenc",
) -> None:
    duration = max(0.01, end - start)
    # Keep the crop width even so the result is valid for common hardware encoders.
    # Escape the comma because this expression is parsed by FFmpeg's filtergraph parser.
    crop_width = r"trunc(min(iw\,ih*9/16)/2)*2"
    if camera:
        x_expr = _camera_x_expression(camera, start, crop_width)
        vf = f"crop={crop_width}:ih:{x_expr}:0,scale={width}:{height}"
    else:
        vf = f"scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
    if subtitle_path:
        subtitle_filter_path = subtitle_path.as_posix().replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
        vf += f",subtitles='{subtitle_filter_path}'"
    command = [
        "ffmpeg", "-y", "-ss", str(start), "-i", str(video_path), "-t", str(duration),
        "-vf", vf,
        "-c:v", encoder, "-preset", "p4", "-b:v", "6M",
        "-c:a", "aac", "-b:a", "128k", str(output_path),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg render failed: {result.stderr[-4000:]}")
