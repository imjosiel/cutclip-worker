from __future__ import annotations

import json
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


def _simplify_camera_points(camera: Sequence[CameraPoint], clip_start: float, *, max_points: int = 32) -> list[CameraPoint]:
    """Reduce dense YOLO camera tracking to a bounded set of render keyframes."""
    points = sorted(camera, key=lambda point: point.timestamp)
    if not points:
        return []

    normalized = [
        CameraPoint(max(0.0, point.timestamp - clip_start), point.center_x, point.center_y, point.zoom)
        for point in points
    ]

    # Always keep the first/last point and sample the rest uniformly. This keeps
    # the FFmpeg expression bounded even when YOLO produced one point per frame.
    if len(normalized) <= max_points:
        return normalized

    selected: list[CameraPoint] = []
    for index in range(max_points):
        source_index = round(index * (len(normalized) - 1) / (max_points - 1))
        selected.append(normalized[source_index])
    return selected


def _camera_x_expression(camera: Sequence[CameraPoint], crop_width: int, source_width: int) -> str:
    """Build a bounded piecewise-linear FFmpeg expression for horizontal camera motion."""
    if not camera:
        return str(max(0, (source_width - crop_width) // 2))

    points = sorted(camera, key=lambda point: point.timestamp)
    expression = f"{points[-1].center_x:.2f}"
    for index in range(len(points) - 2, -1, -1):
        current = points[index]
        next_point = points[index + 1]
        if next_point.timestamp <= current.timestamp:
            continue
        center = (
            f"({current.center_x:.2f}+({next_point.center_x:.2f}-{current.center_x:.2f})"
            f"*(t-{current.timestamp:.3f})/{next_point.timestamp-current.timestamp:.3f})"
        )
        expression = f"if(lt(t\\,{next_point.timestamp:.3f})\\,{center}\\,{expression})"

    max_x = max(0, source_width - crop_width)
    return f"clip(({expression})-{crop_width}/2\\,0\\,{max_x})"


def _probe_video_size(video_path: Path) -> tuple[int, int]:
    """Read the source dimensions using ffprobe."""
    command = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-of", "json",
        str(video_path),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr[-2000:]}")
    try:
        stream = json.loads(result.stdout)["streams"][0]
        return int(stream["width"]), int(stream["height"])
    except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError("ffprobe did not return valid video dimensions") from exc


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
    source_width, source_height = _probe_video_size(video_path)

    # Compute an even 9:16 crop from the actual source dimensions instead of
    # asking FFmpeg to evaluate a nested min()/trunc() expression at runtime.
    crop_width = max(2, min(source_width, int(source_height * 9 / 16)) // 2 * 2)
    crop_height = source_height

    if camera:
        simplified_camera = _simplify_camera_points(camera, start)
        x_expr = _camera_x_expression(simplified_camera, crop_width, source_width)
        vf = f"crop={crop_width}:{crop_height}:{x_expr}:0,scale={width}:{height}"
    else:
        vf = f"crop={crop_width}:{crop_height}:(iw-{crop_width})/2:0,scale={width}:{height}"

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
