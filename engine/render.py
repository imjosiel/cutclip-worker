from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont

from .domain import Word
from .styles import CompositionStyle, composition_style_from_dict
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


def _ass_escape(text: str) -> str:
    return text.replace("{", r"\{").replace("}", r"\}").replace("\n", " ").strip()


def _find_font(font_name: str) -> str | None:
    font_dir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    for filename in (f"{font_name}.ttf", f"{font_name.replace(' ', '')}.ttf"):
        path = font_dir / filename
        if path.exists():
            return str(path)
    return None


def _ass_alignment(anchor: str) -> int:
    return {
        "bottom-left": 1, "bottom-center": 2, "bottom-right": 3,
        "center-left": 4, "center": 5, "center-right": 6,
        "top-left": 7, "top-center": 8, "top-right": 9,
    }.get(anchor, 5)


def write_ass(words: Sequence[Word], clip_start: float, clip_end: float, path: Path, *, style: CompositionStyle | dict | None = None) -> None:
    """Phrase captions with active-word highlighting at a user-configured normalized position."""
    config = style if isinstance(style, CompositionStyle) else composition_style_from_dict(style)
    s = config.caption
    lines = [
        "[Script Info]", "Title: CutClip Captions", "ScriptType: v4.00+", "WrapStyle: 0",
        "ScaledBorderAndShadow: yes", "PlayResX: 1080", "PlayResY: 1920", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: CutClip,{s.font},{s.font_size},{s.primary_color},{s.active_color},{s.outline_color},{s.background_color},{-1 if s.bold else 0},0,0,0,100,100,0,0,1,{s.outline},{s.shadow},{_ass_alignment(s.position.anchor)},40,40,{s.margin_v},1",
        "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    if not s.enabled:
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return
    visible = [w for w in words if min(w.end, clip_end) > max(w.start, clip_start) and w.text.strip()]
    events: list[tuple[float, float, str]] = []
    chunk_size = max(1, int(s.words_per_phrase))
    for offset in range(0, len(visible), chunk_size):
        chunk = visible[offset:offset + chunk_size]
        for active_idx, active_word in enumerate(chunk):
            start = max(0.0, active_word.start - clip_start)
            next_start = chunk[active_idx + 1].start if active_idx + 1 < len(chunk) else active_word.end
            end = max(start + 0.10, min(clip_end, next_start) - clip_start)
            if end <= start:
                continue
            formatted: list[str] = []
            for idx, word in enumerate(chunk):
                text = _ass_escape(word.text.upper() if s.uppercase else word.text)
                if idx == active_idx:
                    formatted.append(f"{{\\c{s.active_color}\\fscx{s.active_scale}\\fscy{s.active_scale}}}{text}{{\\rCutClip}}")
                else:
                    formatted.append(f"{{\\c{s.primary_color}\\fscx100\\fscy100}}{text}")
            if len(formatted) >= 3:
                middle = (len(formatted) + 1) // 2
                phrase = " ".join(formatted[:middle]) + r"\N" + " ".join(formatted[middle:])
            else:
                phrase = " ".join(formatted) + r"\N "
            x = s.position_x
            y = s.position_y
            events.append((start, end, f"{{\\pos({x},{y})}}{phrase}"))
    events.sort(key=lambda item: item[0])
    for index, (start, end, text) in enumerate(events):
        if index + 1 < len(events):
            end = min(end, events[index + 1][0])
        if end > start:
            lines.append(f"Dialogue: 0,{_ass_time(start)},{_ass_time(end)},CutClip,,0,0,0,,{text}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _anchor_factors(anchor: str) -> tuple[float, float]:
    horizontal = 0.0 if anchor.endswith("left") else 1.0 if anchor.endswith("right") else 0.5
    vertical = 0.0 if anchor.startswith("top") else 1.0 if anchor.startswith("bottom") else 0.5
    return horizontal, vertical


def generate_title_mask(title: str, output_path: Path, *, style: CompositionStyle | dict | None = None, width: int = 1080, height: int = 1920) -> Path:
    """Create the rounded title panel with transparent text revealing the video below."""
    config = style if isinstance(style, CompositionStyle) else composition_style_from_dict(style)
    s = config.title
    clean = re.sub(r"[^\w\s\-\,\.\!\?]", "", title or "").strip()
    if s.uppercase:
        clean = clean.upper()
    if not clean:
        return output_path
    words = clean.split(); lines: list[str] = []; current: list[str] = []
    for word in words:
        candidate = " ".join(current + [word])
        if current and len(candidate) > 14:
            lines.append(" ".join(current)); current = [word]
        else:
            current.append(word)
    if current:
        lines.append(" ".join(current))
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0)); draw = ImageDraw.Draw(image)
    font_path = _find_font(s.font) or _find_font("Arial")
    try:
        font = ImageFont.truetype(font_path, s.font_size) if font_path else ImageFont.load_default()
    except Exception:
        font = ImageFont.load_default()
    boxes = [draw.textbbox((0, 0), line, font=font) for line in lines]
    widths = [b[2] - b[0] for b in boxes]; heights = [b[3] - b[1] for b in boxes]
    box_w = min(s.max_width, max(widths, default=400) + s.box_padding_x * 2)
    total_h = sum(heights) + max(0, len(lines) - 1) * s.line_spacing
    box_h = total_h + s.box_padding_y * 2
    hx, vy = _anchor_factors(s.position.anchor)
    bx1 = int(width * s.position.x - box_w * hx)
    by1 = int(height * s.position.y - box_h * vy)
    bx1 = max(0, min(width - box_w, bx1)); by1 = max(0, min(height - box_h, by1))
    bx2, by2 = bx1 + box_w, by1 + box_h
    draw.rounded_rectangle([bx1, by1, bx2, by2], radius=s.corner_radius, fill=s.box_color)
    y = by1 + s.box_padding_y
    for idx, line in enumerate(lines):
        lw = widths[idx]
        fill = (0, 0, 0, 0) if s.video_through_text else (0, 0, 0, 255)
        draw.text((bx1 + (box_w - lw) // 2, y), line, font=font, fill=fill)
        y += heights[idx] + s.line_spacing
    image.save(output_path)
    return output_path


def _simplify_camera_points(camera: Sequence[CameraPoint], clip_start: float, *, max_points: int = 32) -> list[CameraPoint]:
    points = sorted(camera, key=lambda point: point.timestamp)
    if not points:
        return []
    normalized = [CameraPoint(max(0.0, p.timestamp - clip_start), p.center_x, p.center_y, p.zoom) for p in points]
    if len(normalized) <= max_points:
        return normalized
    return [normalized[round(i * (len(normalized) - 1) / (max_points - 1))] for i in range(max_points)]


def _camera_x_expression(camera: Sequence[CameraPoint], crop_width: int, source_width: int) -> str:
    if not camera:
        return str(max(0, (source_width - crop_width) // 2))
    points = sorted(camera, key=lambda point: point.timestamp)
    expression = f"{points[-1].center_x:.2f}"
    for index in range(len(points) - 2, -1, -1):
        current, nxt = points[index], points[index + 1]
        if nxt.timestamp <= current.timestamp:
            continue
        center = f"({current.center_x:.2f}+({nxt.center_x:.2f}-{current.center_x:.2f})*(t-{current.timestamp:.3f})/{nxt.timestamp-current.timestamp:.3f})"
        expression = f"if(lt(t\\,{nxt.timestamp:.3f})\\,{center}\\,{expression})"
    return f"clip(({expression})-{crop_width}/2\\,0\\,{max(0, source_width-crop_width)})"


def _probe_video_size(video_path: Path) -> tuple[int, int]:
    result = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "json", str(video_path)], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr[-2000:]}")
    try:
        stream = json.loads(result.stdout)["streams"][0]
        return int(stream["width"]), int(stream["height"])
    except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError("ffprobe did not return valid video dimensions") from exc


def render_vertical_clip(video_path: Path, output_path: Path, start: float, end: float, subtitle_path: Path | None = None, *, camera: Sequence[CameraPoint] | None = None, title: str | None = None, style: CompositionStyle | dict | None = None, width: int = 1080, height: int = 1920, encoder: str = "h264_nvenc") -> None:
    config = style if isinstance(style, CompositionStyle) else composition_style_from_dict(style)
    duration = max(0.01, end - start)
    source_width, source_height = _probe_video_size(video_path)
    crop_width = max(2, min(source_width, int(source_height * 9 / 16)) // 2 * 2)
    crop_height = source_height
    if camera:
        x_expr = _camera_x_expression(_simplify_camera_points(camera, start), crop_width, source_width)
        vf = f"crop={crop_width}:{crop_height}:{x_expr}:0,scale={width}:{height}"
    else:
        vf = f"crop={crop_width}:{crop_height}:(iw-{crop_width})/2:0,scale={width}:{height}"
    inputs = ["-ss", str(start), "-i", str(video_path)]
    graph = f"[0:v]{vf}[base]"; label = "base"
    title_path = output_path.with_suffix(".title.png")
    if title and config.title.enabled:
        generate_title_mask(title, title_path, style=config, width=width, height=height)
        inputs += ["-loop", "1", "-i", str(title_path)]
        graph += f";[1:v]format=rgba[title];[{label}][title]overlay=0:0:enable='between(t,0,{config.title.duration:.3f})'[titled]"
        label = "titled"
    if subtitle_path:
        sub = subtitle_path.as_posix().replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
        graph += f";[{label}]subtitles='{sub}'[final]"; label = "final"
    graph += f";[{label}]format=yuv420p[outv]"
    command = ["ffmpeg", "-y", *inputs, "-t", str(duration), "-filter_complex", graph, "-map", "[outv]", "-map", "0:a?", "-c:v", encoder, "-preset", "p4", "-b:v", "6M", "-c:a", "aac", "-b:a", "192k", str(output_path)]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg render failed: {result.stderr[-4000:]}")
    if title_path.exists():
        title_path.unlink()
