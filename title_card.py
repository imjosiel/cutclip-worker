"""Gera a imagem PNG (com alpha) do cartão de título sobreposto no topo do corte."""
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

import config

FALLBACK_TITLE = "CONFIRA ESSE CORTE"

_CANDIDATE_FONT_PATHS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "C:\\Windows\\Fonts\\ariblk.ttf",
    "arial.ttf",
]


def _load_font(size: int) -> ImageFont.FreeTypeFont:
    candidates = [config.FONT_PATH] if config.FONT_PATH else []
    candidates += _CANDIDATE_FONT_PATHS
    for path in candidates:
        if not path:
            continue
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _hex_to_rgba(value: str | None) -> tuple[int, int, int, int]:
    """Cor primária do kit de marca (#RRGGBB); inválida/ausente = branco histórico."""
    match = re.fullmatch(r"#([0-9A-Fa-f]{6})", (value or "").strip())
    if not match:
        return (255, 255, 255, 255)
    hex_value = match.group(1)
    return (
        int(hex_value[0:2], 16),
        int(hex_value[2:4], 16),
        int(hex_value[4:6], 16),
        255,
    )


def generate_title_card_png(
    title_text: str,
    output_png_path: Path,
    video_w: int = 1080,
    video_h: int = 1920,
    fill_color: str | None = None,
) -> Path:
    clean_title = re.sub(r"[^\w\s\-,.!?]", "", title_text).strip().upper()
    if not clean_title:
        clean_title = FALLBACK_TITLE

    words = clean_title.split()
    lines = []
    current = []
    for w in words:
        current.append(w)
        if len(" ".join(current)) > 14:
            lines.append(" ".join(current[:-1]))
            current = [w]
    if current:
        lines.append(" ".join(current))

    mask = Image.new("RGBA", (video_w, video_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(mask)
    font = _load_font(48)

    line_bboxes = [draw.textbbox((0, 0), l, font=font) for l in lines]
    line_widths = [b[2] - b[0] for b in line_bboxes]
    line_heights = [b[3] - b[1] for b in line_bboxes]

    max_w = max(line_widths) if line_widths else 400
    total_h = sum(line_heights) + max(0, len(lines) - 1) * 16

    box_w = min(800, max_w + 70)
    box_h = total_h + 50
    bx1 = (video_w - box_w) // 2
    by1 = (video_h - box_h) // 2
    bx2 = bx1 + box_w
    by2 = by1 + box_h

    draw.rounded_rectangle([bx1, by1, bx2, by2], radius=22, fill=_hex_to_rgba(fill_color))

    curr_y = by1 + 25
    for idx, line in enumerate(lines):
        lw = line_widths[idx]
        lh = line_heights[idx]
        # alpha=0: recorta um "buraco" transparente no retângulo opaco, deixando
        # o vídeo por trás aparecer através das letras (não é texto preto sólido).
        draw.text(((video_w - lw) // 2, curr_y), line, font=font, fill=(0, 0, 0, 0))
        curr_y += lh + 16

    output_png_path.parent.mkdir(parents=True, exist_ok=True)
    mask.save(output_png_path)
    return output_png_path
