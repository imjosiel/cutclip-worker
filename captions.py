"""Geração de legenda estilo karaokê (.ass) a partir de palavras com timestamp.

`clip_start_sec` é sempre o `start_sec` absoluto do corte no vídeo-fonte — os
timestamps das palavras (também absolutos, vindos do Whisper) são convertidos
pra tempo relativo ao início do clipe aqui, uma vez só, nesse módulo.

Ao contrário da versão anterior, esta função não aceita lista de palavras
vazia com um fallback silencioso — se não há palavras, é erro do chamador
(o Stage 2 já garante que todo candidato tem pelo menos uma palavra).
"""
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from artifact_schemas import WordTimestamp
from schemas import StyleConfig

_CHUNK_SIZE = 4
_DEFAULT_FONT_SIZE = 70
_DEFAULT_VERTICAL_POSITION = 1620


def _hex_to_ass_color(value: str) -> str:
    """#RRGGBB -> &HAABBGGRR (ordem de canais do ASS), alpha opaco."""
    match = re.fullmatch(r"#([0-9A-Fa-f]{6})", (value or "").strip())
    if not match:
        return "&H00FFFFFF"
    rr, gg, bb = match.group(1)[0:2], match.group(1)[2:4], match.group(1)[4:6]
    return f"&H00{bb}{gg}{rr}".upper()


@dataclass(frozen=True)
class _ResolvedStyle:
    font_name: str
    font_size: int
    base_color: str      # ASS, palavras inativas
    active_color: str    # ASS, palavra acesa do karaokê
    vertical_position: int
    chunk_size: int
    active_scale: int    # % de escala da palavra acesa (100 = sem zoom)


def _normalize_preset(value: Optional[str]) -> str:
    text = unicodedata.normalize("NFKD", value or "")
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def resolve_caption_style(style: Optional[StyleConfig] = None) -> _ResolvedStyle:
    """Traduz o StyleConfig (Fase 2) pros parâmetros do .ass.

    Sem `highlight_color`, mantém o visual histórico: texto branco e a
    palavra acesa na `subtitle_color` (default verde). Com
    `highlight_color`, `subtitle_color` vira a cor base do texto e o
    highlight acende a palavra ativa.
    Presets conhecidos: `neutro`/`clean`/`minimal` (sem zoom, blocos de 6),
    `sermao`/`bold`/`impacto` (zoom maior); qualquer outro valor cai no
    karaokê padrão sem quebrar.
    """
    style = style or StyleConfig()
    font_name = re.sub(r"[,{}\\]", "", style.font_name or "").strip() or "Arial Black"
    if style.highlight_color:
        base_color = _hex_to_ass_color(style.subtitle_color)
        active_color = _hex_to_ass_color(style.highlight_color)
    else:
        base_color = "&H00FFFFFF"
        active_color = _hex_to_ass_color(style.subtitle_color)

    chunk_size, active_scale = _CHUNK_SIZE, 130
    preset = _normalize_preset(style.subtitle_preset)
    if preset in {"neutro", "clean", "minimal", "minimo"}:
        chunk_size, active_scale = 6, 100
    elif preset in {"sermao", "bold", "impacto", "destaque"}:
        chunk_size, active_scale = 3, 140

    return _ResolvedStyle(
        font_name=font_name,
        font_size=style.font_size or _DEFAULT_FONT_SIZE,
        base_color=base_color,
        active_color=active_color,
        vertical_position=max(0, min(1920, style.vertical_position)),
        chunk_size=chunk_size,
        active_scale=active_scale,
    )


def _header(resolved: _ResolvedStyle) -> str:
    return f"""[Script Info]
Title: CutClip Karaoke Subtitles
ScriptType: v4.00+
WrapStyle: 0
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.601
PlayResX: 1080
PlayResY: 1920

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: CutClipKaraoke,{resolved.font_name},{resolved.font_size},{resolved.base_color},{resolved.active_color},&H00000000,&H90000000,-1,0,0,0,100,100,0,0,1,5,2,2,40,40,260,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def _to_ass_timestamp(sec: float) -> str:
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    cs = int(round((sec - int(sec)) * 100))
    return f"{h:d}:{m:02d}:{s:02d}.{cs:02d}"


def generate_karaoke_ass(
    words: List[WordTimestamp],
    clip_start_sec: float,
    ass_output_path: Path,
    style: Optional[StyleConfig] = None,
) -> Path:
    if not words:
        raise ValueError("generate_karaoke_ass requer pelo menos uma palavra com timestamp.")

    resolved = resolve_caption_style(style)
    ordered_words = sorted(words, key=lambda w: w.start)
    dialogue_events_raw = []

    for k in range(0, len(ordered_words), resolved.chunk_size):
        chunk = ordered_words[k:k + resolved.chunk_size]

        for active_idx, active_word in enumerate(chunk):
            w_start = max(0.0, active_word.start - clip_start_sec)
            if active_idx < len(chunk) - 1:
                w_end = max(w_start + 0.15, chunk[active_idx + 1].start - clip_start_sec)
            else:
                w_end = max(w_start + 0.15, active_word.end - clip_start_sec)

            formatted_words = []
            for idx, w in enumerate(chunk):
                clean = w.word.upper().strip()
                if idx == active_idx:
                    formatted_words.append(
                        "{\\c" + resolved.active_color + "&"
                        f"\\fscx{resolved.active_scale}\\fscy{resolved.active_scale}" + "}"
                        + clean + r"{\rCutClipKaraoke}"
                    )
                else:
                    formatted_words.append(
                        "{\\c" + resolved.base_color + r"&\fscx100\fscy100}" + clean
                    )

            if len(chunk) >= 3:
                mid = (len(chunk) + 1) // 2
                phrase_text = " ".join(formatted_words[:mid]) + r"\N" + " ".join(formatted_words[mid:])
            else:
                phrase_text = " ".join(formatted_words) + r"\N "

            dialogue_events_raw.append({
                "start": w_start,
                "end": w_end,
                "text": f"{{\\pos(540,{resolved.vertical_position})}}" + phrase_text,
            })

    dialogue_events_raw.sort(key=lambda e: e["start"])

    # Um evento nunca pode terminar depois que o próximo começa.
    for i in range(len(dialogue_events_raw) - 1):
        if dialogue_events_raw[i]["end"] > dialogue_events_raw[i + 1]["start"]:
            dialogue_events_raw[i]["end"] = dialogue_events_raw[i + 1]["start"]

    lines = [_header(resolved)]
    for ev in dialogue_events_raw:
        end = ev["end"] if ev["end"] > ev["start"] else ev["start"] + 0.10
        lines.append(
            f"Dialogue: 0,{_to_ass_timestamp(ev['start'])},{_to_ass_timestamp(end)},"
            f"CutClipKaraoke,,0,0,0,,{ev['text']}"
        )

    ass_output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ass_output_path
