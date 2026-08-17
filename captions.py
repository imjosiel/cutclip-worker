"""Geração de legenda estilo karaokê (.ass) a partir de palavras com timestamp.

`clip_start_sec` é sempre o `start_sec` absoluto do corte no vídeo-fonte — os
timestamps das palavras (também absolutos, vindos do Whisper) são convertidos
pra tempo relativo ao início do clipe aqui, uma vez só, nesse módulo.

Ao contrário da versão anterior, esta função não aceita lista de palavras
vazia com um fallback silencioso — se não há palavras, é erro do chamador
(o Stage 2 já garante que todo candidato tem pelo menos uma palavra).
"""
from pathlib import Path
from typing import List

from artifact_schemas import WordTimestamp

_HEADER = """[Script Info]
Title: CutClip Karaoke Subtitles
ScriptType: v4.00+
WrapStyle: 0
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.601
PlayResX: 1080
PlayResY: 1920

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: CutClipKaraoke,Arial Black,70,&H00FFFFFF,&H0000FF00,&H00000000,&H90000000,-1,0,0,0,100,100,0,0,1,5,2,2,40,40,260,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

_CHUNK_SIZE = 4


def _to_ass_timestamp(sec: float) -> str:
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    cs = int(round((sec - int(sec)) * 100))
    return f"{h:d}:{m:02d}:{s:02d}.{cs:02d}"


def generate_karaoke_ass(words: List[WordTimestamp], clip_start_sec: float, ass_output_path: Path) -> Path:
    if not words:
        raise ValueError("generate_karaoke_ass requer pelo menos uma palavra com timestamp.")

    ordered_words = sorted(words, key=lambda w: w.start)
    dialogue_events_raw = []

    for k in range(0, len(ordered_words), _CHUNK_SIZE):
        chunk = ordered_words[k:k + _CHUNK_SIZE]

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
                    formatted_words.append(r"{\c&H00FF00&\fscx130\fscy130}" + clean + r"{\rCutClipKaraoke}")
                else:
                    formatted_words.append(r"{\c&H00FFFFFF&\fscx100\fscy100}" + clean)

            if len(chunk) >= 3:
                mid = (len(chunk) + 1) // 2
                phrase_text = " ".join(formatted_words[:mid]) + r"\N" + " ".join(formatted_words[mid:])
            else:
                phrase_text = " ".join(formatted_words) + r"\N "

            dialogue_events_raw.append({
                "start": w_start,
                "end": w_end,
                "text": r"{\pos(540,1620)}" + phrase_text,
            })

    dialogue_events_raw.sort(key=lambda e: e["start"])

    # Um evento nunca pode terminar depois que o próximo começa.
    for i in range(len(dialogue_events_raw) - 1):
        if dialogue_events_raw[i]["end"] > dialogue_events_raw[i + 1]["start"]:
            dialogue_events_raw[i]["end"] = dialogue_events_raw[i + 1]["start"]

    lines = [_HEADER]
    for ev in dialogue_events_raw:
        end = ev["end"] if ev["end"] > ev["start"] else ev["start"] + 0.10
        lines.append(
            f"Dialogue: 0,{_to_ass_timestamp(ev['start'])},{_to_ass_timestamp(end)},"
            f"CutClipKaraoke,,0,0,0,,{ev['text']}"
        )

    ass_output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ass_output_path
