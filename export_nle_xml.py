"""Exportação da timeline do corte em FCPXML (Final Cut Pro XML 1.9) —
importável tanto no Adobe Premiere quanto no DaVinci Resolve.

Este módulo nunca existiu na versão anterior do worker: `stage4_render.py`
importava `export_fcpxml_sequence` daqui e quebrava com `ModuleNotFoundError`
assim que qualquer vídeo chegava ao último estágio da pipeline.

Referencia o vídeo-fonte original (não o corte já renderizado) com os pontos
de entrada/saída do corte — permite reconformar contra o material bruto em
alta resolução dentro do editor, que é o ponto de gerar XML em vez de só
entregar o MP4 pronto.
"""
from fractions import Fraction
from pathlib import Path
from typing import Optional
from xml.sax.saxutils import escape


def _rational_seconds(value: float) -> str:
    frac = Fraction(value).limit_denominator(1_000_000)
    return f"{frac.numerator}/{frac.denominator}s"


def _file_uri(path_str: str) -> str:
    return Path(path_str).resolve().as_uri()


def export_fcpxml_sequence(
    source_video_path: str,
    start_time_sec: float,
    end_time_sec: float,
    clip_name: str,
    xml_output_path: Path,
    srt_subtitle_path: Optional[str] = None,
) -> Path:
    duration_sec = end_time_sec - start_time_sec
    if duration_sec <= 0:
        raise ValueError(f"Duração inválida para exportação XML: {duration_sec}s")

    safe_name = escape(clip_name)
    source_uri = _file_uri(source_video_path)
    start_rt = _rational_seconds(start_time_sec)
    dur_rt = _rational_seconds(duration_sec)

    note = (
        f'\n        <note>Legenda gerada em: {escape(srt_subtitle_path)}</note>'
        if srt_subtitle_path else ""
    )

    xml_content = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE fcpxml>
<fcpxml version="1.9">
  <resources>
    <format id="r1" name="FFVideoFormatVertical1080p" width="1080" height="1920"/>
    <asset id="r2" name="{safe_name}_source" src="{source_uri}" hasVideo="1" hasAudio="1" format="r1"/>
  </resources>
  <library>
    <event name="CutClip">
      <project name="{safe_name}">
        <sequence format="r1" duration="{dur_rt}">
          <spine>
            <asset-clip ref="r2" name="{safe_name}" offset="0s" start="{start_rt}" duration="{dur_rt}">{note}
            </asset-clip>
          </spine>
        </sequence>
      </project>
    </event>
  </library>
</fcpxml>
"""

    xml_output_path.parent.mkdir(parents=True, exist_ok=True)
    xml_output_path.write_text(xml_content, encoding="utf-8")
    return xml_output_path
