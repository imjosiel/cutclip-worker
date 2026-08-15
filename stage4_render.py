import os
import sys
import json
import subprocess
from pathlib import Path
from typing import List, Dict, Any

SCRATCH_DIR = Path(r"C:\Users\Josiel\.gemini\antigravity\brain\d40d9a3e-b1cb-4fed-aa51-8e637ddcba6c\scratch")
sys.path.append(str(SCRATCH_DIR))

from dynamic_body_tracker import render_dynamic_body_tracked_clip, generate_animated_green_ass
from export_nle_xml import export_fcpxml_sequence
from artifact_schemas import CandidatePoolArtifact, EditCompositionArtifact

def run_stage4_render_edits(
    candidate_pool: CandidatePoolArtifact,
    edits: List[EditCompositionArtifact],
    video_path: Path,
    output_dir: Path
) -> List[Dict[str, Any]]:
    """
    Stage 4 — Composition & Rendering:
    Renderiza os clipes Finais 9:16 com a aceleração de hardware GPU (NVENC),
    legendas animadas e exportação NLE (XML).
    """
    verdes_dir = output_dir / "01_videos_legendas_verdes"
    xml_dir = output_dir / "04_xml_premiere_davinci"
    legendas_dir = output_dir / "03_legendas_srt_ass"

    for d in [verdes_dir, xml_dir, legendas_dir]:
        d.mkdir(parents=True, exist_ok=True)

    rendered_results = []
    candidates_map = {c.candidate_id: c for c in candidate_pool.candidates}

    for edit in edits:
        cand = candidates_map.get(edit.candidate_id)
        if not cand:
            continue

        c_start = cand.start_sec
        cut_duration = cand.duration_sec
        c_end = cand.end_sec
        clip_name = f"Corte_{edit.candidate_id}_{video_path.stem}"

        print(f"[Stage 4] Renderizando {clip_name} ({cut_duration:.1f}s)...")

        # 1. Gera Legenda ASS com suporte a palavras transcritas e regra anti-sobreposição
        ass_path = legendas_dir / f"{clip_name}_GreenSub.ass"
        
        words_data = [w.model_dump() for w in cand.words]
        clip_segments = [{"words": words_data}] if words_data else [{
            "words": [{"word": video_path.stem.upper(), "start": c_start + 1.0, "end": c_start + 3.0}]
        }]

        generate_animated_green_ass(clip_segments, c_start, ass_path)

        # 2. Renderização FFmpeg NVENC 9:16 na GPU
        out_mp4 = verdes_dir / edit.output_mp4_filename
        render_dynamic_body_tracked_clip(
            video_path, c_start, cut_duration, edit.title, ass_path, out_mp4
        )

        # 3. Exportação XML de Linha do Tempo
        out_xml = xml_dir / edit.output_xml_filename
        export_fcpxml_sequence(
            source_video_path=str(video_path),
            start_time_sec=c_start,
            end_time_sec=c_end,
            clip_name=clip_name,
            xml_output_path=out_xml,
            srt_subtitle_path=str(ass_path)
        )

        rendered_results.append({
            "title": edit.title,
            "duration": f"{cut_duration:.1f}s",
            "score": int(cand.overall_viral_score),
            "mp4_filename": edit.output_mp4_filename,
            "xml_filename": edit.output_xml_filename,
            "mp4_url": f"/api/download?type=mp4&filename={edit.output_mp4_filename}",
            "xml_url": f"/api/download?type=xml&filename={edit.output_xml_filename}"
        })

    print(f"[Stage 4] Concluído! {len(rendered_results)} vídeos 9:16 e XMLs renderizados.")
    return rendered_results
