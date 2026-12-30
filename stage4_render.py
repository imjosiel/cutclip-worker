"""Stage 4 — Orquestra legenda, cartão de título, renderização FFmpeg e
exportação de timeline pra cada corte selecionado."""
from pathlib import Path
from typing import Any, Dict, List

from artifact_schemas import CandidatePoolArtifact, EditCompositionArtifact, cut_metadata
from captions import generate_karaoke_ass
from export_nle_xml import export_fcpxml_sequence
from ffmpeg_render import render_vertical_clip
from title_card import generate_title_card_png


def run_stage4_render_edits(
    candidate_pool: CandidatePoolArtifact,
    edits: List[EditCompositionArtifact],
    video_path: Path,
    output_dir: Path,
) -> List[Dict[str, Any]]:
    clips_dir = output_dir / "01_clips_verticais"
    xml_dir = output_dir / "02_xml_premiere_davinci"
    captions_dir = output_dir / "03_legendas_ass"

    for d in [clips_dir, xml_dir, captions_dir]:
        d.mkdir(parents=True, exist_ok=True)

    rendered_results = []
    candidates_map = {c.candidate_id: c for c in candidate_pool.candidates}

    for edit in edits:
        cand = candidates_map.get(edit.candidate_id)
        if not cand:
            continue

        # Deriva do nome de arquivo já resolvido no Stage 3 (que já carrega o
        # sufixo de predefinição de duração) em vez de recalcular aqui --
        # duas fontes pro mesmo nome era exatamente o tipo de coisa que
        # colidia silenciosamente entre predefinições diferentes.
        clip_name = Path(edit.output_mp4_filename).stem
        print(f"[Stage 4] Renderizando {clip_name} ({cand.duration_sec:.1f}s)...")

        ass_path = captions_dir / f"{clip_name}.ass"
        generate_karaoke_ass(cand.words, cand.start_sec, ass_path)

        title_png_path = captions_dir / f"{clip_name}.title.png"
        generate_title_card_png(edit.title, title_png_path)

        out_mp4 = clips_dir / edit.output_mp4_filename
        render_vertical_clip(
            video_path=video_path,
            start_sec=cand.start_sec,
            duration_sec=cand.duration_sec,
            title_png_path=title_png_path,
            ass_path=ass_path,
            camera_keyframes=edit.camera_keyframes,
            output_path=out_mp4,
        )

        out_xml = xml_dir / edit.output_xml_filename
        export_fcpxml_sequence(
            source_video_path=str(video_path),
            start_time_sec=cand.start_sec,
            end_time_sec=cand.end_sec,
            clip_name=clip_name,
            xml_output_path=out_xml,
            srt_subtitle_path=str(ass_path),
        )

        rendered_results.append({
            "title": edit.title,
            "duration_sec": cand.duration_sec,
            "score": round(cand.quality_score * 100),
            "mp4_filename": edit.output_mp4_filename,
            "xml_filename": edit.output_xml_filename,
            **cut_metadata(cand),
        })

    print(f"[Stage 4] Concluído! {len(rendered_results)} cortes renderizados.")
    return rendered_results
