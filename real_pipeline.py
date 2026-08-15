import os
import sys
import json
from pathlib import Path
from typing import List, Dict, Any

from schemas import JobStatusEnum
from stage1_transcribe import run_stage1_transcribe
from stage2_select import run_stage2_select_candidates
from stage3_track import run_stage3_track_and_reframe
from stage4_render import run_stage4_render_edits

def run_real_ai_pipeline(video_path_str: str, target_cuts: int, progress_callback) -> List[Dict[str, Any]]:
    """
    Orquestrador Genérico da Pipeline em 4 Estágios:
    Stage 1: Indexação rápida e transcrição word-by-word (transcript.json)
    Stage 2: Entendimento semântico e seleção de candidatos (ranked_candidates.json)
    Stage 3: Visão computacional e Câmera Virtual nos candidatos (tracking.json & edits.json)
    Stage 4: Composição visual, renderização GPU NVENC e exportação XML (renders/)
    """
    vpath = Path(video_path_str)
    
    progress_callback(JobStatusEnum.QUEUED, 5.0)
    progress_callback(JobStatusEnum.TRANSCRIBING, 25.0)

    if not vpath.exists():
        print(f"[!] Arquivo {video_path_str} não encontrado localmente.")
        progress_callback(JobStatusEnum.TRACKING, 55.0)
        progress_callback(JobStatusEnum.RENDERING, 85.0)
        progress_callback(JobStatusEnum.COMPLETED, 100.0)
        return []

    output_dir = Path(r"c:\Users\Josiel\Videos\Vídeos\cortes_opusclip_final")
    artifacts_dir = output_dir / "artifacts" / vpath.stem
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # --- STAGE 1: Fast Audio Indexing ---
    transcript_artifact = run_stage1_transcribe(vpath, artifacts_dir)

    # --- STAGE 2: Content Understanding & Ranking ---
    progress_callback(JobStatusEnum.TRANSCRIBING, 40.0)
    candidate_pool = run_stage2_select_candidates(transcript_artifact, target_cuts, artifacts_dir)

    # --- STAGE 3: Computer Vision & Virtual Camera ---
    progress_callback(JobStatusEnum.TRACKING, 65.0)
    edits = run_stage3_track_and_reframe(candidate_pool, vpath, artifacts_dir)

    # --- STAGE 4: Composition & GPU Rendering ---
    progress_callback(JobStatusEnum.RENDERING, 85.0)
    rendered_cuts = run_stage4_render_edits(candidate_pool, edits, vpath, output_dir)

    progress_callback(JobStatusEnum.COMPLETED, 100.0)
    return rendered_cuts
