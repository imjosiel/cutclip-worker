"""Stage 3 — Detecção visual (YOLOv8) + Câmera Virtual para reenquadrar em 9:16.

Antes, essa lógica existia duplicada: `stage3_track.py` calculava
`camera_keyframes` mas o Stage 4 ignorava esse resultado e rodava a própria
detecção do zero dentro de `dynamic_body_tracker.py`. Aqui só existe uma
implementação — o Stage 4 consome os keyframes calculados aqui.

Quando nenhuma pessoa é detectada no quadro (ex: captura de tela de um jogo,
sem webcam), a câmera cai automaticamente para o centro do frame — não há
tratamento especial de "modo jogo": o generalismo vem de nunca assumir que
existe um sujeito específico pra seguir.
"""
import json
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

import config
from artifact_schemas import (
    CameraKeyframe,
    CandidatePoolArtifact,
    EditCompositionArtifact,
    FrameTrackingData,
    SubjectBoundingBox,
    TrackingArtifact,
)

MIN_SUBJECT_AREA_PX = 15000.0
SAMPLE_STRIDE_FRAMES = 2
SMOOTHING_WINDOW = 15


class YOLOv8PersonDetector:
    def __init__(self, model_path: str = config.YOLO_MODEL_PATH):
        from ultralytics import YOLO
        self.model = YOLO(model_path)

    def detect_frame(self, frame: np.ndarray) -> List[SubjectBoundingBox]:
        results = self.model(frame, classes=[0], verbose=False)[0]
        subjects = []
        for box in results.boxes:
            xy = box.xyxy[0].cpu().numpy()
            area = float((xy[2] - xy[0]) * (xy[3] - xy[1]))
            if area < MIN_SUBJECT_AREA_PX:
                continue
            subjects.append(SubjectBoundingBox(
                class_id=0,
                confidence=float(box.conf[0]),
                bbox=[float(v) for v in xy],
                center_x=float((xy[0] + xy[2]) / 2.0),
                center_y=float((xy[1] + xy[3]) / 2.0),
            ))
        return subjects


class VirtualCamera:
    """Calcula a trajetória de recorte 9:16, suavizada por média móvel."""

    def __init__(self, target_aspect_ratio: float = 9.0 / 16.0, smoothing_window: int = SMOOTHING_WINDOW):
        self.aspect_ratio = target_aspect_ratio
        self.smoothing_window = smoothing_window

    def compute_camera_keyframes(self, tracking: TrackingArtifact, frame_width: int, frame_height: int) -> List[CameraKeyframe]:
        default_cx = frame_width / 2.0
        raw_centers_x = [
            f.primary_subject_center_x if f.primary_subject_center_x is not None else default_cx
            for f in tracking.frames
        ]

        if not raw_centers_x:
            return []

        window = min(self.smoothing_window, len(raw_centers_x))
        if window >= 2:
            kernel = np.ones(window) / window
            smoothed_x = np.convolve(raw_centers_x, kernel, mode="same")
        else:
            smoothed_x = np.array(raw_centers_x)

        crop_h = frame_height
        crop_w = int(crop_h * self.aspect_ratio)
        max_x = max(0, frame_width - crop_w)

        keyframes = []
        for i, f in enumerate(tracking.frames):
            cx = float(smoothed_x[i])
            left_x = max(0, min(int(cx - crop_w / 2.0), max_x))
            keyframes.append(CameraKeyframe(
                timestamp_sec=f.timestamp_sec,
                crop_center_x=left_x + crop_w / 2.0,
                crop_center_y=frame_height / 2.0,
                crop_width=float(crop_w),
                crop_height=float(crop_h),
            ))
        return keyframes


def run_stage3_track_and_reframe(
    candidate_pool: CandidatePoolArtifact,
    video_path: Path,
    artifacts_dir: Path,
) -> List[EditCompositionArtifact]:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    edits_list: List[EditCompositionArtifact] = []

    detector: Optional[YOLOv8PersonDetector] = None
    try:
        detector = YOLOv8PersonDetector()
        print("[Stage 3] Detector YOLOv8 inicializado com sucesso.")
    except Exception as e:
        print(f"[!] Erro ao inicializar YOLOv8 ({e}). Usando enquadramento central como fallback.")

    cap = cv2.VideoCapture(str(video_path))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()

    camera = VirtualCamera()

    for cand in candidate_pool.candidates:
        cand_id = cand.candidate_id
        tracking_json_path = artifacts_dir / f"tracking_{cand_id}.json"
        edits_json_path = artifacts_dir / f"edit_{cand_id}.json"

        if tracking_json_path.exists() and edits_json_path.exists():
            print(f"[Stage 3] Artefatos {cand_id} encontrados em cache. Recarregando...")
            with open(edits_json_path, "r", encoding="utf-8") as f:
                edits_list.append(EditCompositionArtifact(**json.load(f)))
            continue

        print(f"[Stage 3] Processando visão computacional para {cand_id} ({cand.start_sec:.1f}s a {cand.end_sec:.1f}s)...")

        cap = cv2.VideoCapture(str(video_path))
        start_frame = int(cand.start_sec * fps)
        end_frame = int(cand.end_sec * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        frame_index = start_frame
        frames_tracking: List[FrameTrackingData] = []

        while cap.isOpened() and frame_index < end_frame:
            ret, frame = cap.read()
            if not ret:
                break

            if (frame_index - start_frame) % SAMPLE_STRIDE_FRAMES == 0:
                detected_subjects = detector.detect_frame(frame) if detector else []
                primary_cx = detected_subjects[0].center_x if detected_subjects else None
                frames_tracking.append(FrameTrackingData(
                    frame_index=frame_index,
                    timestamp_sec=frame_index / fps,
                    detected_subjects=detected_subjects,
                    primary_subject_center_x=primary_cx,
                ))

            frame_index += 1

        cap.release()

        tracking_artifact = TrackingArtifact(
            candidate_id=cand_id,
            fps=fps,
            total_frames=len(frames_tracking),
            frames=frames_tracking,
        )
        with open(tracking_json_path, "w", encoding="utf-8") as f:
            f.write(tracking_artifact.model_dump_json(indent=2))

        camera_keyframes = camera.compute_camera_keyframes(tracking_artifact, frame_width, frame_height)

        edit_artifact = EditCompositionArtifact(
            candidate_id=cand_id,
            title=cand.title,
            subtitle_style={
                "font": "Arial Black",
                "highlight_color": "#00FF00",
                "vertical_position": 1620,
            },
            camera_keyframes=camera_keyframes,
            fps=fps,
            output_mp4_filename=f"Corte_{cand_id}_{video_path.stem}.mp4",
            output_xml_filename=f"Corte_{cand_id}_{video_path.stem}.xml",
        )
        with open(edits_json_path, "w", encoding="utf-8") as f:
            f.write(edit_artifact.model_dump_json(indent=2))

        edits_list.append(edit_artifact)

    print(f"[Stage 3] Concluído! {len(edits_list)} trajetórias de câmera calculadas.")
    return edits_list
