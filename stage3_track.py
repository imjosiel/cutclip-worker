import os
import json
import cv2
import numpy as np
from pathlib import Path
from typing import List, Optional
from artifact_schemas import (
    CandidatePoolArtifact,
    ContentCandidate,
    TrackingArtifact,
    FrameTrackingData,
    SubjectBoundingBox,
    EditCompositionArtifact,
    CameraKeyframe
)

# --- ABSTRAÇÃO DO DETECTOR DE SUJEITO / PESSOA ---
class SubjectDetector:
    """Interface genérica abstrata para detecção visual de sujeitos no quadro."""
    def detect_frame(self, frame: np.ndarray) -> List[SubjectBoundingBox]:
        raise NotImplementedError

class YOLOv8PersonDetector(SubjectDetector):
    """Implementação concreta de SubjectDetector utilizando YOLOv8 da ultralytics."""
    def __init__(self, model_name: str = "yolov8n.pt"):
        from ultralytics import YOLO
        self.model = YOLO(model_name)

    def detect_frame(self, frame: np.ndarray) -> List[SubjectBoundingBox]:
        results = self.model(frame, verbose=False)[0]
        subjects = []
        for box in results.boxes:
            cls_id = int(box.cls[0])
            if cls_id == 0:  # 0 = person em COCO dataset
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0])
                cx = float((x1 + x2) / 2.0)
                cy = float((y1 + y2) / 2.0)
                subjects.append(SubjectBoundingBox(
                    class_id=0,
                    confidence=conf,
                    bbox=[float(x1), float(y1), float(x2), float(y2)],
                    center_x=cx,
                    center_y=cy
                ))
        return subjects


# --- ABSTRAÇÃO DA CÂMERA VIRTUAL & REFRAMING ---
class VirtualCamera:
    """
    Câmera Virtual para Composição 9:16 (1080x1920).
    Calcula a posição desejada dos sujeitos e aplica o Gimbal Filter (suavização de trajetória).
    """
    def __init__(self, target_aspect_ratio: float = 9.0 / 16.0, smoothing_window: int = 15):
        self.aspect_ratio = target_aspect_ratio
        self.smoothing_window = smoothing_window

    def compute_camera_keyframes(
        self,
        tracking: TrackingArtifact,
        frame_width: int,
        frame_height: int
    ) -> List[CameraKeyframe]:
        raw_centers_x = []
        default_cx = frame_width / 2.0

        for f in tracking.frames:
            if f.primary_subject_center_x is not None:
                raw_centers_x.append(f.primary_subject_center_x)
            else:
                raw_centers_x.append(default_cx)

        # Suavização de trajetória via Média Móvel (Gimbal Filter)
        kernel = np.ones(self.smoothing_window) / self.smoothing_window
        smoothed_x = np.convolve(raw_centers_x, kernel, mode='same')

        # Cálculo da largura e altura de corte 9:16
        crop_h = frame_height
        crop_w = int(crop_h * self.aspect_ratio)
        max_x = frame_width - crop_w

        keyframes = []
        for i, f in enumerate(tracking.frames):
            cx = float(smoothed_x[i])
            left_x = max(0, min(int(cx - crop_w / 2.0), max_x))
            final_cx = left_x + crop_w / 2.0

            keyframes.append(CameraKeyframe(
                timestamp_sec=f.timestamp_sec,
                crop_center_x=final_cx,
                crop_center_y=frame_height / 2.0,
                crop_width=float(crop_w),
                crop_height=float(crop_h),
                zoom_factor=1.0
            ))

        return keyframes


def run_stage3_track_and_reframe(
    candidate_pool: CandidatePoolArtifact,
    video_path: Path,
    artifacts_dir: Path
) -> List[EditCompositionArtifact]:
    """
    Stage 3 — Computer Vision & Reframing:
    Executa a detecção de pessoas (YOLOv8) e calcula a trajetória da Câmera Virtual
    APENAS nos candidatos selecionados no Stage 2.
    """
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    edits_list: List[EditCompositionArtifact] = []

    detector: Optional[SubjectDetector] = None
    try:
        detector = YOLOv8PersonDetector("yolov8n.pt")
        print("[Stage 3] Detector YOLOv8 inicializado com sucesso.")
    except Exception as e:
        print(f"[!] Erro ao inicializar YOLOv8: {e}. Usando enquadramento central como fallback.")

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

        # Se os artefatos de tracking e edit já existem em cache, recarrega
        if tracking_json_path.exists() and edits_json_path.exists():
            print(f"[Stage 3] Artefatos {cand_id} encontrados em cache. Recarregando...")
            with open(edits_json_path, "r", encoding="utf-8") as f:
                edits_list.append(EditCompositionArtifact(**json.load(f)))
            continue

        print(f"[Stage 3] Processando visão computacional para {cand_id} ({cand.start_sec:.1f}s a {cand.end_sec:.1f}s)...")

        # Inspeciona frames do candidato
        cap = cv2.VideoCapture(str(video_path))
        start_frame = int(cand.start_sec * fps)
        end_frame = int(cand.end_sec * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        frame_index = start_frame
        frames_tracking: List[FrameTrackingData] = []

        # Amostragem de frames (a cada 2 frames para alta velocidade)
        step_frames = 2
        while cap.isOpened() and frame_index < end_frame:
            ret, frame = cap.read()
            if not ret:
                break

            if (frame_index - start_frame) % step_frames == 0:
                t_sec = frame_index / fps
                detected_subjects = detector.detect_frame(frame) if detector else []
                
                primary_cx = None
                if detected_subjects:
                    # Seleciona a pessoa com maior confiança/tamanho
                    primary_cx = detected_subjects[0].center_x

                frames_tracking.append(FrameTrackingData(
                    frame_index=frame_index,
                    timestamp_sec=t_sec,
                    detected_subjects=detected_subjects,
                    primary_subject_center_x=primary_cx
                ))

            frame_index += 1

        cap.release()

        tracking_artifact = TrackingArtifact(
            candidate_id=cand_id,
            fps=fps,
            total_frames=len(frames_tracking),
            frames=frames_tracking
        )

        # Salva tracking.json
        with open(tracking_json_path, "w", encoding="utf-8") as f:
            f.write(tracking_artifact.model_dump_json(indent=2))

        # Calcula trajetória da Câmera Virtual
        camera_keyframes = camera.compute_camera_keyframes(tracking_artifact, frame_width, frame_height)

        output_mp4_name = f"Corte_{cand_id}_{video_path.stem}_OpusClipStyle.mp4"
        output_xml_name = f"Corte_{cand_id}_{video_path.stem}_Timeline.xml"

        edit_artifact = EditCompositionArtifact(
            candidate_id=cand_id,
            title=cand.title,
            subtitle_style={
                "font": "Arial Black",
                "highlight_color": "#00FF00",
                "vertical_position": 1620
            },
            camera_keyframes=camera_keyframes,
            output_mp4_filename=output_mp4_name,
            output_xml_filename=output_xml_name
        )

        # Salva edits.json
        with open(edits_json_path, "w", encoding="utf-8") as f:
            f.write(edit_artifact.model_dump_json(indent=2))

        edits_list.append(edit_artifact)

    print(f"[Stage 3] Concluído! {len(edits_list)} trajetórias de câmera calculadas.")
    return edits_list
