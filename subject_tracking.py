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
from scipy.signal import savgol_filter

import config
from clip_naming import build_clip_basename, unique_basename
from artifact_schemas import (
    CameraKeyframe,
    CandidatePoolArtifact,
    EditCompositionArtifact,
    FrameTrackingData,
    SubjectBoundingBox,
    TrackingArtifact,
)
from schemas import ClipDurationPreset

MIN_SUBJECT_AREA_PX = 15000.0
SAMPLE_STRIDE_FRAMES = 2
# Ganho da atualização responsiva por frame amostrado (fração da distância até
# o sujeito detectado percorrida a cada atualização) e taxa de decaimento da
# retenção quando a detecção falha por um instante. Mais baixo = câmera reage
# mais devagar a cada nova detecção, o que já filtra parte do jitter do
# próprio YOLO (a bounding box balança um pouco frame a frame mesmo pra uma
# pessoa parada) antes desse ruído virar entrada do filtro Savitzky-Golay.
TRACK_RESPONSIVENESS = 0.10
HOLD_DECAY = 0.85
# Abaixo desse tanto de pixels, a diferença entre a detecção nova e a posição
# já travada é só a bounding box do YOLO balançando (mesmo um sujeito parado
# oscila alguns pixels frame a frame) -- ignora, não conta como movimento.
DEADBAND_PX = 12.0
# Duração-alvo (em segundos) da janela do filtro Savitzky-Golay -- suaviza a
# trajetória já rastreada como um estabilizador de gimbal, em vez da simples
# média móvel anterior que deixava a câmera tremer entre sujeitos detectados.
# Janela maior = mais suave, ao custo de reagir mais devagar a um corte de
# cena ou o sujeito se mover rápido de verdade.
SMOOTHING_WINDOW_SEC = 4.5
SMOOTHING_POLYORDER = 2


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
    """Calcula a trajetória de recorte 9:16.

    Duas etapas, como uma cabeça de gimbal de cinema: (1) um rastreador
    responsivo por frame que trava no sujeito mais próximo da posição atual
    (não "o primeiro que o YOLO listar" -- isso é o que fazia a câmera pular
    entre pessoas na plateia e tremer) e segura a última posição conhecida
    quando a detecção falha por um instante (em vez de saltar pro centro do
    frame); (2) um filtro Savitzky-Golay sobre a trajetória rastreada, que
    ajusta uma curva suave em vez da média móvel anterior.
    """

    def __init__(self, target_aspect_ratio: float = 9.0 / 16.0):
        self.aspect_ratio = target_aspect_ratio

    def _select_subject_cx(self, frame: FrameTrackingData, tracked_cx: float) -> Optional[float]:
        best_score, best_cx = -1.0, None
        for subj in frame.detected_subjects:
            x1, y1, x2, y2 = subj.bbox
            area = (x2 - x1) * (y2 - y1)
            dist = abs(subj.center_x - tracked_cx)
            score = area / (1.0 + dist * 0.8)
            if score > best_score:
                best_score, best_cx = score, subj.center_x
        return best_cx

    def _track_trajectory(self, tracking: TrackingArtifact, frame_width: int) -> np.ndarray:
        default_cx = frame_width / 2.0

        # Pré-carrega a posição inicial a partir do primeiro frame com detecção,
        # pra câmera já nascer em cima do sujeito em vez de "procurar" nos
        # primeiros segundos do corte.
        tracked_cx = default_cx
        for f in tracking.frames:
            if f.detected_subjects:
                tracked_cx = self._select_subject_cx(f, default_cx) or default_cx
                break
        last_known_cx = tracked_cx

        velocity_cx = 0.0
        trajectory = []
        for f in tracking.frames:
            detected_cx = self._select_subject_cx(f, tracked_cx) if f.detected_subjects else None
            if detected_cx is not None:
                diff = detected_cx - tracked_cx
                if abs(diff) < DEADBAND_PX:
                    velocity_cx = 0.0
                else:
                    velocity_cx = TRACK_RESPONSIVENESS * diff
                    tracked_cx += velocity_cx
                last_known_cx = tracked_cx
            else:
                # Sem detecção neste frame amostrado: segura a última posição
                # conhecida em vez de saltar pro centro do frame -- é esse
                # salto duro que fazia a câmera "se perder" quando o sujeito
                # saía de quadro por um instante.
                velocity_cx *= HOLD_DECAY
                if abs(velocity_cx) < 0.2:
                    velocity_cx = 0.0
                    tracked_cx = 0.90 * tracked_cx + 0.10 * last_known_cx
                else:
                    tracked_cx += velocity_cx
            trajectory.append(tracked_cx)

        return np.array(trajectory, dtype=float)

    def compute_camera_keyframes(self, tracking: TrackingArtifact, frame_width: int, frame_height: int) -> List[CameraKeyframe]:
        if not tracking.frames:
            return []

        raw_x = self._track_trajectory(tracking, frame_width)

        samples_per_sec = tracking.fps / SAMPLE_STRIDE_FRAMES if tracking.fps > 0 else 15.0
        window = int(round(samples_per_sec * SMOOTHING_WINDOW_SEC))
        if window % 2 == 0:
            window += 1
        if window > len(raw_x):
            window = len(raw_x) if len(raw_x) % 2 == 1 else len(raw_x) - 1

        if window > SMOOTHING_POLYORDER:
            smoothed_x = savgol_filter(raw_x, window_length=window, polyorder=SMOOTHING_POLYORDER)
        else:
            smoothed_x = raw_x

        # `sendcmd` do ffmpeg não interpola entre comandos -- ele trava numa
        # posição e pula pra próxima. Com uma trajetória calculada só a cada
        # SAMPLE_STRIDE_FRAMES (2 frames = 15 atualizações/s num vídeo a
        # 30fps) e o corte depois ampliado pra 1080px de largura, cada
        # degrau vira um pulo visível mesmo com a curva por baixo já suave.
        # Interpola pra frequência nativa do vídeo aqui, não no lado do
        # render -- assim o crop anda contínuo em vez de aos saltos.
        sample_ts = np.array([f.timestamp_sec for f in tracking.frames])
        if tracking.fps > 0 and len(sample_ts) > 1:
            dense_ts = np.arange(sample_ts[0], sample_ts[-1] + 1e-9, 1.0 / tracking.fps)
            dense_x = np.interp(dense_ts, sample_ts, smoothed_x)
        else:
            dense_ts, dense_x = sample_ts, smoothed_x

        crop_h = frame_height
        crop_w = int(crop_h * self.aspect_ratio)
        max_x = max(0, frame_width - crop_w)

        keyframes = []
        for t, cx in zip(dense_ts, dense_x):
            left_x = max(0, min(int(cx - crop_w / 2.0), max_x))
            keyframes.append(CameraKeyframe(
                timestamp_sec=float(t),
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
    duration_preset: ClipDurationPreset = ClipDurationPreset.MEDIUM,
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

    used_names: set[str] = set()

    for cand in candidate_pool.candidates:
        cand_id = cand.candidate_id
        score = max(0, min(100, round(cand.quality_score * 100)))
        clip_name = unique_basename(build_clip_basename(score, cand.title), used_names)
        tracking_json_path = artifacts_dir / f"tracking_{cand_id}.json"
        edits_json_path = artifacts_dir / f"edit_{cand_id}.json"

        if tracking_json_path.exists() and edits_json_path.exists():
            print(f"[Stage 3] Artefatos {cand_id} encontrados em cache. Recarregando...")
            with open(edits_json_path, "r", encoding="utf-8") as f:
                edit_cached = EditCompositionArtifact(**json.load(f))
            # O título pode ter sido editado pelo usuário DEPOIS que o cache
            # foi gravado: sempre reaplica nome/título atuais antes de renderizar.
            edit_cached.title = cand.title
            edit_cached.output_mp4_filename = f"{clip_name}.mp4"
            edit_cached.output_xml_filename = f"{clip_name}.xml"
            with open(edits_json_path, "w", encoding="utf-8") as f:
                f.write(edit_cached.model_dump_json(indent=2))
            edits_list.append(edit_cached)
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

        # Nome definido pelo produto: "{nota} - {título} - Rev. Fabrício".
        # O Stage 4 deriva todos os outros nomes (ASS, PNG, XML) deste aqui.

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
            output_mp4_filename=f"{clip_name}.mp4",
            output_xml_filename=f"{clip_name}.xml",
        )
        with open(edits_json_path, "w", encoding="utf-8") as f:
            f.write(edit_artifact.model_dump_json(indent=2))

        edits_list.append(edit_artifact)

    print(f"[Stage 3] Concluído! {len(edits_list)} trajetórias de câmera calculadas.")
    return edits_list
