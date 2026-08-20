from artifact_schemas import FrameTrackingData, SubjectBoundingBox, TrackingArtifact
from subject_tracking import VirtualCamera


def _subject(center_x: float, area_side: float = 200.0) -> SubjectBoundingBox:
    half = area_side / 2.0
    return SubjectBoundingBox(
        confidence=0.9,
        bbox=[center_x - half, 0.0, center_x + half, area_side],
        center_x=center_x,
        center_y=area_side / 2.0,
    )


def test_virtual_camera_falls_back_to_center_when_no_subject_detected():
    tracking = TrackingArtifact(
        candidate_id="cand_01",
        fps=30.0,
        total_frames=3,
        frames=[
            FrameTrackingData(frame_index=i, timestamp_sec=i / 30.0, detected_subjects=[])
            for i in range(3)
        ],
    )

    keyframes = VirtualCamera().compute_camera_keyframes(tracking, frame_width=1920, frame_height=1080)

    crop_w = int(1080 * 9.0 / 16.0)
    for kf in keyframes:
        assert kf.crop_width == crop_w
        assert abs(kf.crop_center_x - (1920 / 2.0)) < 1.0  # int() do crop_x pode arredondar até meio pixel


def test_virtual_camera_follows_detected_subject():
    tracking = TrackingArtifact(
        candidate_id="cand_01",
        fps=30.0,
        total_frames=1,
        frames=[FrameTrackingData(frame_index=0, timestamp_sec=0.0, detected_subjects=[_subject(100.0)])],
    )

    keyframes = VirtualCamera().compute_camera_keyframes(tracking, frame_width=1920, frame_height=1080)

    assert len(keyframes) == 1
    # Sujeito perto da borda esquerda -> crop encostado em x=0.
    crop_w = int(1080 * 9.0 / 16.0)
    assert keyframes[0].crop_center_x == crop_w / 2.0


def test_virtual_camera_locks_onto_subject_from_the_first_frame():
    """Pré-carrega a posição inicial a partir da primeira detecção -- a câmera
    já nasce em cima do sujeito, sem o "procurar" que um rastreador puramente
    reativo teria nos primeiros frames."""
    tracking = TrackingArtifact(
        candidate_id="cand_01",
        fps=30.0,
        total_frames=1,
        frames=[FrameTrackingData(frame_index=0, timestamp_sec=0.0, detected_subjects=[_subject(1500.0)])],
    )

    keyframes = VirtualCamera().compute_camera_keyframes(tracking, frame_width=1920, frame_height=1080)

    # Já trava em cima do sujeito no primeiro frame -- não parte do centro do
    # frame indo em direção a ele aos poucos.
    assert abs(keyframes[0].crop_center_x - 1500.0) < 1.0


def test_virtual_camera_prefers_subject_closest_to_current_track_over_first_listed():
    """YOLO pode listar uma pessoa da plateia antes do pregador -- a câmera
    tem que travar em quem está mais perto da posição já rastreada (ponderado
    por área), não em quem aparece primeiro na lista de detecções."""
    tracking = TrackingArtifact(
        candidate_id="cand_01",
        fps=30.0,
        total_frames=2,
        frames=[
            FrameTrackingData(frame_index=0, timestamp_sec=0.0, detected_subjects=[_subject(960.0)]),
            FrameTrackingData(
                frame_index=1,
                timestamp_sec=1 / 30.0,
                # Sujeito distante listado primeiro (plateia), pregador (perto
                # da posição já travada) listado depois.
                detected_subjects=[_subject(50.0, area_side=180.0), _subject(970.0, area_side=200.0)],
            ),
        ],
    )

    keyframes = VirtualCamera().compute_camera_keyframes(tracking, frame_width=1920, frame_height=1080)

    # A trajetória segue perto de 960-970, nunca pula pra perto de 50.
    for kf in keyframes:
        assert kf.crop_center_x > 700


def test_virtual_camera_holds_last_position_instead_of_jumping_to_center_on_missed_detection():
    tracking = TrackingArtifact(
        candidate_id="cand_01",
        fps=30.0,
        total_frames=3,
        frames=[
            FrameTrackingData(frame_index=0, timestamp_sec=0.0, detected_subjects=[_subject(1500.0)]),
            FrameTrackingData(frame_index=1, timestamp_sec=1 / 30.0, detected_subjects=[]),
            FrameTrackingData(frame_index=2, timestamp_sec=2 / 30.0, detected_subjects=[]),
        ],
    )

    keyframes = VirtualCamera().compute_camera_keyframes(tracking, frame_width=1920, frame_height=1080)

    center_x = 1920 / 2.0
    # Perdeu a detecção, mas continua perto de onde travou -- nunca volta pro
    # centro do frame de um salto só.
    for kf in keyframes[1:]:
        assert abs(kf.crop_center_x - center_x) > 200
