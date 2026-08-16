from artifact_schemas import FrameTrackingData, TrackingArtifact
from subject_tracking import VirtualCamera


def test_virtual_camera_falls_back_to_center_when_no_subject_detected():
    tracking = TrackingArtifact(
        candidate_id="cand_01",
        fps=30.0,
        total_frames=3,
        frames=[
            FrameTrackingData(frame_index=i, timestamp_sec=i / 30.0, detected_subjects=[], primary_subject_center_x=None)
            for i in range(3)
        ],
    )

    keyframes = VirtualCamera(smoothing_window=1).compute_camera_keyframes(tracking, frame_width=1920, frame_height=1080)

    crop_w = int(1080 * 9.0 / 16.0)
    for kf in keyframes:
        assert kf.crop_width == crop_w
        assert abs(kf.crop_center_x - (1920 / 2.0)) < 1.0  # int() do crop_x pode arredondar até meio pixel


def test_virtual_camera_follows_detected_subject():
    tracking = TrackingArtifact(
        candidate_id="cand_01",
        fps=30.0,
        total_frames=1,
        frames=[FrameTrackingData(frame_index=0, timestamp_sec=0.0, detected_subjects=[], primary_subject_center_x=100.0)],
    )

    keyframes = VirtualCamera(smoothing_window=1).compute_camera_keyframes(tracking, frame_width=1920, frame_height=1080)

    assert len(keyframes) == 1
    # Sujeito perto da borda esquerda -> crop encostado em x=0.
    crop_w = int(1080 * 9.0 / 16.0)
    assert keyframes[0].crop_center_x == crop_w / 2.0
