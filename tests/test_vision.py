import numpy as np

from engine.vision import CameraPoint, NearestSubjectTracker, Subject, build_virtual_camera, choose_primary_subject


def test_tracker_preserves_identity_for_nearby_subject():
    tracker = NearestSubjectTracker(max_distance=100)
    first = tracker.update([Subject(0, 0, 0.9, 100, 100, 300, 500)])
    second = tracker.update([Subject(0, 0, 0.9, 110, 105, 310, 505)])
    assert first[0].track_id == second[0].track_id


def test_primary_subject_prefers_large_confident_subject():
    subjects = [
        Subject(1, 0, 0.55, 20, 20, 100, 180),
        Subject(2, 0, 0.95, 300, 100, 900, 1000),
    ]
    assert choose_primary_subject(subjects, 1920, 1080).track_id == 2


def test_virtual_camera_stays_inside_horizontal_bounds():
    points = [CameraPoint(0.0, 0.0, 500, 1.0), CameraPoint(1.0, 1920, 500, 1.0)]
    result = build_virtual_camera(points, 1920, 1080)
    crop_width = 1080 * 9 / 16
    assert all(crop_width / 2 <= p.center_x <= 1920 - crop_width / 2 for p in result)
