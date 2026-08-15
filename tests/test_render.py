from engine.render import _camera_x_expression
from engine.vision import CameraPoint


def test_camera_expression_has_no_negative_crop_bound_for_edge_subjects():
    expression = _camera_x_expression(
        [CameraPoint(0.0, 0.0, 540.0, 1.0), CameraPoint(2.0, 1920.0, 540.0, 1.0)],
        10.0,
        "ih*9/16",
    )
    assert "clip(" in expression
    assert "max(0" in expression
    assert "1920.0" in expression


def test_camera_expression_interpolates_between_keyframes():
    expression = _camera_x_expression(
        [CameraPoint(10.0, 500.0, 500.0, 1.0), CameraPoint(12.0, 900.0, 500.0, 1.0)],
        10.0,
        "ih*9/16",
    )
    assert "if(lt(t\\,2.000)" in expression
    assert "500.000" in expression
    assert "900.000" in expression
