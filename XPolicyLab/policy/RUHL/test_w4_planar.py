"""Metric tabletop fixtures for the planar controller."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from . import planar


def _rotation(angle):
    return np.stack([planar.direction(angle), planar.direction(angle + np.pi / 2)])


@pytest.mark.parametrize("degrees", [-24, 0, 21])
def test_diagonal_cuffs_and_hem(degrees):
    y, x = np.mgrid[-150:151, -295:296] * 0.001
    body = abs(x) < 0.093
    u, v = abs(x) - 0.26, y - 0.015
    sleeves = (u - 0.62 * v <= 0) & (abs(v + 0.62 * u) < 0.030)
    local = np.stack([x, y], axis=-1)[body | sleeves]
    rotation = _rotation(np.deg2rad(degrees))
    points = local @ rotation
    cuffs, targets, hem, shoulders = planar.garment(None, points)
    assert np.allclose(cuffs @ rotation.T, [[-0.25, 0.02], [0.25, 0.02]], atol=0.012)
    assert np.all(np.sign(targets @ rotation[0]) == [1, -1])
    picks, drops = planar._hem_fold(points, rotation[0], hem, shoulders)
    assert np.allclose(picks @ rotation[1], -0.123, atol=0.003)
    assert np.allclose(drops @ rotation[1], 0.15, atol=0.003)


def _arm(monkeypatch):
    monkeypatch.setattr(
        planar, "down", lambda c, side, xy, z, jaw, prev: np.r_[xy, z, jaw]
    )
    return SimpleNamespace(camera=None, joints=lambda side: np.zeros(4))


@pytest.mark.parametrize("angle", [0, 1.2, -2.8])
def test_short_stroke_limits_contact_speed(monkeypatch, angle):
    # Just outside the settling region, a two-frame stroke can send the
    # block across the entire pad.
    obj = np.zeros(2), angle, None
    goal = 0.029 * planar.direction(angle), angle
    start, end, jaw = planar.push_segment(obj, goal)
    path = planar._push_path(_arm(monkeypatch), "left", start, end, jaw, 0)
    previous = None
    for step in path:
        xy = step.goals["left"][0][:2]
        if step.label == "push":
            assert np.linalg.norm(xy - previous) <= step.minimum * 0.003 + 1e-8
        previous = xy
    assert np.dot(end - start, goal[0]) > 0


def test_no_push_when_aligned():
    obj = np.array([0.18, -0.1]), 2 * np.pi - 0.01, None
    assert planar.push_segment(obj, (obj[0], 0.0)) is None


def test_retry_uses_new_cuffs_in_shifted_torso_frame():
    axis = planar.direction(0.4)
    center = np.zeros(2)
    current = np.outer([-0.27, 0.23], axis)
    order = planar._sleeve_order(current, center, axis)
    assert [next(order), next(order)] == [0, 1]
    center[:] = -0.03 * axis
    current[:] = center + np.outer([-0.15, 0.19], axis)
    assert list(order) == [1, 0]


def test_alternate_wrist_preserves_arc_and_approach(monkeypatch):
    arm = _arm(monkeypatch)
    obj = np.array([-0.35, -0.08]), -0.52, None
    goal = obj[0].copy(), 0.92
    segment = planar.push_segment(obj, goal)
    turn = planar._turn(obj, goal)
    paths = [
        planar._push_path(arm, "left", *segment, turn, True, offset)
        for offset in (0, np.pi / 2)
    ]
    for first, second in zip(*paths, strict=True):
        diff = second.goals["left"][0] - first.goals["left"][0]
        np.testing.assert_allclose(diff, [0, 0, 0, np.pi / 2])


def test_axial_contact_error_does_not_change_side_tap(monkeypatch):
    points = 1.15 * planar._T
    obj = np.zeros(2), 0.0, points
    goal = np.array([0.017, 0.009]), 0.0
    fresh = (np.array([0.015, 0.0]), 0.0, points)
    radii = []

    def stroke(agent, pose, goal, stalled, radius, tint):
        radii.append(radius)
        if len(radii) == 1:
            return [], 0.0, np.array([0.012, 0.0])

    monkeypatch.setattr(planar, "_stroke", stroke)
    monkeypatch.setattr(planar, "t_object", lambda *args, **kwargs: fresh)
    monkeypatch.setattr(planar, "clear_view", lambda agent: None)
    monkeypatch.setattr(planar, "reset", lambda agent: None)
    agent = SimpleNamespace(camera=None, frames=0)
    list(planar._push_servo(agent, obj, goal, []))
    assert radii == pytest.approx([0.011 + 0.035 * 0.15, 0.011 + 0.009 * 0.15])


def test_tinted_pad_on_grainy_surface():
    rng = np.random.default_rng(0)
    rgb = rng.integers(80, 210, (100, 160, 3), dtype=np.uint8)
    pad = np.zeros(rgb.shape[:2], np.uint8)
    cv2.fillPoly(pad, [np.int32(planar._T * 1000 + [50, 50])], 1)
    rgb[pad > 0] = [65, 159, 116]
    # A smooth, similarly colored patch in the known background.
    rgb[20:80, 110:150] = [60, 157, 104]
    foreground = np.indices(pad.shape)[1] < 100
    camera = SimpleNamespace(rgb=rgb, robot_mask_head=lambda: np.zeros_like(pad))
    masks = planar._t_masks(camera, True, foreground)
    assert any(np.count_nonzero(mask != pad) < 40 for mask in masks)


@pytest.fixture
def overhead(monkeypatch):
    # Orthographic camera at one pixel per millimetre, looking down.
    rgb = np.full((600, 940, 3), [137, 94, 71], np.uint8)
    camera = SimpleNamespace(
        rgb=rgb,
        robot_mask_head=lambda: np.zeros(rgb.shape[:2], np.uint8),
        xy=lambda uv, z: (uv - [470, 250]) * [0.001, -0.001],
    )
    rows, cols = np.indices(rgb.shape[:2])

    def box(c, width, near, far):
        x, y = (cols - 470) / 1000, (250 - rows) / 1000
        return (abs(x) < width) & (y >= near) & (y <= far)

    monkeypatch.setattr(planar, "_box", box)
    return camera


def test_printed_shirt_on_textured_table(overhead):
    rgb = overhead.rgb
    y, x = np.indices(rgb.shape[:2])
    grain = np.random.default_rng(123).integers(-38, 39, x.shape)
    rgb[:] = np.array([204, 141, 180]) + grain[..., None]
    shirt = ((abs(x - 470) < 100) & (y >= 205) & (y < 520)) | (
        (abs(x - 470) < 255) & (y >= 205) & (y < 270)
    )
    rgb[shirt] = [165, 102, 140]
    rgb[shirt & ((x % 6 == 0) | (y % 6 == 0))] = [235, 172, 210]
    rgb[145:205, 460:520] = [69, 21, 39]
    points = planar._fabric_region(overhead)
    cuffs, _, hem, shoulders = planar.garment(overhead, points)
    assert np.allclose(cuffs[:, 0], [-0.24, 0.24], atol=0.01)
    assert np.allclose(hem[:, 1], -0.257, atol=0.01)
    assert np.allclose(shoulders[:, 1], 0.045, atol=0.01)


def test_pale_sleeve_excludes_connected_shadow(monkeypatch, overhead):
    rgb = overhead.rgb
    rgb[205:488, 370:570] = [227, 182, 152]
    rgb[205:275, 210:730] = [224, 179, 149]
    rgb[247:310, 730:770] = [74, 45, 29]
    dev = abs(rgb[..., 0].astype(float) - 137) * 0.5
    monkeypatch.setattr(
        planar,
        "_table",
        lambda c, cloth: (planar._box(c, 0.45, -0.335, 0.235), dev, 10),
    )
    points = planar._cloth_points(overhead)
    assert 0.255 < points[:, 0].max() < 0.265
