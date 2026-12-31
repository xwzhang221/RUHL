"""Synthetic, camera-only checks for the hanging controller."""

import cv2
import numpy as np
import pytest

from . import mugs_sweep as m
from .test_r17_mugs_sweep import BLUE, HANG, WHITE, box, disc, scene, surface


def _overhead(xy, yaw, side):
    agent = scene(HANG)
    c = agent.camera
    mug = m.Item(np.array(xy), 0.078, 0.104, 0.072, yaw, np.array(WHITE), 1, None, 1)
    q = m._mug_view(c, side, mug, agent.joints(side))
    assert q is not None
    p, R = m.chain(q, c.robot[side])[-1]
    wrist = c.wrists[side]
    wrist.org = p + R @ m.WRIST_CAM_IN_EE
    # The camera's optical axis points inward by 30 degrees.
    v = np.sqrt(0.75)
    wrist.R = R @ np.array([[0, -0.5, v], [-1, 0, 0], [0, -v, -0.5]])
    wrist.P = wrist.K @ wrist.R.T
    wrist.inv = np.linalg.inv(wrist.P)
    return c, wrist, mug


@pytest.mark.parametrize(
    "xy,side",
    [((0.32, -0.18), "right"), ((-0.42, -0.03), "left"), ((0, -0.09), "right")],
)
def test_camera_centers_entire_handle(xy, side):
    c, wrist, obj = _overhead(xy, 0.0, side)
    np.testing.assert_allclose(
        wrist.project([*xy, c.z + obj.h]), wrist.K[:2, 2], atol=1
    )
    ring = np.c_[obj.xy + 0.078 * m.RADII, np.full(len(m.RADII), c.z + obj.h)]
    uv = wrist.project(ring)
    assert (uv > 0).all() and (uv < wrist.rgb.shape[1::-1]).all()


@pytest.mark.parametrize("yaw", [0.26, 1.35, 2.54, -2.9, -1.25])
def test_contrasting_handle_with_wrong_bearing(yaw):
    side = "left"
    c, wrist, obj = _overhead((-0.28, -0.14), yaw, side)
    for view in (c, wrist):
        surface(view, BLUE)
        box(
            view,
            obj.xy + 0.055 * m.direction(yaw),
            0.059,
            yaw,
            0.044,
            0.013,
            (210, 12, 8),
        )
        disc(view, obj.xy, obj.h, 0.039, WHITE)
        disc(view, obj.xy, obj.h, 0.034, (186, 182, 179))
    seed = m.replace(obj, xy=obj.xy + [0.006, -0.004], jaw=yaw + np.pi)
    estimate = m._overhead_mug(c, side, seed, c)
    np.testing.assert_allclose(estimate.xy, obj.xy, atol=0.004)
    assert np.cos(estimate.jaw - yaw) > 0.98


@pytest.mark.parametrize("offset", [(0, 5), (-10, 25), (6, -22)])
def test_loop_center_with_smaller_distractor(offset):
    # Metric image of a side-on handle, with the predicted centre at (80, 80).
    image = np.full((160, 160, 3), 195, np.uint8)
    center = np.array([80, 80]) + offset
    cv2.ellipse(image, center, (20, 26), -18, 0, 360, (140, 54, 30), -1)
    cv2.ellipse(image, center, (12, 18), -18, 0, 360, (195, 195, 195), -1)
    cv2.circle(image, (42, 60), 6, (20, 25, 50), -1)
    result = m._eye(image)
    assert result is not None
    np.testing.assert_allclose(result[1], offset, atol=1.5)


def test_no_correction_from_open_edges():
    image = np.full((160, 160, 3), 140, np.uint8)
    image[:, 78:82] = 210
    assert m._eye(image) is None


@pytest.mark.parametrize("side", ["left", "right"])
def test_opposite_wrist_sees_handle_side_on(side):
    c = scene(HANG).camera
    sign = 1 if side == "left" else -1
    axis = m.direction(0.13) * sign
    target = np.array([sign * 0.18, -0.155, c.z + 0.205])
    plan = m._loop_camera(c, side, target, axis)
    assert plan is not None
    _, q, _, _ = plan
    p, R = m.chain(q, c.robot[side])[-1]
    ray = R @ [np.sqrt(0.75), 0, -0.5]
    origin = p + R @ m.WRIST_CAM_IN_EE
    np.testing.assert_allclose(m.unit(target - origin), ray, atol=0.002)
    assert ray[:2] @ axis > 0.94
    assert np.linalg.norm(target - origin) > 0.20


@pytest.mark.parametrize(
    "span,low,high", [(0.069, 0.164, 0.302), (0.088, 0.178, 0.344)]
)
def test_fork_size_from_two_views(span, low, high):
    c = scene(HANG).camera
    center = np.array([0.035, 0.02])
    _, side, _, origin, camera = m._survey_pose(c, center)
    wrist = c.wrists[side]
    wrist.org, wrist.R = origin, camera
    wrist.P = wrist.K @ wrist.R.T
    axis = m.direction(0.23)
    for view, width in ((c, 4), (wrist, 9)):
        surface(view, BLUE)
        for height in (low, high):
            for sign in (-1, 1):
                shaft = [
                    [*center, c.z + height - 0.415 * span],
                    [*(center + sign * span * axis), c.z + height],
                ]
                p, q = np.rint(view.project(shaft)).astype(int)
                cv2.line(view.rgb, p, q, WHITE, width)
    seed = center + [0.003, -0.005]
    xy, branches, _ = m._refine_tree(c, wrist, (seed, [], 0.4))
    np.testing.assert_allclose(xy, center, atol=0.005)
    for (tip, _, z), sign, height in zip(
        branches[:4], [-1, 1, -1, 1], [low, low, high, high]
    ):
        np.testing.assert_allclose(tip, center + sign * span * axis, atol=0.006)
        assert abs(z - height) < 0.004


def test_rim_votes_in_clutter():
    c = scene(HANG).camera
    surface(c, BLUE)
    for i in range(5):
        box(c, [-0.31 + 0.14 * i, -0.24], 0.03, 0.2 * i, 0.071, 0.052, WHITE)
    cups = [[-0.34, -0.10], [0.30, -0.03], [0.02, -0.16]]
    for xy in cups:
        disc(c, np.array(xy), 0.073, 0.039, WHITE)
        disc(c, np.array(xy), 0.073, 0.034, (64, 46, 59))
    found = m._rim_candidates(c, np.array([0.05, 0.04]))[:3]
    for xy in cups:
        assert min(np.linalg.norm(obj.xy - xy) for obj in found) < 0.006


def test_handle_opening_beats_painted_detail():
    image = np.full((160, 160, 3), 205, np.uint8)
    image[:, :81] = (174, 142, 178)
    cv2.ellipse(image, (67, 85), (12, 18), -15, 0, 360, (21, 5, 11), -1)
    cv2.ellipse(image, (98, 58), (17, 25), -15, 0, 360, (106, 38, 112), 5)
    match = m._eye(image)
    assert match is not None
    np.testing.assert_allclose(match[1], [18, -22], atol=2)
