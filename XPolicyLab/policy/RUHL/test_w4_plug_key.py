"""Regression tests for the first tooth and the case pickup plane."""

from dataclasses import replace

import numpy as np
import pytest

from . import plug_key as policy
from .skills import direction
from .test_hl_c import run, scene
from .test_r16_plug_key import item


@pytest.mark.parametrize("blocked", [False, True])
def test_tooth_catch_unloads_before_changing_pitch(blocked):
    agent, camera = scene()
    slit = replace(
        item([-0.16, -0.18], 0.007, 0.018, 0.055, -0.3),
        grasp_offset=-0.0055 * direction(-0.3),
    )
    plan = policy._key_flat_plan(agent, camera, "right", "left", slit, (1, -1), 0.056)
    target, path, height = plan[-3:]
    agent.hold["left_arm_joint_state"] = path[0]
    labels = []

    def program():
        for step in policy._key_press(
            agent, camera, "left", target, path, height, 0.003
        ):
            if step:
                labels.append(step.label)
            yield step

    def contact(_):
        agent.obs["state"]["left_ee_joint_state"] = np.array([0.066])
        if labels[-1] == "check tooth" and (
            blocked or labels.count("check tooth") == 1
        ):
            agent.obs["state"]["left_ee_pose"][2] += 0.0005

    run(agent, program(), contact)
    assert labels[2:6] == ["check tooth", "back out", "clear opening", "realign"]
    if blocked:
        assert "seat tool" not in labels and "turn clockwise" not in labels
    else:
        assert labels.count("check tooth") == 2
        assert labels.count("turn clockwise") == 6


def test_pickup_depth_uses_case_proportions():
    case = item([0.20, -0.1], 0.036, 0.048, 0.021, 0.3)
    fitted = policy._case_height(case)
    assert fitted.h == pytest.approx(0.027)
    np.testing.assert_array_equal(fitted.xy, case.xy)
    assert fitted.jaw == case.jaw
    for other in (replace(case, w=0.05), replace(case, l=0.036)):
        assert policy._case_height(other) is other


def _view(origin, forward, rgb):
    from .eyes import View

    forward = np.asarray(forward, dtype=float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    transform = np.eye(4)
    transform[:3, 3] = origin
    transform[:3, :3] = np.column_stack((right, np.cross(right, forward), -forward))
    return View(
        {
            "intrinsic_matrix": [[397, 0, 320], [0, 397, 240], [0, 0, 1]],
            "extrinsic_matrix": transform,
            "color": rgb,
        },
        np.zeros(3),
        0,
    )


@pytest.mark.parametrize("lean", [-0.006, 0, 0.004])
def test_square_shaft_seen_across_diagonal(lean):
    import cv2

    bow = np.array([0.1, -0.15, 0.14])
    lens = bow + [-0.12, -0.12, 0.055]
    rgb = np.full((480, 640, 3), (148, 82, 46), np.uint8)
    view = _view(lens, bow - lens - [0, 0, 0.032], rgb)
    teeth = np.array([1.0, 0.0, 0.0])
    frame = policy.R_downward(np.pi / 2)
    assert policy._shaft_lean(view, bow, frame, teeth, square=True) is None
    axis = frame[:, 0] - teeth * lean / 0.055
    corners = np.array(
        [
            bow + axis * depth + teeth * x + frame[:, 1] * y
            for depth in (0.011, 0.057)
            for x in (-0.0025, 0.0025)
            for y in (-0.0025, 0.0025)
        ]
    )
    hull = cv2.convexHull(np.rint(view.project(corners) * 16).astype(np.int32))
    cv2.fillConvexPoly(rgb, hull, (182, 184, 186), lineType=cv2.LINE_AA, shift=4)
    result = policy._shaft_lean(view, bow, frame, teeth, square=True)
    assert result == pytest.approx(lean, abs=0.00075)


@pytest.mark.parametrize("reach,offset", [(0.036, -0.002), (0.039, 0.0015)])
def test_held_case_diagonal(reach, offset):
    import cv2

    rgb = np.full((480, 640, 3), (117, 75, 45), np.uint8)
    view = _view(policy.WRIST_CAM_IN_EE, [1, 0, -0.67], rgb)
    assert policy._case_in_hand(view, np.eye(3)) is None
    corners = np.array(
        [
            [policy.TIP + reach - x, y, offset + z]
            for x in (0, 0.048)
            for y in (-0.018, 0.018)
            for z in (-0.0135, 0.0135)
        ]
    )
    hull = cv2.convexHull(np.int32(np.floor(view.project(corners))))
    cv2.fillConvexPoly(rgb, hull, (152, 184, 192))
    result = policy._case_in_hand(view, np.eye(3))
    assert result == pytest.approx((reach, offset), abs=0.0005)


@pytest.mark.parametrize("sign", [-1, 1])
def test_watch_retreat_keeps_camera_level_and_clears_turn(sign):
    from .test_engine import track

    agent, camera = scene()
    giver = "left" if sign > 0 else "right"
    target = np.array([sign * 0.11, -0.19])
    watch = policy._watch_key(camera, giver, target, np.zeros(6))
    agent.hold[giver + "_arm_joint_state"] = watch
    # Measured arm travel can fall short of the requested watch pose.
    actual = watch.copy()
    actual[0] = -sign * 1.48
    agent.obs["state"][giver + "_arm_joint_state"] = actual
    track(agent.obs, np.zeros(3))
    assert not policy._watch_retreat(agent, giver, target * [2, 1])
    path = policy._watch_retreat(agent, giver, target)
    assert len(path) == 2
    previous = watch
    start, frame = policy._tip_pose(camera, giver, actual)
    for q, limit in zip(path, [6 * 0.022, 4 * 0.025], strict=True):
        assert np.max(abs(q - previous)) < limit
        point, orientation = policy._tip_pose(camera, giver, actual + q - watch)
        np.testing.assert_allclose(orientation, frame, atol=1e-7)
        assert point[2] > camera.z + 0.10
        assert np.linalg.norm(point[:2] - target) > np.linalg.norm(start[:2] - target)
        previous = q
