"""Offline geometry and instruction routing for the bread relay."""

from types import SimpleNamespace

import numpy as np
import pytest

from . import arm, router, toast
from .policy import Agent
from .test_engine import observation


def test_router():
    instruction = "pick up two slices of bread, place them into the toaster, and press the lever down."
    assert router.clear_needed(instruction)
    assert router._skill(instruction) is toast.make_toast


def _tip(camera, step):
    side, (q, _) = next(iter(step.goals.items()))
    p, r = arm.chain(q, camera.robot[side])[-1]
    return p + arm.TIP * r[:, 0] - [0, 0, camera.z], r


@pytest.mark.parametrize("rack, slots", [(-0.32, 0.25), (0.2, -0.17), (0, 0)])
def test_relay_geometry(rack, slots):
    agent = Agent()
    agent.act(observation(np.zeros(3)))
    source = SimpleNamespace(xy=np.array([-0.21, -0.03]), jaw=rack)
    target = SimpleNamespace(xy=np.array([0.24, 0.01]), jaw=slots)
    give, take = toast._relay_path(agent, source, target)
    poses = {s.label: _tip(agent.camera, s) for s in give + take}
    left, a = poses["hold upright"]
    right, b = poses["take slice"]
    assert right[0] - left[0] > 0.05
    assert abs(left[1] - right[1]) < 0.001
    assert a[:, 1] @ b[:, 1] < -0.999
    for key, face in (("grip slice", source), ("insert slice", target)):
        p, r = poses[key]
        axis = np.array([np.cos(face.jaw), np.sin(face.jaw)])
        assert abs(axis @ r[:2, 1]) > 0.999
        assert abs(axis @ (p[:2] - face.xy)) < 0.002


@pytest.mark.parametrize("angle", [-0.22, 0.12])
def test_crust_pose(angle):
    """The gold top, not the broad pale face or another slice, guides the grip."""
    from dataclasses import replace

    import cv2

    from .eyes import View
    from .vision import Item

    rgb = np.full((480, 640, 3), (122, 82, 43), dtype=np.uint8)
    t = np.eye(4)
    t[:3, 3] = [0, 0, 0.265]
    v = View(
        dict(
            color=rgb,
            intrinsic_matrix=np.array([[397, 0, 320], [0, 397, 240], [0, 0, 1]]),
            extrinsic_matrix=t,
        ),
        np.zeros(3),
        0,
    )
    origin = np.array([0.008, -0.005])
    axis = np.array([np.cos(angle), np.sin(angle)])
    along = np.array([-axis[1], axis[0]])
    for x in (0.0, -0.026):
        corners = [
            np.r_[origin + (x + i) * axis + j * along, 0.129]
            for i in [-0.005, 0.005]
            for j in [-0.052, 0.052]
        ]
        cv2.fillConvexPoly(
            rgb,
            cv2.convexHull(np.rint(v.project(corners)).astype("i")),
            (238, 198, 122),
        )
    source = Item(np.zeros(2), 0.010, 0.105, 0.129, angle + 0.09, None, 1, None, 1)
    found = toast._crust(v, source)
    np.testing.assert_allclose(found.xy, origin, atol=0.001)
    assert abs(found.jaw - angle) < 0.02
    rgb[:] = (242, 241, 228)
    assert toast._crust(v, replace(source, xy=origin)) is None


@pytest.mark.parametrize("yaw", [-0.22, 0.13, 0.29])
def test_press_clears_front_wall(yaw):
    agent = Agent()
    agent.act(observation(np.zeros(3)))
    along = np.array([-np.sin(yaw), np.cos(yaw)])
    center = np.array([0.25, -0.06])
    tab = SimpleNamespace(xy=center - 0.129 * along, jaw=yaw)
    for step in toast._press(agent, tab):
        if step is None:
            break
        if step.label == "press lever":
            p, r = _tip(agent.camera, step)
            camera = p + r @ arm.WRIST_CAM_IN_EE - arm.TIP * r[:, 0]
            assert p[2] < 0.03
            assert step.goals["right"][1] == 1.0
            finger = p[:2] - 0.047 * r[:2, 1]
            assert np.linalg.norm(finger - tab.xy) < 0.009
            assert (camera[:2] - center) @ along < -0.116
            return
    pytest.fail("No reachable lever stroke")


def test_handoff_in_front_of_near_toaster():
    agent = Agent()
    agent.act(observation(np.zeros(3)))
    source = SimpleNamespace(xy=np.array([-0.05, -0.13]), jaw=-0.2)
    target = SimpleNamespace(xy=np.array([0.16, -0.115]), jaw=-0.22)
    give, take = toast._relay_path(agent, source, target)
    poses = {step.label: _tip(agent.camera, step)[0] for step in give + take}
    assert poses["take slice"][1] < target.xy[1] - 0.145
    assert poses["raise slice"][2] > 0.27
    assert poses["turn to slot"][2] > 0.27


def test_slot_reprojection():
    agent = Agent()
    agent.act(observation(np.zeros(3)))
    camera = agent.camera
    centers = np.array([[0.22, -0.04], [0.272, -0.04]])
    uv = camera.project(np.c_[centers, np.full(2, camera.z + 0.155)])
    from .vision import Item

    slots = [
        Item(p, 0.042, 0.12, 0.14, 0.0, None, 1, None, 1) for p in camera.xy(uv, 0.14)
    ]
    located = toast._slots(camera, slots)
    np.testing.assert_allclose([s.xy for s in located], centers[::-1], atol=0.0001)


def test_paired_slits_and_four_crusts_under_blue_light():
    import cv2

    agent = Agent()
    agent.act(observation(np.zeros(3)))
    c = agent.camera
    c.rgb[:] = (155, 140, 218)
    yaw = -0.22
    across = np.array([np.cos(yaw), np.sin(yaw)])
    along = np.array([-across[1], across[0]])
    rack = np.array([-0.14, -0.07])
    toaster = np.array([0.15, -0.04])

    def rect(center, z, w, l, color):
        corners = [
            np.r_[center + i * w * across + j * l * along, c.z + z]
            for i in (-0.5, 0.5)
            for j in (-0.5, 0.5)
        ]
        cv2.fillConvexPoly(
            c.rgb, cv2.convexHull(np.rint(c.project(corners)).astype("i")), color
        )

    for x in (-0.039, -0.013, 0.013, 0.039):
        rect(rack + x * across, 0.129, 0.010, 0.105, (224, 190, 205))
    rect(toaster, 0.155, 0.116, 0.173, (236, 226, 255))
    for x in (-0.017, 0.017):
        rect(toaster + x * across, 0.155, 0.016, 0.122, (30, 35, 88))
    bread, slots, _ = toast._scene(c)
    np.testing.assert_allclose(np.mean([i.xy for i in bread], axis=0), rack, atol=0.005)
    recovered = toast._slots(c, slots)
    np.testing.assert_allclose(recovered[0].xy, toaster + 0.017 * across, atol=0.003)
    np.testing.assert_allclose(recovered[1].xy, toaster - 0.017 * across, atol=0.003)
