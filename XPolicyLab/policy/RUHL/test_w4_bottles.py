"""Bottle regressions using projected RGB and commanded robot motion."""

from dataclasses import replace

import cv2
import numpy as np
import pytest

from . import long_horizon as lh
from .arm import TIP, chain
from .motion import interpolate
from .test_engine import track
from .test_r13_board_bottles import agent_for, bottles, pixels


def clear_agent():
    agent = agent_for("bottles dustbin")
    list(interpolate(agent.hold, lh.clear_view(agent)))
    agent.obs["state"].update(agent.hold)
    track(agent.obs, np.zeros(3))
    agent._camera = None
    return agent


@pytest.mark.parametrize("x", [-0.02, 0.035, 0.08])
def test_radial_blue_barrel_after_empty_lift(x):
    c = clear_agent().camera
    p = np.array([x, -0.13 if x != 0.035 else -0.09])
    axis = p - c.org[:2]
    axis /= np.linalg.norm(axis)
    bottles(c, [(p, 0.052, np.arctan2(axis[1], axis[0]), (235, 231, 227))])
    # The blue collar at the far end projects above the white body.
    row = c.project([*p, c.z + 0.026])[1]
    y = np.arange(c.rgb.shape[0])[:, None]
    c.rgb[(c.rgb[:, :, 0] == 235) & (y < row - 7)] = (22, 69, 163)
    (first,) = lh.bottle_jobs(c, observed_only=True)
    assert first.obj.h > 0.1
    unrelated = replace(first.obj, xy=first.obj.xy + [0.12, 0])
    (control,) = lh.bottle_jobs(c, observed_only=True, failed=[unrelated])
    np.testing.assert_allclose(control.obj.xy, first.obj.xy)
    (retry,) = lh.bottle_jobs(c, observed_only=True, failed=[first.obj])
    np.testing.assert_allclose(retry.obj.xy, p, atol=0.009)
    assert retry.obj.h < 0.06
    assert abs(lh.direction(retry.obj.jaw) @ axis) < 0.08
    # A nearby horizontal handoff resolves this ambiguity on the first try.
    (staged,) = lh.bottle_jobs(c, observed_only=True, handoff=p + [0.012, 0])
    (distant,) = lh.bottle_jobs(c, observed_only=True, handoff=p + [0.17, 0])
    np.testing.assert_allclose(staged.obj.xy, p, atol=0.009)
    assert staged.obj.h < 0.06 < distant.obj.h


def test_green_barrel_rolled_to_front():
    c = clear_agent().camera
    p = np.array([0.015, -0.37])
    bottles(c, [(p, 0.055, 0.2, (21, 130, 45))])
    (job,) = lh.bottle_jobs(c, observed_only=True)
    np.testing.assert_allclose(job.obj.xy, p, atol=0.006)
    assert job.obj.h < 0.07


@pytest.mark.parametrize("color", [(247, 211, 42), (221, 30, 144)])
def test_rolled_barrel_clipped_by_mount(color):
    c = clear_agent().camera
    p = np.array([0.06, -0.36])
    bottles(c, [(p, 0.054, 0.08, color)])
    (job,) = lh.bottle_jobs(c, observed_only=True)
    np.testing.assert_allclose(job.obj.xy, p, atol=0.009)
    assert abs(lh.direction(job.obj.jaw) @ lh.direction(0.08)) < 0.1
    assert job.obj.h < 0.07


@pytest.mark.parametrize("x, mode", [(-0.16, "bin"), (0.23, "relay")])
def test_broad_shoulder_approach_and_waist_grip(x, mode):
    agent = clear_agent()
    c = agent.camera
    bottles(c, [])
    center = np.array([x, -0.02])
    outline = [
        [*(center + radius * lh.direction(angle)), z]
        for z, radius in [(0, 0.035), (0.16, 0.039), (0.225, 0.018)]
        for angle in np.linspace(0, 2 * np.pi, 48, endpoint=False)
    ]
    cv2.fillConvexPoly(c.rgb, cv2.convexHull(pixels(c, outline)), (219, 216, 212))
    (job,) = lh.bottle_jobs(c, observed_only=True)
    assert job.mode == mode
    base = c.robot[job.side]
    reach = center - base[0][:2]
    reach /= np.linalg.norm(reach)
    for step in lh.bottle_transfer(agent, job):
        for label in interpolate(agent.hold, step):
            if label not in ("descend", "pinch"):
                continue
            p, r = chain(agent.joints(job.side), base)[-1]
            tip = p + TIP * r[:, 0] - [0, 0, c.z]
            depth = (tip[:2] - center) @ reach
            if label == "descend":
                # Bound the entire arc, including the outward bow midway.
                assert depth < 0.007
            else:
                assert 0.09 < tip[2] < 0.12 and 0 < depth < 0.015
                assert r[:2, 0] @ reach > 0.87
                assert abs(r[2, 1]) < 0.003
                return
    pytest.fail("Missing waist grip")


@pytest.mark.parametrize("side", ["left", "right"])
def test_tall_relay_keeps_pitch_and_places_base_above_table(side):
    agent = clear_agent()
    c = agent.camera
    sign = 1 if side == "right" else -1
    center = np.array([sign * 0.4, -0.035])
    bottles(c, [(center, 0.20, None, (236, 231, 230))])
    dst = np.array([-sign * 0.53, -0.07])
    (job,) = lh.bottle_jobs(c, dst, observed_only=True)
    assert job.mode == "relay" and job.side == side
    poses = {}
    for step in lh.bottle_transfer(agent, job):
        if step is None:
            c.state[side + "_ee_joint_state"] = np.array([0.46])
            continue
        for label in interpolate(agent.hold, step):
            p, r = chain(agent.joints(side), c.robot[side])[-1]
            tip = p + TIP * r[:, 0] - [0, 0, c.z]
            if label in ("lift", "carry", "approach landing", "land"):
                np.testing.assert_allclose(r[2], poses["pinch"][1][2], atol=0.003)
            poses[label] = (tip, r)
    grip = poses["pinch"][0]
    np.testing.assert_allclose(grip[:2], center, atol=0.008)
    assert 0.135 < grip[2] < 0.19
    np.testing.assert_allclose(
        poses["release"][0], [*job.dst, grip[2] + 0.008], atol=0.001
    )
    assert poses["withdraw"][0][2] >= 0.24


def test_extended_white_relay_keeps_both_pads_above_table():
    agent = clear_agent()
    c = agent.camera
    bottles(c, [(np.array([0.185, 0.13]), 0.06, -0.7, (235, 232, 230))])
    (job,) = lh.bottle_jobs(c, observed_only=True)
    assert job.mode == "relay"
    for step in lh.bottle_transfer(agent, job):
        if step.label == "pinch":
            p, r = chain(step.goals[job.side][0], c.robot[job.side])[-1]
            z = p[2] + TIP * r[2, 0] - c.z
            assert z - 0.049 * abs(r[2, 1]) > 0.018
            return
    pytest.fail("Missing relay pinch")
