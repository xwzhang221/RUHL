"""RGB and geometric regressions for close pickups and mixed-arm transfers.

In the first live batch a side-by-side marker was left until cleanup and a
relay ended the entire queue despite four detected barrels. When a visible
object is skipped, replay the next motion from the preceding *end pose*
before changing segmentation. This isolates path rejections, not friction.

On GPU 2 the original run scored 3/10 with a mean of 47.00. The retained
policy scored 4/10 with a mean of 61.00 and 18/50 with a mean of 56.10.
Different layouts succeeded within the first ten. Broader grip retries, a
stationary brace and parking alone scored 11, 8 and 13 successes out of
50 respectively. Cup motion and late collisions remain unresolved.
"""

import cv2
import numpy as np
import pytest

from . import pens
from .test_hl_c import run, scene


def draw_lip(c, hole, angle):
    for radius, color in [(0.045, (245, 142, 38)), (0.038, (137, 71, 29))]:
        xy = [hole + radius * pens.direction(angle + k * np.pi / 3) for k in range(6)]
        uv = c.project(np.c_[xy, np.full(6, c.z + pens.RIM_Z)])
        cv2.fillConvexPoly(c.rgb, np.rint(uv).astype("i"), color)


@pytest.mark.parametrize("hole", [(0.05, 0.01), (0.36, 0.15), (0.28, -0.13)])
@pytest.mark.parametrize("angle", [0.08, 0.42, -0.30])
def test_hexagon_center(hole, angle):
    _, c = scene()
    hole = np.array(hole)
    draw_lip(c, hole, angle)
    center = pens.rim_center(c, pens.RIM_Z)
    np.testing.assert_allclose(center, hole, atol=0.002)


def parked():
    agent, camera = scene()
    run(agent, iter([pens.clear_view(agent), None]))
    return agent, camera


@pytest.mark.parametrize(
    "sign,first,next_arm", [(1, "right", "left"), (-1, "left", "right")]
)
def test_relay_then_direct_pick_with_home_inside_keepout(sign, first, next_arm):
    agent, c = parked()
    hole = np.array([sign * 0.346, -0.071])
    pos, frame = pens.chain(agent.home[first + "_arm_joint_state"], c.robot[first])[-1]
    assert np.linalg.norm((pos + pens.TIP * frame[:, 0])[:2] - hole) < pens.NEAR_RIM
    tools = [
        (np.array([sign * x, y]), yaw if sign > 0 else np.pi - yaw, length)
        for x, y, yaw, length in [
            (-0.224, -0.173, 1.77, 0.088),
            (-0.081, 0.058, 2.01, 0.082),
            (-0.173, -0.100, 1.56, 0.084),
            (-0.288, 0.094, 0.7, 0.080),
        ]
    ]
    actions = []

    def program():
        for step in pens.insert_pens(agent, next_arm, tools, hole, free=True):
            if step:
                actions.append(step)
                if step.label in ("cross above rim", "clear view") and set(
                    step.goals
                ) == {first}:
                    hold = agent.hold.copy()
                    for _ in pens.interpolate(hold, step):
                        pos, frame = pens.chain(
                            hold[first + "_arm_joint_state"], c.robot[first]
                        )[-1]
                        tcp = pos + pens.TIP * frame[:, 0]
                        if np.linalg.norm(tcp[:2] - hole) < pens.NEAR_RIM:
                            assert tcp[2] - c.z >= pens.RIM_Z + pens.TRANSIT_GAP
            yield step

    labels, count = run(agent, program())
    assert labels.count("open") == 4
    assert labels.count("relay grip") >= 1
    assert count < 1000
    assert any(s.label == "clear view" and set(s.goals) == {first} for s in actions)
    drops = [s for s in actions if s.label == "open"]
    assert first in drops[0].goals and next_arm in drops[1].goals


@pytest.mark.parametrize("distance,clear", [(0.08, False), (0.102, True)])
def test_oblique_palm_beside_rim(distance, clear):
    agent, c = parked()
    hole = np.array([0.023, -0.105])
    yaw = 1.29
    src = hole + distance * pens.direction(yaw + np.pi / 2)
    tool = (src, yaw, 0.086)
    path = pens.pen_path(c, "left", agent.joints("left"), tool, hole, 0.010)
    assert bool(path) == clear
    if clear:
        pickup, _ = path
        q = next(s.goals["left"][0] for s in pickup if s.label == "pinch")
        pos, frame = pens.chain(q, c.robot["left"])[-1]
        np.testing.assert_allclose((pos + pens.TIP * frame[:, 0])[:2], src, atol=0.001)


def draw_cup(c, center, full):
    c.rgb[:] = [129, 79, 53]
    vertices = [center + 0.043 * pens.direction(i * np.pi / 3) for i in range(6)]
    points = np.array([[*v, c.z + z] for v in vertices for z in (0, pens.RIM_Z)])
    hull = cv2.convexHull(np.rint(c.project(points)).astype("i"))
    cv2.fillConvexPoly(c.rgb, hull, (211, 94, 16))
    draw_lip(c, center, 0)
    if full:
        uv = c.project([*center, c.z + pens.RIM_Z])
        cv2.circle(c.rgb, np.rint(uv).astype("i"), 13, (144, 48, 197), -1)


@pytest.mark.parametrize("delta", [(0.0, 0.0), (0.009, -0.015), (-0.016, 0.004)])
def test_wall_shift_with_caps(delta):
    _, c = scene()
    center = np.array([0.06, -0.081])
    draw_cup(c, center, False)
    initial = c.rgb.copy()
    draw_cup(c, center + delta, True)
    np.testing.assert_allclose(pens._wall_shift(c, initial, center), delta, atol=0.003)
    c.rgb[:] = 0
    assert not np.any(pens._wall_shift(c, initial, center))


def test_shift_preserves_drop_and_exit_or_rejects_whole_plan():
    agent, c = parked()
    hole = np.array([0.14, -0.08])
    tool = np.array([-0.18, -0.08]), 0.65, 0.092
    _, drop = pens.pen_path(c, "left", agent.joints("left"), tool, hole, 0.01)
    delta = np.array([0.007, -0.016])
    moved = pens._shift_drop(c, "left", drop, delta)
    for before, after in zip(drop, moved, strict=True):
        pos, rot = pens.chain(before.goals["left"][0], c.robot["left"])[-1]
        end, final = pens.chain(after.goals["left"][0], c.robot["left"])[-1]
        assert before.goals["left"][1] == after.goals["left"][1]
        np.testing.assert_allclose(end - pos, np.r_[delta, 0], atol=0.0004)
        np.testing.assert_allclose(rot, final, atol=0.001)
    assert pens._shift_drop(c, "left", drop, np.array([0.5, 0.5])) is drop


@pytest.mark.parametrize(
    "aperture,length,soft",
    [(0.15, 0.087, True), (0.23, 0.087, False), (0.15, 0.11, False)],
)
def test_only_late_slim_barrels_loosen_at_entry(aperture, length, soft):
    agent, _ = parked()
    agent.aperture = lambda side: aperture
    hole = np.array([0.13, 0.02])
    tools = [(np.array([x, -0.08]), 1.41, length) for x in (-0.34, -0.24, -0.14)]
    entries = []

    def program():
        for step in pens.insert_pens(agent, "left", tools, hole, free=True):
            if step and step.label in ("enter", "insert", "open"):
                entries.append(step.goals["left"][1])
            yield step

    run(agent, program())
    assert entries[:6] == [0, 0, pens.OPENING] * 2
    if soft:
        assert aperture < entries[6] < entries[7] < entries[8] == pens.OPENING
    else:
        assert entries[6:] == [0, 0, pens.OPENING]
