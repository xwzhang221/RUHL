"""Synthetic wrist observations and obstacle checks for pen placement."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from . import pens
from .test_hl_c import scene


@pytest.mark.parametrize("yaw", [0, 1.72, -2.68])
@pytest.mark.parametrize("color", [(176, 221, 245), (115, 38, 143)])
def test_cap_reverses_only_when_smooth_end_precedes_print(yaw, color):
    src = np.array([-0.24, 0.065])
    axis = pens.direction(yaw)
    normal = pens.direction(yaw + np.pi / 2)
    rgb = np.full((160, 380, 3), (131, 76, 42), np.uint8)
    rgb[58:103, 40:341] = color

    def project(xyz):
        xy = xyz[..., :2] - src
        return np.stack([190 + 2000 * (xy @ axis), 80 - 2000 * (xy @ normal)], -1)

    wrist = SimpleNamespace(rgb=rgb, project=project)
    c = SimpleNamespace(z=0.765, wrists={"left": wrist})
    tool = (src, yaw, 0.085)
    assert pens._check_cap(c, "left", tool) is tool
    rgb[69:92, 170:311:4] = (220, 232, 235) if color[0] < 150 else (45, 45, 43)
    p, angle, length = pens._check_cap(c, "left", tool)
    np.testing.assert_allclose(pens.direction(angle), -axis, atol=1e-6)
    np.testing.assert_allclose(p, src - 0.021 * axis)
    assert length == tool[2]
    # Printing on both ends, or a clipped cap, is ambiguous.
    rgb[69:92, 50:100:4] = (21, 23, 25)
    assert pens._check_cap(c, "left", tool) is tool
    rgb[:, :100] = 0
    assert pens._check_cap(c, "left", tool) is tool


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("diameter", [0.010, 0.025])
def test_slot_avoids_cap_but_preserves_rim_clearance(sign, diameter):
    _, c = scene()
    center = np.array([0, -0.08])
    c.rgb[:] = [174, 80, 31]
    empty = pens._free_slot(c, center, pens.RIM_Z, diameter)
    np.testing.assert_array_equal(empty, 0)
    angles = np.arange(24) * np.pi / 12
    xy = center + [sign * 0.008, 0] + 0.013 * np.array(
        [pens.direction(a) for a in angles]
    )
    ends = [c.project(np.c_[xy, np.full(len(xy), c.z + h)]) for h in (0.104, 0.15)]
    hull = cv2.convexHull(np.rint(np.vstack(ends)).astype("i"))
    cv2.fillConvexPoly(c.rgb, hull, (146, 53, 175))
    shift = pens._free_slot(c, center, pens.RIM_Z, diameter)
    assert sign * shift[0] < -0.005
    assert np.linalg.norm(shift) + diameter / 2 <= 0.0241


@pytest.mark.parametrize("camera_pitch", [0, np.pi / 6])
def test_tall_lip_in_view_and_triangulated(camera_pitch):
    from .eyes import Camera
    from .test_hl_c import SCOUTS, run
    from .test_r23_pens import render_lip

    if not (SCOUTS / "r5_lh_prec.jpg").exists():
        pytest.skip("optional local diagnostic sheet unavailable")
    agent, c = scene(7, "r5_lh_prec")
    approximate, _ = pens.pen_scene(c)
    actual = c.xy(c.project([*approximate, c.z + pens.RIM_Z]), 0.121)

    def pitch_wrists(camera):
        for w in camera.wrists.values():
            w.R = w.R @ pens.rot(0, -camera_pitch)
            w.P = w.K @ w.R.T
            w.inv = np.linalg.inv(w.P)

    pitch_wrists(c)
    scan = next(pens.fill(agent))
    assert scan.label == "inspect rim"
    run(agent, iter([scan, None]))
    c.wrists = Camera(agent.obs).wrists
    pitch_wrists(c)
    side = next(iter(scan.goals))
    render_lip(c.wrists[side], actual, 0.121)
    center, height = pens.measured_rim(c, side, approximate)
    np.testing.assert_allclose(center, actual, atol=0.003)
    assert abs(height - 0.121) < 0.003


def test_steep_direct_grip_relays_with_level_pads():
    from .test_hl_c import run

    agent, c = scene()
    run(agent, iter([pens.clear_view(agent), None]))
    center = np.array([0.31, 0.01])
    tool = np.array([-0.19, -0.04]), 0.58, 0.085

    def vertical_gap(step):
        side, (q, _) = next(iter(step.goals.items()))
        _, frame = pens.chain(q, c.robot[side])[-1]
        return abs(frame[2, 1]) * pens.OPENING * 0.088

    # The far arm can reach the barrel, but one pad will be over 2 cm
    # above the other when the jaws first touch the table.
    direct, _ = pens.pen_path(
        c, "right", agent.joints("right"), tool, center, 0.010, 0.121
    )
    assert vertical_gap(next(s for s in direct if s.label == "pinch")) > 0.02
    grasps = []

    def execute():
        for step in pens.insert_pens(agent, "left", [tool], center, 0.121, free=True):
            if step and step.label in ("relay grip", "pinch"):
                grasps.append(step)
            yield step

    labels, _ = run(agent, execute())
    assert [next(iter(s.goals)) for s in grasps] == ["left", "right"]
    assert max(map(vertical_gap, grasps)) < 0.005
    assert labels.count("open") == 1


@pytest.mark.parametrize("sign", [-1, 1])
def test_broad_tail_precedes_thin_point(sign):
    _, c = scene()
    for x, half_width, color in [
        (sign * 0.15, 0.013, (181, 224, 240)),
        (-sign * 0.15, 0.006, (242, 242, 242)),
    ]:
        corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        xy = [x, 0] + corners * [0.070, half_width]
        uv = c.project(np.c_[xy, np.full(4, c.z + 0.008)])
        cv2.fillConvexPoly(c.rgb, np.rint(uv).astype("i"), color)
    _, (marker, slim) = pens.pen_scene(c, np.array([0, 0.16]), cleanup=True)
    assert marker[0][0] * sign > 0 > slim[0][0] * sign
