"""Check swept volumes and lip positions independently of the IK targets."""

import cv2
import numpy as np
import pytest

from . import pouring, vessels
from .arm import chain
from .motion import interpolate
from .skills import Job
from .test_hl_a import Replay, agent
from .test_r15_pour import table
from .test_r15_pour import vessel as paint
from .vision import Item


def vessel(xy, h, diameter):
    return Item(np.array(xy), 0.070, diameter, h, 0, np.zeros(3), 1, None, 1)


@pytest.mark.parametrize("sign", [-1, 1])
def test_ball_rims_with_merged_silhouettes(sign):
    c = table((145, 79, 46))
    src = np.array([sign * 0.26, -0.148])
    dst = np.array([-sign * 0.23, -0.022])
    cup = vessel(src + [0.015, -0.020], 0.092, 0.130)
    vase = vessel(dst + [0.024, 0.030], 0.115, 0.180)
    job = Job(cup, vase.xy, vase.h, "pour", target=vase)
    assert pouring._ball_cup(c, cup) is cup
    paint(c, src, [(0, 0.024), (0.073, 0.035)], (204, 192, 39), (163, 163, 24))
    profile = [(0, 0.025), (0.07, 0.055), (0.12, 0.019), (0.145, 0.041)]
    paint(c, dst, profile, (218, 208, 197), (60, 49, 43))
    fitted = pouring._ball_cup(c, cup)
    assert np.linalg.norm(fitted.xy - src) < 0.004
    rim = pouring._vase_seed(c, job)
    assert np.linalg.norm(rim.xy - dst) < 0.005
    assert abs(rim.l - 0.082) < 0.006


@pytest.mark.parametrize("sign", [-1, 1])
def test_close_pickup_with_vase_behind_cup(sign):
    c = Replay()
    a = agent(c)
    cup = vessel([sign * 0.257, -0.154], 0.073, 0.066)
    vase = vessel([sign * 0.344, 0.006], 0.141, 0.074)
    job = Job(cup, vase.xy, vase.h, "pour", target=vase)
    # Reserve the two wrist views before this unusually long folded-arm path.
    a.frames = 80
    labels = []
    for step in pouring.pour(a, job):
        if step is None:
            a.frames += 8 - a.frames % 8
            continue
        labels.append(step.label)
        a.frames += sum(1 for _ in interpolate(a.hold, step))
    a.frames += sum(1 for _ in interpolate(a.hold, pouring.reset(a)))
    assert "pour" in labels and labels[-1] == "withdraw"
    assert a.frames < 600


@pytest.mark.parametrize("sign", [-1, 1])
def test_open_jaw_roots_clear_adjacent_vase(sign):
    c = Replay()
    a = agent(c)
    cup = vessel([sign * 0.360, -0.045], 0.073, 0.070)
    vase = vessel([sign * 0.237, -0.010], 0.149, 0.080)
    job = Job(cup, vase.xy, vase.h, "pour", target=vase)
    side, _, _, _, path = pouring._choose_path(a, job)
    for step in path[: pouring._lift_at(path)]:
        for _ in interpolate(a.hold, step):
            wrist, rot = chain(a.joints(side), c.robot[side])[-1]
            for offset in (-0.052, 0.052):
                root = wrist + rot @ [0.100, offset, 0]
                if root[2] < c.z + vase.h + 0.040:
                    assert np.linalg.norm(root[:2] - vase.xy) > vase.l / 2 + 0.040


@pytest.mark.parametrize("sign,side", [(1, "right"), (-1, "left")])
@pytest.mark.parametrize("height,pitch", [(0.20, 0.0), (0.22, 0.16)])
def test_cross_body_transfer(sign, side, height, pitch):
    c = Replay()
    a = agent(c)
    src = vessel([-sign * 0.215, -0.048], height, 0.026)
    cup = vessel([sign * 0.026, 0.010], 0.067, 0.058)
    job = Job(src, cup.xy, cup.h, "pour", target=cup)
    path = pouring.pour_path(c, job, side, a.joints(side), sign, -sign * 0.55, pitch)
    assert path
    flow = []
    for step in path:
        for label in interpolate(a.hold, step):
            wrist, rot = chain(a.joints(side), c.robot[side])[-1]
            if label == "pinch":
                base = rot.T @ (np.r_[src.xy, c.z] - wrist)
                upright = rot
            if label not in ("carry", "pour", "right bottle", "return bottle"):
                continue
            foot = wrist + rot @ base
            up = (rot @ upright.T)[:, 2]
            # Two vessel radii plus clearance even between command knots.
            assert np.linalg.norm(foot[:2] - cup.xy) > 0.075
            if up[2] <= 0:
                mouth = foot + src.h * up
                low = up * up[2] - [0, 0, 1]
                edge = mouth + src.l / 2 * low / np.linalg.norm(low)
                assert np.linalg.norm(edge[:2] - cup.xy) <= 0.005
                assert 0 < edge[2] - c.z - cup.h <= 0.005
                if label == "pour":
                    flow.append(np.arccos(up[2]))
    assert np.isclose(max(flow), pouring.ROLL)
    assert min(np.diff(flow)) >= -1e-6


@pytest.mark.parametrize("sign", [1, -1])
def test_empty_cup_rises_clear_on_return(sign):
    c = Replay()
    a = agent(c)
    src = vessel([sign * 0.2, -0.108], 0.072, 0.07)
    vase = vessel([-sign * 0.23, -0.02], 0.15, 0.062)
    job = Job(src, vase.xy, vase.h, "pour", target=vase)
    side, _, _, _, steps = pouring._choose_path(a, job)
    checked = set()
    for step in steps:
        wrist, rot = chain(step.goals[side][0], c.robot[side])[-1]
        if step.label == "pinch":
            rel = rot.T @ (np.r_[src.xy, c.z + src.h] - wrist)
            upright = rot
        if step.label not in ("pour", "right bottle"):
            continue
        up = (rot @ upright.T)[:, 2]
        if abs(up[2]) > 0.15:
            continue
        down = up * up[2] - [0, 0, 1]
        low = wrist + rot @ rel + src.l / 2 * down / np.linalg.norm(down)
        assert np.linalg.norm(low[:2] - vase.xy) < 0.005
        gap = low[2] - c.z - vase.h
        if step.label == "pour":
            assert 0 < gap <= 0.005
        else:
            assert gap > 0.020
        checked.add(step.label)
    assert checked == {"pour", "right bottle"}


@pytest.mark.parametrize("sign", [1, -1])
def test_jaw_root_clears_nearby_mug(sign):
    c = Replay()
    a = agent(c)
    src = vessel([sign * 0.094, 0.042], 0.22, 0.03)
    mug = vessel([-sign * 0.026, -0.089], 0.105, 0.065)
    job = Job(src, mug.xy, mug.h, "pour", target=mug)
    side, _, _, _, steps = pouring._choose_path(a, job)
    for step in steps[: pouring._lift_at(steps)]:
        for _ in interpolate(a.hold, step):
            wrist, rot = chain(a.joints(side), c.robot[side])[-1]
            for jaw in (-0.052, 0.052):
                for length in (0.095, 0.11, 0.125):
                    point = wrist + length * rot[:, 0] + jaw * rot[:, 1]
                    if point[2] < c.z + mug.h + 0.04:
                        assert np.linalg.norm(point[:2] - mug.xy) > mug.l / 2 + 0.03


@pytest.mark.parametrize("color", [(217, 124, 107), (193, 158, 193), (150, 176, 60)])
@pytest.mark.parametrize("side", [-1, 1])
def test_cluttered_openings(color, side):
    c = table(color)
    y, x = np.indices(c.mask.shape)
    c.rgb[:] = np.clip(
        np.array(color) + 23 * (np.cos(x * 0.46) * np.cos(y * 0.37))[:, :, None], 0, 255
    )
    src = np.array([side * 0.195, -0.034])
    dst = np.array([-side * 0.042, -0.069])
    body = (210, 12, 42) if side > 0 else (41, 26, 45)
    paint(
        c, src, [(0, 0.029), (0.096, 0.034), (0.145, 0.014), (0.176, 0.014)], body, body
    )
    paint(c, src, [(0.176, 0.014), (0.22, 0.014)], (88, 15, 36), (137, 107, 102))
    paint(c, dst, [(0, 0.028), (0.081, 0.033)], (219, 206, 213), (112, 70, 107))

    # A red wall can be more salient than the actual cup. A dark prop
    # without a shoulder and foot should not get paired with it either.
    paint(
        c,
        np.array([-0.16 * side, 0.052]),
        [(0, 0.016), (0.211, 0.016)],
        (88, 15, 36),
        body,
    )
    ring = vessels._cup_ring(c)
    assert ring is not None
    assert np.linalg.norm(ring.xy - dst) < 0.005
    assert abs(ring.l - 0.066) < 0.007
    neck = vessels._neck_axis(c, ring)
    assert neck is not None
    # This is the head-only seed for a subsequent close wrist scan.
    assert np.linalg.norm(neck.xy - src) < 0.012
    assert abs(neck.h - 0.22) < 0.012


@pytest.mark.parametrize("sign", [1, -1])
def test_unmarked_bottle_allows_for_forward_flow(sign):
    c = table((145, 79, 46))
    a = agent(c)
    src = vessel([sign * 0.185, -0.068], 0.22, 0.03)
    cup = vessel([-sign * 0.03, -0.068], 0.08, 0.065)
    job = Job(src, cup.xy, cup.h, "pour", target=cup)
    side, pitch, bias, roll, path = pouring._choose_path(a, job)
    shift = pouring._flow_allowance(c, path, side)
    assert 0 < sign * shift[0] < 0.012
    assert 0 < shift[1] < 0.012
    corrected = pouring.pour_path(
        c, job, side, a.joints(side), roll, bias, pitch, shift, recenter=True
    )
    for index in (pouring._lift_at(path), -1):
        assert np.allclose(path[index].goals[side][0], corrected[index].goals[side][0])


@pytest.mark.parametrize("sign", [1, -1])
def test_highlighted_neck_needs_motion(sign):
    c = table((225, 216, 185))
    home = table((225, 216, 185))
    src = vessel([sign * 0.185, -0.068], 0.22, 0.03)
    cup = vessel([-sign * 0.03, -0.068], 0.08, 0.065)
    job = Job(src, cup.xy, cup.h, "pour", target=cup)
    side, _, _, _, path = pouring._choose_path(agent(c), job)

    def pose(index):
        return chain(path[index].goals[side][0], c.robot[side])[-1]

    wrist, upright = pose(pouring._lift_at(path) - 1)
    local = upright.T @ (np.r_[src.xy, c.z + src.h] - wrist)
    wrist, rot = pose(pouring._observe_at(path) - 1)
    tip = wrist + rot @ local
    up = (rot @ upright.T)[:, 2]
    shift = np.array([sign * 11, 6])
    mouth = np.rint(c.project(tip)).astype(int) + shift
    collar = np.rint(c.project(tip - 0.044 * up)).astype(int) + shift
    radius = round(np.linalg.norm(c.project(tip + 0.015 * up) - c.project(tip)))
    before = c.rgb.copy()
    cv2.rectangle(c.rgb, mouth - [0, radius], collar + [0, radius], (157, 84, 59), -1)
    cv2.line(c.rgb, mouth, collar, (252, 231, 189), 2)
    changed = cv2.absdiff(c.rgb, before).max(2) > 24
    uv = pouring._band_tip(c, changed, tip, up)
    assert uv is not None
    assert np.linalg.norm(uv - mouth) < 3
    assert pouring._band_tip(c, np.zeros_like(changed), tip, up) is None
    # A shortened band must not pull the spout too far forward.
    trim = pouring._spout_trim(c, home, job, path, side)
    assert np.isclose(-sign * trim[0], 0.005)
    assert trim[1] > 0.005


@pytest.mark.parametrize("height,radius", [(0.15, 0.026), (0.19, 0.035)])
def test_paired_wrist_rim(height, radius):
    head = Replay()
    dst = np.array([0.102, -0.024])
    views = []
    for x in (0.29, 0.215):
        view = table((140, 90, 58))
        view.org = np.array([x, -0.29, 0.35])
        forward = np.r_[dst, height] - view.org
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0, 0, 1])
        right /= np.linalg.norm(right)
        view.R = np.column_stack([right, np.cross(forward, right), forward])
        view.P = np.array([[420, 0, 320], [0, 420, 240], [0, 0, 1]]) @ view.R.T
        profile = [(0, 0.025), (0.07, 0.055), (height - 0.025, 0.019), (height, radius)]
        paint(view, dst, profile, (218, 208, 197), (60, 49, 43))
        view.wrists = {"right": view}
        view.wrist_finger_mask = lambda side, camera=view: camera.mask
        views.append(view)

    # Confuse an interior edge with a lower opening in the head view.
    seed = vessels._at_height(head, vessel(dst, height, 2 * radius), height - 0.045)
    seed.xy += [0.004, -0.003]
    fitted = vessels.paired_rim(head, seed, *views, "right")
    assert fitted is not None
    assert np.linalg.norm(fitted.xy - dst) < 0.005
    assert abs(fitted.h - height) < 0.005
    assert abs(fitted.l / 2 - radius) < 0.005
    views[1].mask.fill(255)
    assert vessels.paired_rim(head, seed, *views, "right") is None


@pytest.mark.parametrize("balls", [True, False])
def test_idle_arm_clear_before_lift(balls):
    c = Replay()
    a = agent(c)
    src = vessel([0.204, -0.139], 0.074 if balls else 0.22, 0.068 if balls else 0.03)
    target = vessel([-0.122, -0.055], 0.15 if balls else 0.08, 0.062)
    job = Job(src, target.xy, target.h, "pour", target=target)
    steps = []
    for step in pouring.pour(a, job):
        if step is None:
            a.frames += 8 - a.frames % 8
            continue
        steps.append(step)
        a.frames += sum(1 for _ in interpolate(a.hold, step))
    assert steps[-1].label == "withdraw"
    assert a.frames < (600 if balls else 400)
    side = next(iter(steps[1].goals))
    other = "left" if side == "right" else "right"
    parked, opening = steps[0].goals[other]
    delta = parked[0] - a.home[other + "_arm_joint_state"][0]
    assert delta * (1 if other == "left" else -1) > 0.4
    assert opening == 1
    assert all(other not in step.goals for step in steps[1:])
    if not balls:
        assert all(
            step.minimum >= 5
            for step in steps[pouring._observe_at(steps) :]
            if step.label == "pour"
        )
