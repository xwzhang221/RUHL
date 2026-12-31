"""RGB replays and calibrated synthetic controls. These measure plans, not rewards.

When a target looks centered but transfer fails, vary its height independently
of appearance, then check the moving contact point between commands. This
separates projection errors from pivot errors for an upright, rigid vessel.
Neither check measures slipping or bouncing after release.

When a textured background changes a pairing, vary blur or exposure at
fixed poses and check which candidate vanished before changing the ranker.
This control assumes both openings remain visible.

When lowering a contact point, check the swept volume of nearby parts
against the same obstacle. This can expose a new collision even with a
perfect pivot. The check is only as accurate as the assumed rigid geometry.

When another view leaves the same offset, perturb the initial bearing and
the distance along it separately. Check that the new view contributes an
independent bearing. This requires a stationary feature visible in both views.
"""

from copy import copy
from dataclasses import replace
from hashlib import sha256
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
import pytest

from . import pouring, vessels
from .arm import WRIST_CAM_IN_EE, chain
from .motion import interpolate
from .skills import plan
from .test_hl_a import Replay, agent, execute
from .vision import proposals

SRC = np.array([-0.135, 0.04])
DST = np.array([0.102, -0.024])
WOOD = (145, 79, 46)
WHITE = (207, 204, 201)
RED = (210, 20, 19)
BLACK = (13, 12, 12)


def table(color):
    c = Replay()
    y, x = np.indices(c.mask.shape)
    grain = 10 * np.sin(x / 8 + y / 12) + 9 * np.cos(y / 4)
    c.rgb[:] = np.clip(color + grain[..., None], 0, 255)
    return c


def vessel(c, xy, profile, color, interior, striped=False):
    theta = np.linspace(0, 2 * np.pi, 100, endpoint=False)
    ring = np.c_[np.cos(theta), np.sin(theta)]
    layers = [c.pixels(xy + r * ring, z) for z, r in profile]
    for low, high in pairwise(layers):
        cv2.fillConvexPoly(c.rgb, cv2.convexHull(np.vstack([low, high])), color)
        if striped:
            for p, q in zip(low[50::6], high[50::6]):
                cv2.line(c.rgb, p, q, (55, 52, 50), 1)
    cv2.fillConvexPoly(c.rgb, layers[-1], interior)
    cv2.polylines(c.rgb, [layers[-1]], True, color, 1)


def liquid(cup=WHITE, bottle=(158, 153, 149), surface=WOOD, height=0.19, mug=None):
    c = table(surface)
    vessel(c, SRC, [(0, 0.033), (0.088, 0.033), (0.116, 0.014)], bottle, bottle)
    vessel(c, SRC, [(0.116, 0.014), (height, 0.014)], (85, 18, 24), (42, 15, 17))
    vessel(c, DST, mug or [(0, 0.029), (0.083, 0.031)], cup, (145, 144, 143))
    return c


def balls(color, height, radius):
    c = table(WOOD)
    vessel(c, SRC, [(0, 0.024), (0.092, 0.031)], (225, 212, 45), (169, 145, 25))
    profile = [
        (0, 0.024),
        (0.03, 0.030),
        (0.075, 0.017),
        (height - 0.03, 0.021),
        (height, radius),
    ]
    vessel(c, DST, profile, color, tuple(int(x * 0.5) for x in color), color == WHITE)
    return c


def detect(c, is_balls):
    (job,) = plan(c, proposals(c), "pour balls" if is_balls else "pour liquid")
    return vessels.ball_job(c, job) if is_balls else job


def trajectory_signature(steps, side):
    # 0190f3c commands, including gripper state, interpolation and hold
    # timing. Round away floating-point noise before comparing all knots.
    commands = [
        [*s.goals[side][0], s.goals[side][1], s.speed, s.stay, s.minimum] for s in steps
    ]
    data = np.rint(np.array(commands) * 1e7).astype("<i8")
    return sha256(data.tobytes()).hexdigest()[:16]


def check_motion(c, job, is_balls, *, baseline_xy=None, offset=(0, 0)):
    """Reconstruct the rigid source at every command, including between IK knots."""
    a = agent(c)
    steps = execute(a, pouring.pour(a, job))
    assert steps and steps[-1].label == "withdraw"
    assert a.frames <= (480 if is_balls else 350)
    for key, value in a.home.items():
        np.testing.assert_allclose(a.hold[key], value, atol=1e-6)
    side = next(iter(steps[0].goals))
    hold = a.home.copy()
    tilt = []
    descent = []
    for step in steps:
        for label in interpolate(hold, step):
            q = hold[side + "_arm_joint_state"]
            wrist, rot = chain(q, c.robot[side])[-1]
            center = wrist + (0.121 if is_balls else pouring.BOTTLE_REACH) * rot[:, 0]
            if label == "pinch":
                start = rot
                grasp = center[2] - c.z
                np.testing.assert_allclose(center[:2], job.obj.xy, atol=0.0004)
            if label in ("pour", "right bottle"):
                up = (rot @ start.T)[:, 2]
                mouth = center + (job.obj.h - grasp) * up
                clearance = mouth[2] - c.z - job.z
                if is_balls:
                    # Project gravity onto the plane of the opening. Track
                    # the physical low edge even past horizontal, when it
                    # changes sides relative to the center of the cup.
                    down = np.array([0, 0, -1.0])
                    low = down - up * (up @ down)
                    radius = job.obj.l / 2 if 0.045 < job.obj.l < 0.081 else 0.031
                    edge = mouth + radius * low / max(np.linalg.norm(low), 1e-8)
                    gap = edge[2] - c.z - job.z
                    assert gap > 0.001
                    if up[2] < 0.75:
                        assert np.linalg.norm(edge[:2] - job.dst) < 0.0025
                    if up[2] <= np.cos(np.deg2rad(80)):
                        assert abs(gap - 0.0025) < 0.0005
                else:
                    aim = job.dst + np.clip((0.8 - up[2]) / 0.7, 0, 1) * np.array(offset)
                    assert np.linalg.norm(mouth[:2] - aim) < 0.001
                    if baseline_xy is not None:
                        assert np.linalg.norm(mouth[:2] - baseline_xy) <= 0.002
                    dx, dy = job.dst - job.obj.xy
                    planned = 0.028 if dx > abs(dy) else 0.0155
                    assert clearance > planned - 0.0005
                    if up[2] <= 0:
                        assert abs(clearance - planned) < 0.001
                if label == "pour":
                    tilt.append(np.rad2deg(np.arccos(np.clip(up[2], -1, 1))))
            if label in ("carry", "return bottle"):
                assert (rot @ start.T)[2, 2] > np.cos(np.deg2rad(1))
            if label in ("lower bottle", "release"):
                np.testing.assert_allclose(
                    (rot @ start.T)[:, 2], [0, 0, 1], atol=0.0004
                )
            if label == "lower bottle":
                descent.append(center[2])
                if center[2] - c.z < grasp + 0.02:
                    assert np.linalg.norm(center[:2] - job.obj.xy) < 0.001
            if label == "release":
                np.testing.assert_allclose(
                    center, [*job.obj.xy, c.z + grasp + 0.001], atol=0.0004
                )
        if step.label == "release":
            assert hold[side + "_ee_joint_state"][0] == 1
    assert descent and np.max(np.diff(descent)) <= 1e-6
    assert np.min(np.diff(tilt)) > -1e-4
    peak = 132 if is_balls else 125
    assert abs(tilt[-1] - peak) < 0.1
    assert np.sum(np.isclose(tilt, peak)) >= (34 if is_balls else 46)
    if is_balls:
        flow = np.array(tilt)[np.array(tilt) > 75]
        assert np.max(np.diff(flow)) < 1.5
        assert np.sum(flow < 131.9) >= 60
        release = flow[(flow >= 80) & (flow <= 130)]
        assert len(release) >= 100
        assert np.max(np.diff(release)) < 0.8
        assert [s.stay for s in steps if s.label == "pour" and s.stay] == [34]
    return side, steps


@pytest.mark.parametrize(
    "color,height,radius,baseline",
    [
        (BLACK, 0.19, 0.035, "1a079d5b6ebd1ad2"),
        (WHITE, 0.165, 0.048, "9b3a0f49a2cd46b5"),
        ((35, 129, 127), 0.145, 0.026, "08cd8cf089db20bb"),
    ],
)
def test_trumpets_and_narrow_neck(color, height, radius, baseline):
    c = balls(color, height, radius)
    job = detect(c, True)
    assert np.linalg.norm(job.obj.xy - SRC) < 0.005
    assert abs(job.z - height) < 0.005
    assert np.linalg.norm(job.dst - DST) < 0.005
    side, steps = check_motion(c, job, True)
    assert side == "left" and trajectory_signature(steps, side) == baseline


@pytest.mark.parametrize(
    "color",
    [WHITE, RED, BLACK, (15, 50, 208), (29, 158, 52), (220, 205, 40), (231, 220, 191)],
)
@pytest.mark.parametrize("height", [0.17, 0.22])
def test_same_color_different_geometry(color, height):
    # Change height independently of color so a fixed neck length cannot pass.
    c = liquid(color, color, height=height)
    job = detect(c, False)
    assert abs(job.obj.h - height) < 0.005
    assert np.linalg.norm(job.obj.xy - SRC) < 0.005
    assert np.linalg.norm(job.dst - DST) < 0.005
    assert abs(job.z - 0.083) < 0.005
    check_motion(c, job, False)


@pytest.mark.parametrize(
    "surface", [WOOD, (46, 135, 171), (196, 45, 43), (186, 183, 180), (54, 36, 95)]
)
def test_silver_bottle_and_white_cup(surface):
    c = liquid(surface=surface)
    job = detect(c, False)
    assert abs(job.obj.h - 0.19) < 0.005
    assert np.linalg.norm(job.obj.xy - SRC) < 0.005
    assert np.linalg.norm(job.dst - DST) < 0.005
    check_motion(c, job, False)


@pytest.mark.parametrize("sheet", ["r4", "r5"])
@pytest.mark.parametrize("row", range(6))
def test_earlier_scenes(sheet, row):
    c = Replay(row, r5=sheet == "r5")
    is_balls = row >= 3
    check_motion(c, detect(c, is_balls), is_balls)


@pytest.mark.parametrize("is_balls", [True, False])
@pytest.mark.parametrize("row", range(4))
def test_r11_head_replay(is_balls, row):
    name = "balls_into_vase" if is_balls else "liquid_into_cup"
    path = Path(__file__).resolve().parents[3] / "diag" / f"r11_pour_{name}_hw.jpg"
    if not path.exists():
        pytest.skip("optional local R11 sheet")
    sheet = cv2.imread(str(path))
    c = Replay(0)
    c.rgb = cv2.resize(sheet[240 * row : 240 * (row + 1), :320, ::-1], (640, 480))
    job = detect(c, is_balls)
    if is_balls:
        src = [(220, 130), (90, 115), (210, 116), (106, 127)]
        dst = [(132, 102), (222, 77), (81, 86), (221, 76)]
        src_height = 0.044
    else:
        src = [(122, 109), (197, 65), (74, 89), (205, 59)]
        dst = [(152, 93), (144, 91), (159, 101), (153, 96)]
        src_height = job.obj.h
    np.testing.assert_allclose(
        c.project([*job.obj.xy, src_height]) / 2, src[row], atol=4
    )
    np.testing.assert_allclose(c.project([*job.dst, job.z]) / 2, dst[row], atol=3)
    check_motion(c, job, is_balls)


def test_long_reach_on_pale_table():
    # A pale shoulder can merge with light grain. The red neck by itself
    # then looks like a second, much shorter bottle.
    c = table((186, 183, 180))
    src = np.array([0.216, -0.068])
    dst = np.array([-0.106, 0.028])
    vessel(
        c,
        src,
        [(0, 0.033), (0.088, 0.033), (0.116, 0.014)],
        (158, 153, 149),
        (158, 153, 149),
    )
    vessel(c, src, [(0.116, 0.014), (0.214, 0.014)], (85, 18, 24), (42, 15, 17))
    vessel(c, dst, [(0, 0.029), (0.083, 0.031)], BLACK, (145, 144, 143))
    job = detect(c, False)
    assert np.linalg.norm(job.obj.xy - src) < 0.005
    assert abs(job.obj.h - 0.214) < 0.005
    assert np.linalg.norm(job.dst - dst) < 0.005
    check_motion(c, job, False)


def test_wrist_resolves_height_ambiguity():
    c = balls(BLACK, 0.19, 0.035)
    wrist = table(WOOD)
    wrist.org = np.array([0.31, -0.29, 0.31])
    forward = np.r_[DST, 0.19] - wrist.org
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    wrist.R = np.column_stack([right, np.cross(forward, right), forward])
    wrist.P = np.array([[420, 0, 320], [0, 420, 240], [0, 0, 1]]) @ wrist.R.T
    wrist.inv = np.linalg.inv(wrist.P)
    vessel(wrist, DST, [(0, 0.023), (0.15, 0.017), (0.19, 0.035)], BLACK, (5, 4, 5))
    c.wrists = {"right": wrist}
    c.wrist_finger_mask = lambda side: wrist.mask
    rim = vessels._vase(vessels._profiles(c), DST)
    ambiguous = vessels._at_height(c, rim, 0.145)
    measured = vessels._stereo(c, ambiguous, (0.096, 0.235))
    assert abs(measured.h - 0.19) < 0.005
    assert np.linalg.norm(measured.xy - DST) < 0.005
    wrist.mask.fill(255)
    assert vessels._stereo(c, ambiguous, (0.096, 0.235)) is ambiguous


@pytest.mark.parametrize("color", [BLACK, WHITE, (25, 164, 160), RED])
def test_unbroken_silhouette_without_a_separate_cap(color):
    # Isolate the detector. A 20 cm one-color bottle can exceed the generic
    # planner's length filter before it gets to bottle_pair.
    c = table(WOOD)
    vessel(
        c,
        SRC,
        [(0, 0.033), (0.088, 0.033), (0.116, 0.014), (0.20, 0.014)],
        color,
        BLACK,
    )
    vessel(c, DST, [(0, 0.029), (0.083, 0.031)], WHITE, (165, 164, 165))
    bottle, cup = vessels.bottle_pair(c, [], [])
    assert np.linalg.norm(bottle.xy - SRC) < 0.005
    assert abs(bottle.h - 0.20) < 0.005
    assert np.linalg.norm(cup.xy - DST) < 0.005


def test_flat_dark_patch_does_not_replace_trumpet():
    c = balls(BLACK, 0.19, 0.035)
    cv2.ellipse(c.rgb, (320, 235), (35, 13), 10, 0, 360, BLACK, -1)
    job = detect(c, True)
    assert abs(job.z - 0.19) < 0.005
    assert np.linalg.norm(job.dst - DST) < 0.005


def montage(name, row, column=0):
    path = Path(__file__).resolve().parents[3] / "diag" / f"{name}_hw.jpg"
    if not path.exists():
        pytest.skip(f"optional local {name} diagnostic sheet")
    x, y = 320 * column, 240 * row
    c = Replay(0)
    tile = cv2.imread(str(path))[y : y + 240, x : x + 320, ::-1]
    c.rgb = cv2.resize(tile, (640, 480))
    # Approximate pinhole from the table edges and upright bottles. The
    # JPEG has no camera matrices. Only synthetic views provide metric truth.
    c.org = np.array([0, -0.35, 0.54])
    s, t = np.sin(1.02), np.cos(1.02)
    c.R = np.array([[1, 0, 0], [0, -s, t], [0, -t, -s]])
    c.P = np.array([[334, 0, 320], [0, 334, 240], [0, 0, 1]]) @ c.R.T
    c.inv = np.linalg.inv(c.P)
    return c


def test_archived_vase_commands():
    signatures = []
    for pack in (11, 15, 21, 23, 25, 26):
        for row in range(3 if pack == 26 else 4):
            c = montage(f"r{pack}_pour_balls_into_vase", row)
            a = agent(c)
            steps = execute(a, pouring.pour(a, detect(c, True)))
            side = next(iter(steps[0].goals))
            signatures.append(side + trajectory_signature(steps, side))
    assert sha256("".join(signatures).encode()).hexdigest()[:16] == "297187bfc257649e"


@pytest.mark.parametrize("dx,dy", [(0, 0), (40, 0), (-40, 0), (0, -35)])
def test_displaced_spout(dx, dy):
    c = liquid()
    a, job, flow = agent(c), detect(c, False), copy(c)
    flow.rgb = c.rgb.copy()
    delta = np.array([dx, dy]) / 1000
    u, v = np.rint(c.project([*(job.dst + delta), job.z + 0.028])).astype(int)
    cv2.rectangle(flow.rgb, (u - 19, v - 6), (u, v + 6), (85, 10, 30), -1)
    steps = execute(a, pouring.pour(a, job), [c, flow])
    if dx or dy:
        assert [s.stay for s in steps if s.label == "pour" and s.stay] == [1, 46]
        trim = pouring._spout_trim(flow, c, job, steps, "left")
        assert np.linalg.norm(delta + trim) < np.linalg.norm(delta) / 2
    else:
        assert trajectory_signature(steps, "left") == "7df9fae6a4916765"


def r21(balls, row, column=0):
    name = "balls_into_vase" if balls else "liquid_into_cup"
    return montage(f"r21_pour_{name}", row, column)


@pytest.mark.parametrize(
    "row,cap,rim",
    [
        (0, (209, 80.5), (145, 97)),
        (1, (225, 93), (165.5, 94)),
        (2, (88, 81.5), (166.5, 105.5)),
    ],
    ids=["ep0-spots", "ep9-rack", "ep5-keyboard"],
)
def test_r21_random_foreground_pair(row, cap, rim):
    c = montage("r21_pour_liquid_into_cup_random", row)
    job = detect(c, False)
    # The old partial-pair fallback on the diamond table returned a
    # receiver at (56,84), outside the actual work area.
    for item, expected in ((job.obj, cap), (job.target, rim)):
        assert abs(item.xy[0]) < 0.22 and -0.18 < item.xy[1] < 0.05
        np.testing.assert_allclose(
            c.project([*item.xy, item.h]) / 2, expected, atol=1.1
        )
    assert 0.17 < job.obj.h < 0.22 and 0.019 < job.obj.l < 0.04
    assert 0.060 < job.z < 0.10 and 0.045 < job.target.l < 0.070
    check_motion(c, job, False, offset=(0.015, 0) if row == 1 else (0, 0))
    # Change the contrast without moving either vessel. When the cup
    # wall disappeared, the old fallback swapped the bottle and mug.
    for rgb in (cv2.GaussianBlur(c.rgb, (5, 5), 1.4), np.uint8(c.rgb * 0.85)):
        c.rgb = rgb
        changed = detect(c, False)
        for item, expected in ((changed.obj, cap), (changed.target, rim)):
            np.testing.assert_allclose(
                c.project([*item.xy, item.h]) / 2, expected, atol=1.5
            )


def test_back_row_pair_cannot_displace_foreground():
    c = liquid((130, 192, 195), (92, 43, 27))
    # Give the back row a genuine narrow-neck bottle and a high-contrast
    # cup. Color and geometry alone are insufficient to disambiguate.
    rear = np.array([0.197, 0.155])
    vessel(
        c, rear, [(0, 0.034), (0.09, 0.034), (0.12, 0.014), (0.18, 0.014)], WHITE, BLACK
    )
    vessel(c, np.array([-0.32, 0.09]), [(0, 0.031), (0.08, 0.031)], RED, WHITE)
    job = detect(c, False)
    assert np.linalg.norm(job.obj.xy - SRC) < 0.005
    assert np.linalg.norm(job.dst - DST) < 0.005


@pytest.mark.parametrize(
    "row,cap,rim",
    [
        (0, (122.5, 108.5), (152.5, 93)),
        (1, (100, 60.5), (163.8, 95.5)),
        (2, (74, 89), (159, 101.5)),
        (3, (209, 99.5), (146.5, 101.5)),
    ],
    ids=["ep0-success", "ep2-left", "ep9-left", "ep6-small"],
)
def test_r21_bottle_entry_and_cup(row, cap, rim):
    c = r21(False, row)
    job = detect(c, False)
    np.testing.assert_allclose(c.project([*job.obj.xy, job.obj.h]) / 2, cap, atol=1.2)
    np.testing.assert_allclose(c.project([*job.dst, job.z]) / 2, rim, atol=0.8)
    # In this calibration the old shadow-joined profiles measured 238 and
    # 257 mm on rows 1 and 2. Compare with the clean upright control.
    assert 0.175 < job.obj.h < 0.205
    offset = {1: (0, 0.015), 3: (0.015, 0)}.get(row, (0, 0))
    side, steps = check_motion(c, job, False, offset=offset)
    if row == 0:
        assert side == "right"
    if row == 3:
        assert job.z < 0.071
        after = r21(False, row, 3)
        before = pouring._cyan(c.rgb)
        assert pouring._spill_trim(c, before, job) is None
        correction = pouring._spill_trim(after, before, job)
        assert correction[0] > 0.003
    if row in (1, 2):
        assert side == "left"
    check_waist_entry(c, job, side, steps)


def check_waist_entry(c, job, side, steps, *, standoff=0.070):
    hold = agent(c).home.copy()
    for step in steps:
        if step.label == "lift bottle":
            break
        for label in interpolate(hold, step):
            q = hold[side + "_arm_joint_state"]
            wrist, rot = chain(q, c.robot[side])[-1]
            center = wrist + pouring.BOTTLE_REACH * rot[:, 0]
            delta = job.obj.xy - center[:2]
            if label != "pinch":
                assert hold[side + "_ee_joint_state"][0] == 1
            if label in ("above bottle", "side approach"):
                if label == "side approach":
                    assert np.linalg.norm(delta) >= standoff
                if center[2] < job.obj.h + 0.045:
                    assert np.linalg.norm(delta) >= 0.07
                continue
            assert 0.070 < center[2] < 0.078
            assert rot[1, 0] > 0.95
            assert abs(delta @ rot[:2, 1]) < 0.001
            if label == "pinch":
                assert np.linalg.norm(delta) < 0.0004


@pytest.mark.parametrize(
    "randomized,row,cap,rim",
    [
        (True, 0, (209.5, 80.5), (145, 97)),
        (True, 1, (224, 93), (165.5, 94)),
        (True, 2, (89, 82), (166.5, 105.5)),
        (False, 0, (124.5, 109.5), (152.5, 92.5)),
        (False, 1, (101, 61), (164, 95.5)),
        (False, 2, (75, 88.5), (159, 101.5)),
        (False, 3, (68, 84.5), (167.5, 103)),
    ],
    ids=[
        "spots-ep0",
        "diamonds-ep9",
        "blue-ep5",
        "wood-ep0",
        "wood-ep2",
        "wood-ep9",
        "wood-ep7",
    ],
)
def test_r25_cap_waist_and_spout(randomized, row, cap, rim):
    name = "r25_pour_liquid_into_cup" + ("_random" if randomized else "")
    c = montage(name, row)
    job = detect(c, False)
    # The dark band in the diamond scene used to win over the full
    # silhouette at (221.6, 97), shortening the measured lever by 18 mm.
    np.testing.assert_allclose(c.project([*job.obj.xy, job.obj.h]) / 2, cap, atol=1)
    np.testing.assert_allclose(c.project([*job.dst, job.z]) / 2, rim, atol=1)
    assert 0.175 < job.obj.h < 0.225
    assert 0.019 < job.obj.l < 0.040
    assert 0.060 < job.z < 0.100
    assert 0.045 < job.target.l < 0.070
    offset = (0.015, 0) if randomized else (0, 0.015)
    side, steps = check_motion(c, job, False, offset=offset if row == 1 else (0, 0))
    check_waist_entry(c, job, side, steps)


@pytest.mark.parametrize(
    "randomized,row,cap,rim",
    [
        (False, 0, (123, 109), (152.5, 92.5)),
        (False, 1, (100.5, 61.5), (164, 95.5)),
        (False, 2, (73, 87.5), (159, 101.5)),
        (False, 3, (69, 84), (167.5, 103)),
        (True, 0, (203.5, 113), (158, 99)),
        (True, 1, (209.5, 81), (145, 97)),
        (True, 2, (224, 93), (165.5, 94)),
        (True, 3, (215.5, 74.5), (149, 106)),
    ],
    ids=[
        "wood-ep0",
        "wood-ep2",
        "wood-ep9",
        "wood-ep7",
        "disk-ep6",
        "spots-ep0",
        "rack-ep9",
        "red-ep4",
    ],
)
def test_r26_liquid_pair_entry_and_pivot(randomized, row, cap, rim):
    name = (
        "r26_pour_liquid_into_cup_random"
        if randomized
        else "r26g7_pour_liquid_into_cup"
    )
    c = montage(name, row)
    job = detect(c, False)
    np.testing.assert_allclose(c.project([*job.obj.xy, job.obj.h]) / 2, cap, atol=1.3)
    np.testing.assert_allclose(c.project([*job.dst, job.z]) / 2, rim, atol=1)
    # Absolute 0190f3c pivot. Checking only against job.dst would miss
    # a shift in the cup estimate itself.
    ep0 = not randomized and row == 0
    baseline = [-0.0280264, 0.0552519] if ep0 else None
    offset = (0.015, 0) if randomized and row == 2 else (0, 0)
    side, steps = check_motion(c, job, False, baseline_xy=baseline, offset=offset)
    if randomized and row == 0:
        assert trajectory_signature(steps, side) == "43e3515ee11813c9"
    if ep0:
        assert side == "right"
        assert trajectory_signature(steps, side) == "8372fb0549b937d7"
    if not randomized and row:
        assert side == "left"
    if row:
        # On ep7 and random ep4 the unsplit descent bowed inward to
        # 83 and 101 mm respectively despite a 118 mm endpoint.
        check_waist_entry(c, job, side, steps, standoff=0.105 if row == 3 else 0.070)
    # Include scan and barrier costs. Blank wrist images preserve the
    # montage estimate. The bottle must be upright and released before
    # the liquid deadline even if the final reset is still under way.
    a = agent(c)
    c.wrists = {s: wrist(c, s, a.joints(s)) for s in c.robot}
    c.wrist_finger_mask = lambda side: c.mask

    def through_release():
        for step in pouring.pour(a, job):
            yield step
            if step is not None and step.label == "release":
                assert a.frames <= 400
                return

    scanned = execute(a, through_release())
    assert scanned[-1].label == "release"
    assert any(s.label == "inspect cap" for s in scanned)
    assert all(s.label != "cap parallax" for s in scanned)
    if row:
        assert side in scanned[-1].goals
    if randomized:
        assert job.obj.h > 0.145 and 0.042 < job.z < 0.12
        assert np.linalg.norm(job.obj.xy - job.dst) > 0.10
        # Keep the initial pose fixed. The disk competed with the shadowed
        # mug, the rack mug vanished under blur and the red table lost its
        # cup when brightened. Compare against the original bearings.
        for rgb in (
            cv2.GaussianBlur(c.rgb, (5, 5), 1.4),
            cv2.convertScaleAbs(c.rgb, alpha=1.12),
            np.uint8(c.rgb * 0.85),
        ):
            c.rgb = rgb
            changed = detect(c, False)
            np.testing.assert_allclose(
                c.project([*changed.dst, changed.z]) / 2, rim, atol=1.3
            )
            tip = changed.obj
            np.testing.assert_allclose(c.project([*tip.xy, tip.h]) / 2, cap, atol=1.6)


@pytest.mark.parametrize("row", range(4), ids=["ep0", "ep2", "ep9", "ep6"])
def test_r29_liquid_transfer(row, monkeypatch):
    c = montage("r29_pour_liquid_into_cup", row)
    if row == 2:
        # Reproduce the clipped wrist view's neck-band match. Recheck
        # the footprint before asking IK to reach the far-left bottle.
        head = detect(c, False).obj

        def band(c, a, bounds):
            return vessels._at_height(c, a, a.h - 0.067) if a.h > 0.14 else a

        monkeypatch.setattr(vessels, "_stereo", band)
    job = detect(c, False)
    offset = [(0, 0), (0, 0.015), (0, 0), (0.015, 0)][row]
    side, steps = check_motion(c, job, False, offset=offset)
    if row == 0:
        assert side == "right" and trajectory_signature(steps, side) == "dd32e4ef35940717"
    if row == 2:
        np.testing.assert_array_equal(job.obj.xy, head.xy)
        assert side == "left" and job.obj.xy[0] < -0.23
        check_waist_entry(c, job, side, steps)


@pytest.mark.parametrize("pack", ["r25", "r26g7"])
def test_left_bottle_behind_mug_survives_clutter_filter(pack):
    # Both ep2 logs ended at step zero. Force the clutter branch even
    # with JPEG outlines and check that the left bottle remains eligible.
    c = montage(f"{pack}_pour_liquid_into_cup", 1)
    for x, y in [(445, 125), (118, 150), (506, 188)]:
        cv2.rectangle(c.rgb, (x, y), (x + 38, y + 40), (33, 34, 39), -1)
    job = detect(c, False)
    assert job.obj.xy[0] < -0.15 and job.dst[0] > 0
    assert job.obj.xy[1] > 0.05
    a = agent(c)
    c.wrists = {s: wrist(c, s, a.joints(s)) for s in c.robot}
    c.wrist_finger_mask = lambda side: c.mask
    steps = execute(a, pouring.pour(a, job))
    assert steps[0].label == "inspect cup"
    assert [
        s.label for s in steps if s.label in ("pinch", "lift bottle", "release")
    ] == ["pinch", "lift bottle", "release"]
    rolls = [s for s in steps if s.label == "pour"]
    assert len(rolls) == 17 and all("left" in s.goals for s in rolls)
    assert sum(s.label == "right bottle" for s in steps) == 17
    assert steps[-1].label == "withdraw" and a.frames <= 400


def test_closed_jaws_open_in_place_before_bottle_approach():
    c = liquid()
    job = detect(c, False)
    a = agent(c)
    for side in c.robot:
        a.hold[side + "_ee_joint_state"] = np.zeros(1)
    steps = execute(a, pouring.pour(a, job))
    side = next(iter(steps[0].goals))
    q, grip = steps[0].goals[side]
    np.testing.assert_array_equal(q, a.home[side + "_arm_joint_state"])
    assert grip == 1 and steps[1].label == "above bottle"
    check_waist_entry(c, job, side, steps[1:])


def test_blue_on_blue_with_only_the_opening_visible():
    c = montage("r25_pour_liquid_into_cup_random", 2)
    # Suppress the outer wall and handle with nearby tabletop pixels.
    # Even without generic proposals the shaded inner rim must suffice.
    c.rgb[225:268, 300:370] = c.rgb[225:268, 275:276]
    c.rgb[196:225, 351:370] = c.rgb[196:225, 275:276]
    bottle, cup = vessels.bottle_pair(c, [], [])
    assert abs(cup.xy[0]) < 0.22 and -0.18 <= cup.xy[1] <= 0.02
    np.testing.assert_allclose(c.project([*bottle.xy, bottle.h]) / 2, (89, 82), atol=1)
    np.testing.assert_allclose(c.project([*cup.xy, cup.h]) / 2, (166.5, 105.5), atol=1)


@pytest.mark.parametrize("row", [1, 3], ids=["ep2", "ep7"])
def test_wood_bottle_and_one_unrelated_border_contour(row):
    c = montage("r25_pour_liquid_into_cup", row)
    clean = detect(c, False)
    # A distant extra contour used to exclude the left bottle, leaving
    # the shadow-joined silhouette with a height of 237 or 247 mm.
    cv2.rectangle(c.rgb, (445, 125), (483, 165), (33, 34, 39), -1)
    changed = detect(c, False)
    np.testing.assert_allclose(changed.obj.xy, clean.obj.xy, atol=0.005)
    assert abs(changed.obj.h - clean.obj.h) < 0.005


@pytest.mark.parametrize(
    "pack,row,lip,rim",
    [
        ("r25", 0, (167.5, 115.5), (79.5, 72)),
        ("r25", 1, (221, 126.5), (132, 100.5)),
        ("r25", 2, (127.5, 96.5), (183.5, 103.5)),
        ("r25", 3, (173.5, 109), (229, 89.5)),
        ("r26", 1, (221, 126.5), (132, 100.5)),
        ("r26", 2, (127.5, 96.5), (183.5, 103.5)),
    ],
)
def test_flush_rim_release(pack, row, lip, rim):
    c = montage(f"{pack}_pour_balls_into_vase", row)
    (job,) = plan(c, proposals(c), "pour balls")
    side, steps = check_motion(c, job, True)
    if pack == "r26":
        assert job.target.l < 0.064
        pauses = [s for s in steps if s.label == "pour" and s.stay]
        assert len(pauses) == 1
    np.testing.assert_allclose(c.project([*job.obj.xy, job.obj.h]) / 2, lip, atol=1)
    np.testing.assert_allclose(c.project([*job.dst, job.z]) / 2, rim, atol=1)
    assert 0.055 < job.obj.h < 0.085
    assert 0.055 < job.obj.l < 0.075
    # Test the swept fingertip boxes against the ring in the tool frame.
    # With the original waist height these intersected the white vase
    # by 4.5 mm when the lip was lowered to its new release plane.
    theta = np.arange(120) * np.pi / 60
    ring = (
        np.r_[job.dst, c.z + job.z]
        + job.target.l / 2 * np.c_[np.cos(theta), np.sin(theta), np.zeros(len(theta))]
    )
    hold = agent(c).home.copy()
    for step in steps:
        for label in interpolate(hold, step):
            if label not in ("pour", "right bottle"):
                continue
            p, rot = chain(hold[side + "_arm_joint_state"], c.robot[side])[-1]
            local = (ring - p) @ rot
            local[:, 1] = abs(local[:, 1])
            delta = abs(local - [0.137, job.obj.l / 2 + 0.003, 0])
            assert np.all(np.any(delta > [0.015, 0.005, 0.012], axis=1))


def test_r26_wide_vase_keeps_single_roll():
    # The broad-mouth winner is a timing control. Its JPEG fit has only
    # 59 mm of cup height and cannot establish fingertip clearance.
    c = montage("r26_pour_balls_into_vase", 0)
    (job,) = plan(c, proposals(c), "pour balls")
    side, steps = check_motion(c, job, True)
    assert job.target.l >= 0.064
    np.testing.assert_allclose(c.project([*job.dst, job.z]) / 2, (79.5, 72), atol=1)
    roll = [s for s in steps if s.label == "pour"]
    assert len(roll) == 32 and sum(s.stay for s in roll) == 34
    upright = steps[steps.index(roll[0]) - 1]
    start = chain(upright.goals[side][0], c.robot[side])[-1][1]
    angles = []
    for step in roll:
        rotation = chain(step.goals[side][0], c.robot[side])[-1][1]
        relative = start.T @ rotation
        angles.append(np.arctan2(relative[2, 1], relative[1, 1]))
    np.testing.assert_allclose(angles, np.linspace(0, angles[-1], 33)[1:], atol=1e-6)


@pytest.mark.parametrize("missed_opening", [0.0, 1.0])
def test_miss_opens_at_waist_before_any_lift(missed_opening):
    c = liquid(RED, WHITE)
    a = agent(c)
    apertures = iter([missed_opening, 0.75])
    a.aperture = lambda side: next(apertures)
    steps = execute(a, pouring.pour(a, detect(c, False)))
    labels = [step.label for step in steps]
    miss = labels.index("miss")
    assert labels[miss - 1] == "pinch"
    assert labels.count("lift bottle") == 1
    assert labels[: labels.index("lift bottle")].count("pinch") == 2
    side = next(iter(steps[miss].goals))
    np.testing.assert_allclose(
        steps[miss].goals[side][0], steps[miss - 1].goals[side][0]
    )
    assert steps[miss].goals[side][1] == 1
    assert a.frames < 400


@pytest.mark.parametrize(
    "surface", [WOOD, (46, 135, 171), (196, 45, 43), (186, 183, 180), (54, 36, 95)]
)
def test_short_blue_cup_with_parallax(surface):
    c = table(surface)
    src = np.array([0.147, -0.083])
    dst = np.array([-0.123, 0.012])
    vessel(c, src, [(0, 0.033), (0.088, 0.033), (0.116, 0.014)], WHITE, WHITE)
    vessel(c, src, [(0.116, 0.014), (0.19, 0.014)], (85, 18, 24), BLACK)
    vessel(c, dst, [(0, 0.024), (0.052, 0.025)], (21, 119, 175), (110, 182, 210))
    job = detect(c, False)
    assert abs(job.z - 0.052) < 0.004
    assert np.linalg.norm(job.dst - dst) < 0.003
    uv = c.project([*dst, 0.052])
    assert np.linalg.norm(c.xy(uv, 0.075) - dst) > 0.020
    check_motion(c, job, False)


@pytest.mark.parametrize(
    "row,rim",
    [(0, (222.5, 76.5)), (1, (132, 100.5)), (2, (188, 87.5)), (3, (88.5, 93))],
    ids=["ep2-black-success", "ep0-white", "ep9-black", "ep3-floral"],
)
def test_r21_vase_top_and_low_edge(row, rim):
    c = r21(True, row)
    (job,) = plan(c, proposals(c), "pour balls")
    check_motion(c, job, True)
    np.testing.assert_allclose(c.project([*job.dst, job.z]) / 2, rim, atol=1)
    assert 0.055 < job.obj.h < 0.085
    assert 0.025 < job.target.l < 0.080


@pytest.mark.parametrize(
    "row,rim",
    [(0, (79.5, 72)), (1, (132, 100.5)), (2, (183.5, 103.5)), (3, (80.5, 86))],
    ids=["ep1-success", "ep0-white", "ep8-floral", "ep7-teal"],
)
def test_r23_opening_and_release(row, rim):
    c = montage("r23_pour_balls_into_vase", row)
    (job,) = plan(c, proposals(c), "pour balls")
    check_motion(c, job, True)
    np.testing.assert_allclose(c.project([*job.dst, job.z]) / 2, rim, atol=0.8)
    assert 0.055 < job.obj.h < 0.085
    assert 0.025 < job.target.l < 0.080


def wrist(c, side, q):
    p, rot = chain(q, c.robot[side])[-1]
    view = table(WOOD)
    view.rgb.fill(100)
    view.org = p + rot @ WRIST_CAM_IN_EE
    view.R = np.column_stack((-rot[:, 1], -rot[:, 2], rot[:, 0]))
    view.P = np.array([[400, 0, 320], [0, 400, 240], [0, 0, 1]]) @ view.R.T
    view.inv = np.linalg.inv(view.P)
    return view


@pytest.mark.parametrize(
    "height,error,wrong_bearing",
    [
        (0.185, 0.030, False),
        (0.220, -0.030, False),
        (0.185, -0.015, True),
        (0.220, 0.015, True),
    ],
)
def test_wrist_corrects_lever_error(height, error, wrong_bearing):
    c = liquid(height=height)
    job = detect(c, False)
    true = replace(job.obj, xy=SRC, h=height, l=0.028)
    if wrong_bearing:
        # A neck band can give a plausible foot and the wrong tip ray.
        job.obj = replace(true, h=height + error)
    else:
        job.obj = vessels._at_height(c, true, height + error)
        assert np.linalg.norm(job.obj.xy - SRC) > 0.030
    a = agent(c)
    c.wrists = {s: wrist(c, s, a.joints(s)) for s in c.robot}
    c.wrist_finger_mask = lambda side: c.mask

    def render_scans():
        for step in pouring.pour(a, job):
            yield step
            if step is None or step.label not in (
                "inspect cup",
                "inspect cap",
                "cap parallax",
            ):
                continue
            side = next(iter(step.goals))
            view = wrist(c, side, a.joints(side))
            vessel(
                view, SRC, [(0, 0.033), (0.088, 0.033), (0.116, 0.014)], WHITE, WHITE
            )
            vessel(view, SRC, [(0.116, 0.014), (height, 0.014)], (85, 18, 24), BLACK)
            vessel(view, DST, [(0, 0.029), (0.083, 0.031)], WHITE, (145, 144, 143))
            a._camera = copy(c)
            a._camera.wrists = {**c.wrists, side: view}

    steps = execute(a, render_scans())
    assert [s.label for s in steps if s.label.startswith("inspect")] == [
        "inspect cup",
        "inspect cap",
    ]
    assert abs(job.obj.h - height) < 0.002
    if wrong_bearing:
        assert any(s.label == "cap parallax" for s in steps)
    assert np.linalg.norm(job.obj.xy - SRC) < 0.002
    assert a.frames < 400 and steps[-1].label == "withdraw"
    # Reconstruct the *rendered* cap, independent of the planner's estimate.
    hold = a.home.copy()
    for step in steps:
        for label in interpolate(hold, step):
            if label not in ("pinch", "pour", "right bottle"):
                continue
            side = next(iter(step.goals))
            p, rot = chain(hold[side + "_arm_joint_state"], c.robot[side])[-1]
            if label == "pinch":
                local = rot.T @ (np.r_[SRC, height] - p)
                axis = rot[2].copy()
            else:
                spout = p + rot @ local
                assert np.linalg.norm(spout[:2] - DST) < 0.003
                if (rot @ axis)[2] <= 0.1:
                    assert 0.025 < spout[2] - 0.083 < 0.035


@pytest.mark.parametrize("height", [0.052, 0.083])
def test_wrist_centers_small_cup_despite_wrong_height(height):
    profile = [(0, 0.024), (height, 0.025)]
    c = liquid(WHITE, WHITE, mug=profile)
    job = detect(c, False)
    # Preserve the correct head bearing while injecting a 12 mm height
    # error. The wrist has to recover the plane before the pickup.
    true = replace(job.target, xy=DST, h=height, l=0.050)
    job.target = vessels._at_height(c, true, height + 0.012)
    job.dst, job.z = job.target.xy, job.target.h
    assert np.linalg.norm(job.dst - DST) > 0.010
    a = agent(c)
    c.wrists = {s: wrist(c, s, a.joints(s)) for s in c.robot}
    c.wrist_finger_mask = lambda side: c.mask
    program = pouring.pour(a, job)

    def render_scan():
        scan = next(program)
        assert scan.label == "inspect cup"
        yield scan
        side = next(iter(scan.goals))
        view = wrist(c, side, a.joints(side))
        vessel(view, DST, profile, WHITE, (112, 112, 112))
        c.wrists[side] = view
        yield from program

    steps = execute(a, render_scan())
    assert abs(job.z - height) < 0.002
    assert np.linalg.norm(job.dst - DST) < 0.003
    assert steps[-1].label == "withdraw" and a.frames < 400
    # Follow the rendered bottle neck through the executed wrist frames.
    hold = a.home.copy()
    for step in steps:
        for label in interpolate(hold, step):
            if label not in ("pinch", "pour"):
                continue
            side = next(iter(step.goals))
            p, rot = chain(hold[side + "_arm_joint_state"], c.robot[side])[-1]
            if label == "pinch":
                local = rot.T @ (np.r_[SRC, 0.19] - p)
            else:
                assert np.linalg.norm((p + rot @ local)[:2] - DST) < 0.003


@pytest.mark.parametrize("height", [0.12, 0.17])
def test_wrist_scan_of_hidden_foot(height):
    # Same belly, different neck lengths. A head-only center projected
    # onto the nominal 145 mm plane misses both by more than 20 mm.
    c = table(WOOD)
    profile = [
        (0, 0.035),
        (0.04, 0.076),
        (0.084, 0.062),
        (height - 0.023, 0.028),
        (height, 0.029),
    ]
    vessel(c, SRC, [(0, 0.024), (0.071, 0.031)], (225, 212, 45), (169, 145, 25))
    vessel(c, DST, profile, WHITE, (127, 123, 116))
    a = agent(c)

    c.wrists = {s: wrist(c, s, a.joints(s)) for s in c.robot}
    c.wrist_finger_mask = lambda side: c.mask
    (job,) = plan(c, proposals(c), "pour balls")
    assert np.linalg.norm(job.dst - DST) > 0.020
    program = pouring.pour(a, job)

    def render_scan():
        for label in ("inspect vase", "vase parallax"):
            scan = next(program)
            assert scan.label == label
            yield scan
            side = next(iter(scan.goals))
            view = wrist(c, side, a.joints(side))
            vessel(view, DST, profile, WHITE, (127, 123, 116))
            c.wrists[side] = view
            assert next(program) is None
            yield None
        yield from program

    steps = execute(a, render_scan())
    assert abs(job.z - height) < 0.002
    assert np.linalg.norm(job.dst - DST) < 0.0025
    assert steps[-1].label == "withdraw"
    assert a.frames < 600
    # Check against the rendered source dimensions and receiver position,
    # independent of the parameters used to construct the trajectory.
    hold = a.home.copy()
    for step in steps:
        for label in interpolate(hold, step):
            if label not in ("pinch", "pour", "right bottle"):
                continue
            side = next(iter(step.goals))
            p, rot = chain(hold[side + "_arm_joint_state"], c.robot[side])[-1]
            grasp = p + 0.121 * rot[:, 0]
            if label == "pinch":
                local = rot.T @ (np.r_[SRC, 0.071] - grasp)
                start = rot
                continue
            up = (rot @ start.T)[:, 2]
            if up[2] < 0:
                gravity = up * up[2] - [0, 0, 1]
                edge = grasp + rot @ local + 0.031 * gravity / np.linalg.norm(gravity)
                assert np.linalg.norm(edge[:2] - DST) < 0.0025
                assert 0.001 < edge[2] - height <= 0.004
