"""RGB and kinematic probes. Ideal tracking cannot establish contact success.

R17 montage replay (nominal camera) found 6/5/2 rack tips in ep1/8/6.
The last scene lost the upper fork. All three sweeps reached commanded
waypoints but ep0/9/5 recorded grasp misses. Separate geometry from contact:
change just the incline, displace just the remaining objects between passes,
or inject an empty pinch. If these pass and objects still drop in simulation,
inspect aperture and tool pose during transfer before changing endpoints.
"""

from math import pi
from pathlib import Path

import cv2
import numpy as np
import pytest

from . import mugs_sweep as m
from .arm import TIP, chain
from .motion import clear_view, interpolate
from .test_engine import track
from .test_r10_prec_a import box, disc, scene

WOOD = (135, 78, 51)
BLUE = (37, 103, 146)
GREEN = (68, 144, 99)
YELLOW = (247, 223, 39)
CREAM = (222, 202, 158)
BLACK = (26, 23, 31)
WHITE = (247, 245, 237)
RACK = (228, 185, 110)
CENTER = np.array([0.016, 0.033])
MUGS = [
    (-0.261, -0.062, 0.42, CREAM),
    (0.229, -0.042, 2.6, BLACK),
    (-0.021, -0.162, 1.91, YELLOW),
]
HANG = "Hang all the mugs on the mug rack."
SWEEP = "Pick up the broom, hand it over to the right hand, then use the dustpan to sweep the blocks."


def surface(c, color):
    rng = np.random.default_rng(17)
    texture = rng.normal(0, 5, (*c.rgb.shape[:2], 1))
    c.rgb[:] = np.clip(texture + color, 0, 255)


def draw_rack(c, rise=0.036, yaw=-0.34):
    def line(p, q, w):
        uv = np.rint(c.project([p, q])).astype(int)
        cv2.line(c.rgb, uv[0], uv[1], RACK, w)

    disc(c, CENTER, 0.015, 0.061, RACK)
    line([*CENTER, c.z + 0.015], [*CENTER, c.z + 0.345], 13)
    hooks = []
    for z, bearing in ((0.158, yaw), (0.245, pi / 2 + yaw), (0.326, yaw)):
        for sign in (-1, 1):
            end = CENTER + sign * 0.092 * m.direction(bearing)
            line([*CENTER, c.z + z - rise], [*end, c.z + z], 5)
            hooks.append(np.r_[end, z])
    return np.array(hooks)


def mug(view, x, y, phi, color):
    xy = np.array([x, y])
    box(view, xy + 0.054 * m.direction(phi), 0.065, phi, 0.044, 0.014, color)
    disc(view, xy, 0.082, 0.041, color)
    disc(view, xy, 0.082, 0.035, tuple(int(v * 0.66) for v in color))


def hanging(color, objects=MUGS):
    a = scene(HANG)
    c = a.camera
    surface(c, color)
    hooks = draw_rack(c)
    for obj in objects:
        mug(c, *obj)
    box(c, np.array([0.36, -0.16]), 0.03, 0.2, 0.116, 0.032, (185, 55, 150))
    return a, hooks


@pytest.mark.parametrize("color", [WOOD, BLUE, GREEN, (221, 196, 128), (136, 118, 32)])
def test_tree_and_mugs(color):
    a, hooks = hanging(color)
    center, branches = m.rack(a.camera)
    np.testing.assert_allclose(center, CENTER, atol=0.007)
    found = np.array([np.r_[tip, z] for tip, _, z in branches])
    assert len(found) == 6
    errors = np.linalg.norm(found[:, None] - hooks, axis=2)
    assert errors.min(0).max() < 0.016
    detected = m.mugs(a.camera, center)
    assert len(detected) == 3
    for x, y, phi, _ in MUGS:
        obj = min(detected, key=lambda p: np.linalg.norm(p.xy - [x, y]))
        np.testing.assert_allclose(obj.xy, [x, y], atol=0.012)
        assert np.cos(obj.jaw - phi) > 0.86


@pytest.mark.parametrize("color", [WOOD, BLUE])
@pytest.mark.parametrize(
    "glaze,phi", [(YELLOW, pi), (CREAM, 0.75), (BLACK, -0.48), (WHITE, 1.7)]
)
def test_wrist_handle(color, glaze, phi):
    a = scene(HANG)
    c = a.camera
    xy = np.array([-0.19, -0.12])
    surface(c, color)
    mug(c, *xy, phi, glaze)
    obj = m.mugs(c, CENTER)[0]
    # Perturb the head estimate and reverse its handle prior.
    obj = m.replace(obj, xy=xy + [0.006, -0.005], jaw=phi + pi)
    view = c.wrists["left"]
    view.R[:] = np.diag([1, -1, -1])
    view.org[:] = [*xy, c.z + 0.264]
    view.P = view.K @ view.R.T
    view.inv = np.linalg.inv(view.P)
    c.wrist_finger_mask = lambda side: np.zeros(view.rgb.shape[:2], np.uint8)
    surface(view, color)
    mug(view, *xy, phi, glaze)
    updated = m.wrist_mug(c, "left", obj)
    np.testing.assert_allclose(updated.xy, xy, atol=0.0045)
    assert np.cos(updated.jaw - phi) > 0.94


def replay(a, program, observe=None):
    labels = []
    for step in program:
        if step is None:
            a.frames += 8 - a.frames % 8
            a.obs["state"].update(a.hold)
            track(a.obs, np.zeros(3))
            if observe:
                observe(a.camera, labels)
            continue
        for _ in interpolate(a.hold, step):
            a.frames += 1
        for side, (q, g) in step.goals.items():
            assert np.isfinite(q).all() and 0 <= g <= 1
            p, R = chain(q, a.camera.robot[side])[-1]
            labels.append((step.label, side, p + TIP * R[:, 0] - [0, 0, a.camera.z], R))
    for key, value in a.home.items():
        np.testing.assert_allclose(a.hold[key], value, atol=1e-6)
    return labels


def actions(a, fn):
    yield clear_view(a)
    yield None
    yield from fn(a, a.camera)


@pytest.mark.parametrize("color", [WOOD, BLUE])
@pytest.mark.parametrize("far", [False, True])
def test_loaded_loops(color, far):
    objects = [(-0.36, -0.10, 1.1, WHITE), *MUGS[1:]] if far else MUGS
    a, hooks = hanging(color, objects)
    c = a.camera
    center, branches, slope = m._rack_fit(c)
    ceramics = m.mugs(c, center)
    labels = replay(a, actions(a, m.hang_mugs))
    used = []
    bodies = []
    picks = []
    for label, _, point, R in labels:
        if label == "pinch rim":
            obj = min(ceramics, key=lambda b: np.linalg.norm(point[:2] - b.xy))
            picks.append(obj.xy)
            assert (point[:2] - obj.xy) @ m.direction(obj.jaw) < -0.025
            offset = R.T @ (
                np.r_[
                    obj.xy + (0.5 * obj.w + 0.017) * m.direction(obj.jaw), 0.54 * obj.h
                ]
                - point
            )
            body = R.T @ (np.r_[obj.xy, 0.54 * obj.h] - point)
        if label == "present loop":
            high = point + R @ offset
        if label == "center loop":
            loop = point + R @ offset
            errors = [np.linalg.norm(loop - np.r_[t, z]) for t, _, z in branches]
            used.append(np.argmin(errors))
            tip, axis, z = branches[used[-1]]
            assert high[2] >= z + 0.025
            assert (high[:2] - tip) @ axis > 0.025
            np.testing.assert_allclose(
                loop, np.r_[tip + 0.007 * axis, z + 0.007 * slope], atol=0.001
            )
            assert np.linalg.norm(hooks - loop, axis=1).min() < 0.013
        if label == "thread branch":
            threaded = point + R @ offset
            np.testing.assert_allclose(
                threaded, np.r_[tip - 0.035 * axis, z - 0.035 * slope], atol=0.001
            )
        if label == "load branch":
            loaded = point + R @ offset
            assert loaded[2] < threaded[2]
            bodies.append(point + R @ body)
        if label == "free rim":
            np.testing.assert_allclose(point + R @ offset, loaded, atol=0.001)
    for x, y, *_ in objects:
        assert min(np.linalg.norm(p - [x, y]) for p in picks) < 0.012
    assert len(set(used)) == len(bodies) == 3
    for i, p in enumerate(bodies):
        assert all(np.linalg.norm(p - q) > 0.10 for q in bodies[:i])
    assert a.frames <= 720


TOOL = (249, 229, 120)
CUBES = [
    (0.117, 0.019, WHITE),
    (0.188, -0.047, YELLOW),
    (0.233, 0.051, (34, 133, 225)),
    (0.147, -0.009, (243, 32, 167)),
]


def draw_tool(c, tail, yaw, pan):
    axis = m.direction(yaw)
    tail = np.array(tail)
    height = 0.041 if pan else 0.013
    box(c, tail + 0.075 * axis, height, yaw, 0.150, 0.023, TOOL)
    if pan:
        head = tail + 0.163 * axis
        disc(c, head, height, 0.072, TOOL)
        box(c, head + 0.039 * axis, height, yaw, 0.078, 0.144, TOOL)
    else:
        head = tail + 0.18 * axis + 0.013 * m.direction(yaw + pi / 2)
        box(c, head, height, yaw, 0.089, 0.046, TOOL)
    return tail + (0.04 if pan else 0.047) * axis


def cubes(c, group):
    for x, y, color in group:
        box(c, np.array([x, y]), 0.011, 0.41, 0.020, 0.020, color)


def sweeping(color, pan_yaw, brush_yaw, group=CUBES):
    a = scene(SWEEP)
    c = a.camera
    surface(c, color)
    pan = draw_tool(c, [-0.319, 0.042], pan_yaw, True)
    brush = draw_tool(c, [-0.045, -0.204], brush_yaw, False)
    cubes(c, group)
    box(c, np.array([0.395, 0.145]), 0.02, 0.67, 0.107, 0.048, (190, 39, 166))
    return a, pan, brush


@pytest.mark.parametrize("color", [WOOD, GREEN, BLUE])
@pytest.mark.parametrize("p,b", [(0.44, 0.83), (-0.54, 1.36), (0.05, 1.67)])
def test_tools(color, p, b):
    a, left, right = sweeping(color, p, b)
    pan, brush, group = m.sweep_scene(a.camera)
    for tool, grip, theta in [(pan, left, p), (brush, right, b)]:
        np.testing.assert_allclose(tool.grip, grip, atol=0.009)
        assert tool.axis @ m.direction(theta) > 0.97
    assert len(group) == len(CUBES)
    for x, y, _ in CUBES:
        assert min(np.linalg.norm(pt - [x, y]) for pt in group) < 0.006


@pytest.mark.parametrize("color", [WOOD, BLUE])
@pytest.mark.parametrize(
    "positions",
    [
        [(0.145, 0.08), (0.219, 0.087), (0.26, 0.115), (0.24, 0.026)],
        [(0.083, -0.023), (0.155, 0.043), (0.21, 0.01), (0.29, -0.017)],
        [(0.133, -0.049), (0.241, 0.084), (0.271, 0.017)],
    ],
    ids=["behind", "spread", "sparse"],
)
def test_closed_loop(color, positions):
    group = [(*p, shade) for p, (_, _, shade) in zip(positions, CUBES)]
    a, _, _ = sweeping(color, 0.44, 1.36, group)
    pan, brush, initial = m.sweep_scene(a.camera)
    assert len(initial) == len(positions)
    # Move one block to a new line, then leave a straggler at the entrance.
    moved = [
        [(0.26, 0.08), (0.17, 0.04)],
        [(0.213, -0.041)],
        [(min(x for x, _ in positions) - 0.032, 0.015)],
    ]

    def observe(c, labels):
        if labels[-1][0] == "inspect sweep":
            surface(c, color)
            k = sum(l == "raise brush" for l, *_ in labels)
            if k <= len(moved):
                cubes(c, [(*p, WHITE) for p in moved[k - 1]])

    labels = replay(a, actions(a, m.sweep_blocks), observe)
    grasp = next(R for l, s, _, R in labels if l == "grasp handle" and s == "right")
    local = grasp.T @ np.r_[brush.head - brush.grip, 0.0]
    blade = grasp.T @ np.r_[m.direction(brush.bearing), 0.0]
    pan_grasp = next(R for l, s, _, R in labels if l == "grasp handle" and s == "left")
    left, level = next((p, R) for l, _, p, R in labels if l == "set down")
    np.testing.assert_allclose((level @ pan_grasp.T)[2], [0, 0, 1], atol=0.001)
    mouth = left[:2] + m._working_offset(pan, 0) + [0.073, 0]
    np.testing.assert_allclose(mouth[1], np.mean(initial, axis=0)[1], atol=0.002)
    interior = mouth - [0.080, 0]
    k = 0
    for label, side, p, R in labels:
        if label == "lower bristles":
            candidates = np.asarray([positions, *moved][k])
            target = max(candidates, key=lambda pt: np.linalg.norm(pt - interior))
            outward = m.unit(target - interior)
            start = (p + R @ local)[:2]
            assert (start - target) @ outward >= 0.050
            assert abs((start - target) @ outward - 0.055) < 0.005
            previous = start
        if label in ("lower bristles", "sweep inward"):
            tip = p + R @ local
            assert abs(tip[2] - 0.012) < 0.001
            assert abs((R @ blade)[:2] @ outward) < 0.04
            assert abs((tip[:2] - target) @ (R @ blade)[:2]) < 0.004
            if label == "sweep inward":
                assert (tip[:2] - previous) @ outward < 0
                previous = tip[:2]
        if label == "raise brush":
            assert mouth[0] - previous[0] >= 0.060
            np.testing.assert_allclose(previous, interior, atol=0.002)
            k += 1
    assert k == 4
    released = {s: p for l, s, p, _ in labels if l == "release tool"}
    assert released["right"][0] - mouth[0] > 0.10
    np.testing.assert_allclose(released["left"], left, atol=0.001)
    assert 0.039 <= left[2] <= 0.041
    assert not a.mem["sweep_remaining"]
    assert a.frames <= 880


@pytest.mark.parametrize("row,count", [(0, 3), (1, 5), (2, 5)])
@pytest.mark.parametrize("task", ["hang_mugs", "sweep_blocks"])
def test_optional_diagnostic(task, row, count):
    # No camera metadata in these downsampled sheets. Check image locations
    # and action coverage only. Use the same nominal camera as synthetic tests.
    path = Path(__file__).resolve().parents[3] / "diag" / f"r17_{task}_hw.jpg"
    if not path.is_file():
        pytest.skip("local untracked montage unavailable")
    a = scene(HANG if task == "hang_mugs" else SWEEP)
    c = a.camera
    image = cv2.imread(str(path))[240 * row : 240 * (row + 1), :320, ::-1]
    c.rgb[:] = cv2.resize(image, (640, 480))
    if task == "hang_mugs":
        center, branches = m.rack(c)
        assert len(branches) >= 4
        # The lower tips are visible below the montage caption.
        marks = [[(114, 67), (161, 62)], [(103, 66), (147, 77)], [(176, 65), (224, 66)]]
        for (tip, _, z), pixel in zip(branches[:2], marks[row]):
            assert np.linalg.norm(c.project([*tip, c.z + z]) / 2 - pixel) < 8
        items = m.mugs(c, center)
        expected = [
            [(70, 96), (174, 136), (240, 100)],
            [(53, 132), (105, 152), (227, 125)],
            [(66, 100), (154, 119), (275, 118)],
        ][row]
        pixels = [c.project([*obj.xy, c.z + obj.h]) / 2 for obj in items]
        for uv in expected:
            assert min(np.linalg.norm(pt - uv) for pt in pixels) < 11
        labels = replay(a, actions(a, m.hang_mugs))
        assert sum(l == "thread branch" for l, *_ in labels) == 3
        assert a.frames <= 720
    else:
        pan, brush, group = m.sweep_scene(c)
        assert len(group) == count
        assert pan.item.w > brush.item.w
        assert abs(brush.bearing - m.angle(brush.axis)) < 0.40
        labels = replay(a, actions(a, m.sweep_blocks))
        assert sum(l == "lower bristles" for l, *_ in labels) == 5
        for label, _, _, R in labels:
            if label == "grasp handle":
                pickup = R
            elif label in ("set down", "lower bristles"):
                # Relative yaw may change, but the table normal must survive.
                np.testing.assert_allclose((R @ pickup.T)[2], [0, 0, 1], atol=0.003)
        assert a.frames <= 880
        # The actual last RGB in ep9 includes two touching yellow cubes
        # and two different colors immediately at the mouth.
        last = cv2.imread(str(path))[240 * row : 240 * (row + 1), 960:1280, ::-1]
        c.rgb[:] = cv2.resize(last, (640, 480))
        points = np.asarray(group)
        lip = np.array([points[:, 0].min() - 0.036, points[:, 1].mean()])
        mouth = m._mouth(c, lip)
        assert abs(mouth[0] - [0.103, 0.032, 0.095][row]) < 0.01
        outside = [
            p
            for p in m.blocks(c, mouth)
            if mouth[0] - 0.016 < p[0] < 0.32 and abs(p[1] - mouth[1]) < 0.14
        ]
        assert len(outside) == count


@pytest.mark.parametrize("misses", [1, 3])
def test_missed_wall_retries_before_loading(misses):
    a, _ = hanging(BLUE, [(-0.36, -0.10, 1.1, WHITE), *MUGS[1:]])
    feedback = iter([0.0, 0.08] * misses + [0.08] * (3 - misses))
    a.aperture = lambda side: next(feedback)
    moves = replay(a, actions(a, m.hang_mugs))
    labels = [l for l, *_ in moves]
    pinches = [p for l, _, p, _ in moves if l == "pinch rim"]
    for first, second in zip(pinches[: 2 * misses : 2], pinches[1 : 2 * misses : 2]):
        assert first[2] - second[2] > 0.005
    assert labels.count("miss") == misses
    assert labels.index("miss") < labels.index("thread branch")
    assert labels.count("thread branch") == 3
    # The fixed RGB frames never show a newly hanging mug.
    assert not a.mem.get("suspended")
    assert a.frames <= 720


@pytest.mark.parametrize("rise, yaw", [(0.025, -0.6), (0.046, 0.58)])
def test_rack_incline(rise, yaw):
    c = scene(HANG).camera
    surface(c, WOOD)
    hooks = draw_rack(c, rise, yaw)
    center, branches, slope = m._rack_fit(c)
    assert abs(slope - rise / 0.092) < 0.055
    np.testing.assert_allclose(center, CENTER, atol=0.005)
    for point in hooks:
        assert (
            min(np.linalg.norm(np.r_[tip, z] - point) for tip, _, z in branches) < 0.008
        )


def test_slipped_brush_reacquired():
    a, _, _ = sweeping(WOOD, 0.44, 1.36)
    feedback = iter([0.19, 0.0])
    a.aperture = lambda side: 0.18 if side == "left" else next(feedback, 0.18)

    def observe(c, labels):
        if labels[-1][0] == "home":
            surface(c, WOOD)
            draw_tool(c, [0.20, -0.23], 1.43, False)
            cubes(c, CUBES)
        if labels[-1][0] == "inspect sweep":
            surface(c, WOOD)

    labels = replay(a, actions(a, m.sweep_blocks), observe)
    grabs = [p for l, side, p, _ in labels if l == "grasp handle" and side == "right"]
    assert len(grabs) == 2
    np.testing.assert_allclose(grabs[1][:2], [0.207, -0.184], atol=0.007)
    steps = [l for l, *_ in labels]
    assert steps.index("miss") < steps.index("lower bristles")
    assert steps.count("lower bristles") == 1
    assert steps.count("release tool") == 2
    assert a.frames <= 880
