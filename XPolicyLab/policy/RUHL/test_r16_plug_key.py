"""RGB, kinematic and contact-feedback probes for the charger and key.

The JPEG sheets lack calibration. Use them for image-space decisions and
test millimetres with rectified synthetic views. Propagate the object through
both grasps: a vertical wrist alone also passed with horizontal R16 ep8 pins.
"""

from dataclasses import replace
from math import pi
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from . import plug_key as policy
from .arm import WRIST_CAM_IN_EE, chain, unwrap
from .eyes import View
from .motion import clear_view, reset
from .skills import arms, direction
from .test_hl_c import SCOUTS, run, scene
from .test_r11_plug_key import opening, patch, rectangle, tip
from .vision import Item


def item(xy, w, length, h, yaw):
    return Item(np.array(xy), w, length, h, yaw, None, 1, None, 1)


def sheet(name):
    path = SCOUTS / (name + "_hw.jpg")
    if not path.exists():
        pytest.skip("untracked diagnostic sheet unavailable")
    return cv2.imread(str(path))[:, :, ::-1]


def crop(x, y, sx, sy, tag="r16"):
    rgb = sheet(tag + "_plug_in_charger")
    matrix = np.float32([[sx, 0, 112 - sx * x], [0, sy, 112 - sy * y]])
    return patch(cv2.warpAffine(rgb, matrix, (225, 225)))


def rollout(agent, program, feedback=None):
    steps = []

    def record():
        yield clear_view(agent)
        yield None
        for st in program:
            if st:
                steps.append(st)
            yield st
        if not agent.holding:
            yield reset(agent)

    def observe(n):
        if steps and feedback:
            feedback(steps[-1])

    labels, n = run(agent, record(), observe)
    return labels, n, steps


def at(steps, c, side, label):
    step = next(s for s in steps if s.label == label)
    return tip(c, side, step.goals[side][0])


def carried(steps, c, side, giver, axis):
    _, pick = at(steps, c, giver, "pinch shaft")
    _, offer = at(steps, c, giver, "handoff")
    _, take = at(steps, c, side, "take tool")
    return take.T @ offer @ pick.T @ np.r_[axis, 0]


@pytest.mark.parametrize(
    "x,y,sx,sy,tag",
    [
        (1440, 129, 0.46, 0.55, "r16"),
        (1759, 147, 0.50, 0.72, "r16"),
        (1439, 383, 0.60, 0.84, "r16"),
        (1760, 654, 0.55, 0.71, "r16"),
        (1440, 168, 0.53, 0.63, "r19"),
    ],
)
def test_usb_views_never_swap_axes(x, y, sx, sy, tag):
    case = item([-0.29, -0.045], 0.044, 0.056, 0.038, 0)
    _, c = scene()
    rgb = crop(x, y, sx, sy, tag)
    c.wrist_metric_patch = lambda *args: rgb
    found, pins = policy.charger_pose(c, "left", case)
    assert pins is None or abs(pins[0]) < 0.05
    assert abs(found.jaw) < 0.05


@pytest.mark.parametrize("tag", ["r16", "r23", "r24"])
def test_ep0_direct_route(tag):
    sheet(tag + "_plug_in_charger")
    a, c = scene(0, tag + "_plug_in_charger_hw")
    case, target, axis = policy.charger_scene(c)
    assert axis is None
    labels, n, steps = rollout(a, policy.plug_in_charger(a, c))
    # R16 baseline, FK controller steps (video frames have a different rate).
    assert n == 234 and labels[-3:] == ["release charger", "withdraw", "home"]
    assert "probe lip" not in labels
    assert labels.count("inspect prongs") == 2 and "realign" not in labels
    local = carried(steps, c, "right", "left", direction(case.jaw - pi / 2))
    point, frame = at(steps, c, "right", "release charger")
    np.testing.assert_allclose(frame @ local, [0, 0, -1], atol=1e-6)
    np.testing.assert_allclose(point[:2], target.xy, atol=1e-5)
    if tag == "r23":
        # Pre-change FK, using the same approximate montage calibration.
        pickup, grip = at(steps, c, "left", "pinch shaft")
        np.testing.assert_allclose(pickup, [-0.29903877, -0.06228882, 0.019], atol=1e-8)
        np.testing.assert_allclose(grip[:2, 1], [-0.99575196, 0.09207622], atol=1e-8)
        np.testing.assert_allclose(
            point, [0.21339615, -0.07557699, 0.07928065], atol=1e-8
        )
        np.testing.assert_allclose(frame[:2, 1], [-0.93005837, 0.36741179], atol=1e-8)
    if tag == "r24":
        pickup, grip = at(steps, c, "left", "pinch shaft")
        np.testing.assert_allclose(pickup, [-0.29889539, -0.06216596, 0.019], atol=1e-8)
        np.testing.assert_allclose(grip[:2, 1], [-0.99314731, 0.11686928], atol=1e-8)
        np.testing.assert_allclose(
            point, [0.21316350, -0.07535213, 0.07877293], atol=1e-8
        )
        np.testing.assert_allclose(frame[:2, 1], [-0.93005837, 0.36741179], atol=1e-8)


@pytest.mark.parametrize("jaw", [-0.44, -0.21, 0, 0.18, 0.46])
@pytest.mark.parametrize("yaw", [-0.62, -0.38, -0.286, 0, 0.24, 0.511, 0.68])
def test_r24_direct_controls(jaw, yaw):
    # Pre-change controller timing and rigid transforms for 35 direct grasps.
    a, c = scene()
    case = item([-0.28, -0.07], 0.043, 0.058, 0.038, jaw)
    target = item([0.18, -0.11], 0.052, 0.17, 0.031, yaw)
    labels, n, steps = rollout(a, policy.insert_tool(a, c, (case, target, None), False))
    assert n == (244 if yaw == -0.62 else 242)
    assert labels[-3:] == ["release charger", "withdraw", "home"]
    assert "retake case" not in labels and "realign" not in labels
    axis = direction(jaw - pi / 2)
    pickup, grip = at(steps, c, "left", "pinch shaft")
    np.testing.assert_allclose(
        pickup, [*(case.xy + case.l / 4 * axis), 0.019], atol=1e-9
    )
    assert abs(grip[:2, 1] @ axis) < 1e-9
    point, frame = at(steps, c, "right", "release charger")
    np.testing.assert_allclose(point, [*target.xy, 0.0745], atol=1e-9)
    local = carried(steps, c, "right", "left", axis)
    np.testing.assert_allclose(frame @ local, [0, 0, -1], atol=1e-9)


def r24_wrist(row, side):
    x = 1280 if side == "left" else 1600
    return sheet("r24_plug_in_charger")[240 * row : 240 * (row + 1), x : x + 320]


@pytest.mark.parametrize("row,port", [(0, True), (1, False), (2, True)])
def test_r24_no_sideways_evidence(row, port):
    case = item([0, 0], 0.044, 0.054, 0.038, 0)
    for side in ("left", "right"):
        sign = policy._held_blades(r24_wrist(row, side), case)
        assert sign in (None, 0)
        if port and side == "right":
            assert sign == 0


@pytest.mark.parametrize("side,sign", [("left", -1), ("right", 1)])
def test_r24_ep8_exposure_and_mirror(side, sign):
    case = item([0, 0], 0.044, 0.054, 0.038, 0)
    rgb = cv2.resize(r24_wrist(3, side), (640, 480))
    for gain in (0.90, 1.0, 1.10):
        view = cv2.convertScaleAbs(rgb, alpha=gain)
        assert policy._held_blades(view, case) == sign
        assert policy._held_blades(view[:, ::-1], case) == -sign


def test_r24_ep0_port_vetoes_conflicting_overhang():
    sheet("r24_plug_in_charger")
    a, c = scene(0, "r24_plug_in_charger_hw")
    original = rollout(a, policy.plug_in_charger(a, c))
    a, c = scene(0, "r24_plug_in_charger_hw")

    def feedback(st):
        if st.label == "clear shaft":
            # Deliberately supply contradictory evidence to isolate the veto.
            for side, row, sign in (("left", 3, 1), ("right", 0, -1)):
                view = c.wrists[side]
                view.rgb = r24_wrist(row, side)
                view.R = policy.rot(2, sign * pi / 2)

    labels, n, steps = rollout(a, policy.plug_in_charger(a, c), feedback)
    assert (labels, n) == original[:2]
    for before, after in zip(original[2], steps, strict=True):
        for side, (q, g) in before.goals.items():
            np.testing.assert_array_equal(after.goals[side][0], q)
            assert after.goals[side][1] == g


@pytest.mark.parametrize("views", [("left",), ("right",), ("left", "right")])
def test_r24_ep8_handoff(views):
    sheet("r24_plug_in_charger")
    a, c = scene(3, "r24_plug_in_charger_hw")
    case, target, _ = policy.charger_scene(c)
    # The uncalibrated head box includes the wall, putting the central
    # approach outside IK reach. Supply an outer pair on the same row.
    plate = patch(
        np.minimum(
            *[
                opening(False, target.jaw, d * direction(target.jaw))[0]
                for d in (0, 0.04)
            ]
        )
    )
    original = c.wrist_metric_patch
    c.wrist_metric_patch = lambda side, *args: (
        plate if side == "right" and args[-3] == 0.084 else original(side, *args)
    )

    def feedback(st):
        if st.label != "clear shaft":
            return
        for side in views:
            # The sheet lacks extrinsics. Image right maps to +Y for the
            # giver, -Y for the receiver, so both views must vote for -Y.
            sign = 1 if side == "left" else -1
            view = c.wrists[side]
            view.R = policy.rot(2, sign * pi / 2)
            view.rgb = r24_wrist(3, side)
            assert policy._held_blades(view.rgb, case) == -sign

    labels, n, steps = rollout(a, policy.plug_in_charger(a, c), feedback)
    assert n <= 400 and labels[-3:] == ["release charger", "withdraw", "home"]
    assert labels.count("retake case") == 1
    _, before = at(steps, c, "left", "retake case")
    retry = steps[labels.index("clear case") :]
    _, after = at(retry, c, "left", "pinch shaft")
    assert abs(before[:, 1] @ after[:, 1]) < 1e-9
    local = carried(retry, c, "right", "left", [0, -1])
    for st in retry:
        if st.label in ("seat tool", "release charger"):
            _, frame = tip(c, "right", st.goals["right"][0])
            np.testing.assert_allclose(frame @ local, [0, 0, -1], atol=1e-8)


@pytest.mark.parametrize(
    "source,strip,frames",
    [
        (-1, 1, (242, 242)),
        (1, -1, (234, 235)),
        (-1, -1, (338, 339)),
        (1, 1, (338, 338)),
    ],
)
@pytest.mark.parametrize("yaw", [-0.286, 0.511])
def test_direct_press_unchanged(source, strip, frames, yaw):
    # The transverse wrist scan costs one extra observation block on staged grasps.
    a, c = scene()
    case = item([source * 0.28, -0.07], 0.043, 0.058, 0.038, 0)
    target = item([strip * 0.18, -0.11], 0.052, 0.17, 0.031, yaw)
    side, giver = arms(c, target.xy, target.xy)
    labels, n, steps = rollout(a, policy.insert_tool(a, c, (case, target, None), False))
    assert n == frames[int(yaw > 0)]
    assert "realign" not in labels and "retake case" not in labels
    point, frame = at(steps, c, side, "release charger")
    np.testing.assert_allclose(point, [*target.xy, target.h + 0.75 * case.l], atol=1e-9)
    np.testing.assert_allclose(frame[:2, 1], -direction(yaw), atol=1e-9)
    local = carried(steps, c, side, giver, [0, -1])
    np.testing.assert_allclose(frame @ local, [0, 0, -1], atol=1e-9)


@pytest.mark.parametrize("row", [0, 3])
@pytest.mark.parametrize("left", [True, False])
def test_r23_held_blades(row, left):
    # LW 35% and RW 55% look from opposite sides, AFTER the original
    # scans. Map image right to +Y and -Y respectively at the handoff.
    boxes = {
        0: ((1440, 129, 0.46, 0.55), (1759, 147, 0.50, 0.72)),
        3: ((1465, 855, 0.45, 0.81), (1739, 862, 0.54, 1.10)),
    }
    wrist = crop(*boxes[row][0 if left else 1], tag="r23")
    a, c = scene(row, "r23_plug_in_charger_hw")
    case, target, prior = policy.charger_scene(c)
    assert prior is None
    # The uncalibrated head box includes the side wall. Use a nominal
    # top-plane size and a case-aligned crop for the image-space probe.
    if row == 3:
        case = replace(case, w=0.044, l=0.054)
    aligned = replace(case, jaw=0)
    camera = SimpleNamespace(wrist_metric_patch=lambda *args: wrist)
    found, pins = policy.charger_pose(camera, "left" if left else "right", aligned)
    if row == 3:
        expected = [-1 if left else 1, 0]
        np.testing.assert_allclose(policy._prongs(*wrist, aligned), expected)
        np.testing.assert_allclose(pins, expected)
        assert found.jaw == pytest.approx(-pi / 2)
    else:
        assert found.jaw == 0 and pins is None

    world = tuple(np.rot90(im, 1 if left else -1).copy() for im in wrist)
    original = c.wrist_metric_patch

    def feedback(st):
        if st.label == "clear shaft":
            c.wrist_metric_patch = lambda side, *args: (
                world if side == "left" else original(side, *args)
            )

    def program():
        return policy.insert_tool(a, c, (case, target, None), False)

    baseline = rollout(a, program())
    labels, n, steps = rollout(a, program(), feedback)
    assert labels.count("inspect prongs") == 2
    assert n <= 400 and labels[-3:] == ["release charger", "withdraw", "home"]
    if row == 0:
        assert (labels, n) == baseline[:2]
        for before, after in zip(baseline[2], steps, strict=True):
            for side, (q, g) in before.goals.items():
                np.testing.assert_array_equal(q, after.goals[side][0])
                assert g == after.goals[side][1]
        return
    assert "retake case" not in baseline[0] and labels.count("retake case") == 1
    _, old_grip = at(steps, c, "left", "retake case")
    start = next(i for i, st in enumerate(steps) if st.label == "clear case")
    _, grip = at(steps[start:], c, "left", "pinch shaft")
    assert abs(grip[:, 1] @ old_grip[:, 1]) < 1e-8
    local = carried(steps[start:], c, "right", "left", [0, -1])
    for st in steps:
        if st.label == "seat tool":
            _, frame = tip(c, "right", st.goals["right"][0])
            np.testing.assert_allclose(frame @ local, [0, 0, -1], atol=1e-6)


@pytest.mark.parametrize("tag", ["r16", "r23"])
def test_ep8_exposed_pair_changes_pickup_by_quarter_turn(tag):
    # RW 55%, normalized for perspective. The power strip in the background
    # can itself look like two long-axis glints to the original detector.
    wrist = crop(1739, 862, 0.75, 1.15, tag)
    a, c = scene(3, tag + "_plug_in_charger_hw")
    case, target, _ = policy.charger_scene(c)
    case = replace(case, jaw=0.0, w=0.062, l=0.064)
    original = c.wrist_metric_patch
    c.wrist_metric_patch = lambda side, *args: (
        wrist if side == "left" else original(side, *args)
    )
    found, pins = policy.charger_pose(c, "left", case)
    np.testing.assert_allclose(pins, [1, 0])
    assert found.jaw == pytest.approx(-pi / 2)
    assert (found.w, found.l) == (case.l, case.w)
    labels, n, steps = rollout(a, policy.insert_tool(a, c, (case, target, None), False))
    assert n < 400 and labels[-1] == "home"
    local = carried(steps, c, "right", "left", pins)
    for st in steps:
        if st.label == "seat tool":
            _, frame = tip(c, "right", st.goals["right"][0])
            np.testing.assert_allclose(frame @ local, [0, 0, -1], atol=1e-6)


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("yaw", [-0.62, 0.34])
def test_only_two_external_metal_blades_override_sign(sign, yaw):
    case = item([-0.25, -0.04], 0.043, 0.055, 0.038, yaw)
    rgb = np.full((225, 225, 3), (153, 92, 65), np.uint8)
    rectangle(rgb, [0, 0], [case.w, case.l], yaw, (168, 202, 210))
    axis, normal = sign * direction(yaw), direction(yaw + pi / 2)
    rectangle(rgb, [0, 0], [0.002, 0.009], yaw, (20, 20, 20))
    for i in (-1, 1):
        rectangle(
            rgb,
            0.028 * axis + i * 0.0065 * normal,
            [0.013, 0.003],
            yaw,
            (223, 225, 222),
        )
        pins = policy._prongs(*patch(rgb), case)
        if i == -1:
            assert pins is None
    np.testing.assert_allclose(pins, axis, atol=1e-6)


@pytest.mark.parametrize("tag", ["r16", "r23"])
def test_ep9_outer_straight_slots(tag):
    target = item([-0.19, -0.01], 0.05, 0.16, 0.031, 0)
    hits = []
    found = policy._opening(*crop(1489, 532, 1.31, 1.31, tag), target, False, hits)
    assert len(hits) == 3
    uv = [1489, 532] + (found.xy - target.xy) * [1500, -1500] / 1.31
    np.testing.assert_allclose(uv, [1489.5, 531.5], atol=0.6)
    assert abs(found.jaw) < np.deg2rad(1 if tag == "r16" else 1.5)


@pytest.mark.parametrize("yaw", [-0.286, 0.511])
def test_unevenly_lit_pair(yaw):
    target = item([0.18, -0.11], 0.052, 0.17, 0.031, yaw)
    rgb = np.full((253, 253, 3), 239, np.uint8)
    offset = np.array([0.0033, -0.0042])
    for i in (-1, 0, 1):
        xy = offset + i * 0.0066 * direction(yaw)
        rectangle(rgb, xy, [0.002, 0.008], yaw, (137,) * 3)
        rectangle(
            rgb, xy + 0.002 * direction(yaw + pi / 2), [0.002, 0.004], yaw, (17,) * 3
        )
    found = policy._opening(*patch(rgb), target, False)
    assert np.linalg.norm(found.xy - target.xy - offset) < 0.0005


def r24_plate(row, target):
    # Rotate the wrist image into the head bearing. The sheet has neither
    # metric scale nor stereo parallax, so use the observed straight rows.
    x, y, scale, bearing = (1578, 289, 1.50, 0.62) if row == 1 else (1489, 530, 1.31, 0)
    matrix = cv2.getRotationMatrix2D((x, y), np.rad2deg(target.jaw - bearing), scale)
    matrix[:, 2] += [126 - x, 126 - y]
    rgb = sheet("r24_plug_in_charger")
    return patch(cv2.warpAffine(rgb, matrix, (253, 253)))


@pytest.mark.parametrize(
    "row,limit,success",
    [
        (row, limit, success)
        for row, limit in [(1, 8), (2, 6)]
        for success in [*range(limit + 1), None]
    ],
)
def test_r24_ep7_ep9_center_and_grid(row, limit, success):
    sheet("r24_plug_in_charger")
    a, c = scene(row, "r24_plug_in_charger_hw")
    case, target, _ = policy.charger_scene(c)
    side = arms(c, target.xy, target.xy)[0]
    plate = r24_plate(row, target)
    hits, backups = [], []
    primary = policy._opening(*plate, target, False, hits, backups)
    center = policy._center_socket(c, target, primary, hits + backups)
    assert np.linalg.norm(center.xy - target.xy) < 0.001
    if row == 1:
        assert np.linalg.norm(primary.xy - target.xy) > 0.035
        assert center is backups[0]
    else:
        assert center is primary and len(hits) == 3
        # If only the skewed outer socket survived the second view, the
        # earlier central pair should still win over that reachable end.
        assert policy._center_socket(c, target, hits[1], hits) is center
    original = c.wrist_metric_patch
    c.wrist_metric_patch = lambda arm, *args: (
        plate if arm == side and args[-3] == 0.084 else original(arm, *args)
    )
    probes = []
    along = 0.0045 * direction(center.jaw)
    across = 0.0035 * direction(center.jaw + pi / 2)
    grid = [
        (0, 0),
        (1, 0),
        (-1, 0),
        (0, 1),
        (0, -1),
        (1, -1),
        (-1, -1),
        (-1, 1),
        (1, 1),
    ]

    def feedback(st):
        if st.label == "seat tool":
            i, j = grid[len(probes)]
            point, frame = tip(c, side, st.goals[side][0])
            assert st.goals[side][1] == 0 and frame[2, 0] < -0.99999
            np.testing.assert_allclose(
                point[:2], center.xy + i * along + j * across, atol=1e-6
            )
            assert point[2] == pytest.approx(center.h + 0.75 * case.l, abs=1e-6)
            if len(probes) != success:
                a.obs["state"][side + "_ee_pose"][:3] += [0.003, 0, 0.012]
            probes.append(point)

    labels, n, steps = rollout(a, policy.plug_in_charger(a, c), feedback)
    assert "carry" in labels and n <= 390
    assert len(probes) == 1 + (limit if success is None else success)
    if success is None:
        assert a.holding and "release charger" not in labels
    else:
        assert labels[-3:] == ["release charger", "withdraw", "home"]
        point, _ = at(steps, c, side, "release charger")
        np.testing.assert_allclose(point, probes[-1], atol=1e-6)
        for key, value in a.home.items():
            np.testing.assert_allclose(a.hold[key], value)


@pytest.mark.parametrize("tag,success", [("r16", 4), ("r23", 8)])
@pytest.mark.parametrize("row,yaw", [(1, -0.292), (2, 0.508)])
def test_ep1_ep9_grid_leaves_return_time(row, yaw, tag, success):
    sheet(tag + "_plug_in_charger")
    a, c = scene(row, tag + "_plug_in_charger_hw")
    target = policy.charger_scene(c)[1]
    assert abs(target.jaw - yaw) < np.deg2rad(2)
    presses = []

    def feedback(st):
        if st.label == "seat tool":
            ee = a.obs["state"]["left_ee_pose"]
            presses.append(ee[:3].copy())
            if len(presses) <= success:
                # Face contact deflects XY beyond the old 2 mm gate.
                ee[:3] += [0.003, 0, 0.012]

    labels, n, _ = rollout(a, policy.plug_in_charger(a, c), feedback)
    assert ("carry" in labels) == (row == 2)
    assert len(presses) == success + 1 and n <= 400
    np.testing.assert_allclose(presses[0][:2], target.xy, atol=1e-6)
    np.testing.assert_allclose(
        presses[1][:2] - presses[0][:2], 0.0035 * direction(target.jaw), atol=1e-6
    )
    assert labels[-3:] == ["release charger", "withdraw", "home"]
    for field, value in a.home.items():
        np.testing.assert_allclose(a.hold[field], value)


@pytest.mark.parametrize("yaw", [-0.286, 0.511])
def test_angled_plate_two_views(yaw):
    a, c = scene()
    case = item([-0.28, -0.07], 0.043, 0.058, 0.038, 0)
    target = item([0.18, -0.11], 0.052, 0.17, 0.031, yaw + 0.05)
    center = target.xy + 0.003 * direction(yaw) + 0.008 * direction(yaw + pi / 2)
    true = np.r_[center, c.z + 0.038]
    view = c.wrists["right"]
    original = c.wrist_metric_patch
    origins = iter(
        [
            np.r_[target.xy + i * 0.034 * direction(yaw) + [0, -0.048], c.z + 0.19]
            for i in (-1, 1)
        ]
    )

    def wrist(side, *args):
        if side == "left":
            return original(side, *args)
        org = next(origins)
        c.wrists[side] = SimpleNamespace(org=org, z=view.z)
        rgb = np.full((253, 253, 3), 245, np.uint8)
        for i in (-1, 0, 1):
            # Center pair only visible on second pass.
            if i == 0 and org[0] < target.xy[0]:
                continue
            xyz = true + np.r_[i * 0.043 * direction(yaw), 0]
            xy = org + (xyz - org) * ((c.z + target.h - org[2]) / (xyz[2] - org[2]))
            rgb = np.minimum(rgb, opening(False, yaw, xy[:2] - target.xy)[0])
        return patch(rgb)

    c.wrist_metric_patch = wrist
    hits = []
    scan = policy._scan(a, c, case, target, False, "right", "left", None, hits)
    run(a, scan)
    assert len(hits) == 3
    found = min(hits, key=lambda h: np.linalg.norm(h.xy - center))
    assert np.linalg.norm(found.xy - center) < 0.0006
    assert abs(found.h - 0.038) < 0.0008
    assert abs(found.jaw - yaw) < np.deg2rad(2)


@pytest.mark.parametrize("yaw", [-0.286, 0.511])
@pytest.mark.parametrize("success", [1, 2, 3, 4, 5, 6, 7, 8, None])
def test_pressure_search_both_strip_axes(yaw, success):
    a, c = scene()
    case = item([-0.28, -0.07], 0.043, 0.058, 0.038, 0)
    target = item([0.18, -0.11], 0.052, 0.17, 0.031, yaw)
    along, across = direction(yaw), direction(yaw + pi / 2)
    grid = [
        (0, 0),
        (1, 0),
        (1, 1),
        (0, 1),
        (-1, 1),
        (-1, 0),
        (-1, -1),
        (0, -1),
        (1, -1),
    ]
    probes = []

    def feedback(st):
        if st.label == "seat tool":
            assert st.goals["right"][1] == 0
            point, r = tip(c, "right", st.goals["right"][0])
            assert r[2, 0] < -0.99999
            i, j = grid[len(probes)]
            np.testing.assert_allclose(
                point[:2] - target.xy, 0.0035 * (i * along + j * across), atol=1e-6
            )
            assert point[2] == pytest.approx(target.h + 0.75 * case.l, abs=1e-6)
            if len(probes) != success:
                a.obs["state"]["right_ee_pose"][2] += 0.012
            probes.append(point)

    labels, n, steps = rollout(
        a, policy.insert_tool(a, c, (case, target, None), False), feedback
    )
    assert len(probes) == 1 + (success or 8)
    moves = [s for s in steps if s.label == "realign"]
    assert len(moves) == len(probes) - 1
    for st in moves:
        q, g = st.goals["right"]
        point, _ = tip(c, "right", q)
        assert g == 0 and point[2] == pytest.approx(probes[0][2] + 0.011, abs=1e-6)
    assert n < 400
    if success:
        point, _ = at(steps, c, "right", "release charger")
        np.testing.assert_allclose(point[:2], probes[-1][:2], atol=0.0001)
        assert labels[-3:] == ["release charger", "withdraw", "home"]
    else:
        assert "release charger" not in labels and a.holding


@pytest.mark.parametrize(
    "initial,residual,search,release",
    [
        (0.0, 0, False, True),
        (0.0049, 0, False, False),
        (0.005, 0.005, True, False),
        (0.009, 0.0011, True, False),  # Near depth, but only a 7.9 mm drop.
        (0.009, 0.001, True, True),
        (0.012, 0.004, True, False),  # Dropped 8 mm but still above depth.
    ],
)
def test_measured_charger_depth(initial, residual, search, release):
    a, c = scene()
    case = item([-0.28, -0.07], 0.043, 0.058, 0.038, 0)
    target = item([0.18, -0.11], 0.052, 0.17, 0.031, -0.38)
    stops = []

    def feedback(st):
        if st.label == "seat tool":
            ee = a.obs["state"]["right_ee_pose"]
            ee[2] += residual if stops else initial
            stops.append(ee[2])

    labels, _, _ = rollout(
        a, policy.insert_tool(a, c, (case, target, None), False), feedback
    )
    assert ("realign" in labels) == search
    assert ("release charger" in labels) == release
    assert a.holding != release


@pytest.mark.parametrize("row,uv", [(0, (191, 136)), (1, (118, 135)), (2, (123, 132))])
def test_r16_key_head_targets(row, uv):
    sheet("r16_insert_key")
    _, c = scene(row, "r16_insert_key_hw")
    key, slot, axis = policy.key_scene(c)
    assert axis[1] > 0.9 and key.xy[0] * slot.xy[0] < 0
    assert np.linalg.norm(c.project([*slot.xy, c.z + slot.h]) / 2 - uv) < 1.5


@pytest.mark.parametrize("row,x,y", [(1, 153, 99), (2, 160, 108)])
def test_r16_bow_in_receiver(row, x, y):
    rgb = sheet("r16_insert_key")[240 * row : 240 * (row + 1), 1280:1600]
    # Put the approximate projected bow near the center of the search crop.
    view = View(
        {
            "color": rgb,
            "intrinsic_matrix": [[160, 0, 158], [0, 160, 102], [0, 0, 1]],
            "extrinsic_matrix": [
                [0, 0, -1, 0],
                [1, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 0, 1],
            ],
        },
        np.zeros(3),
        0,
    )
    seen = policy._bow_position(view, np.array([0.12, 0, 0]))
    assert seen is not None
    assert np.linalg.norm(view.project(seen) - [x, y]) < 3


@pytest.mark.parametrize("yaw", [-1.1, 1.35])
def test_center_dark_bow_and_pinch_stem(yaw):
    a, c = scene()
    axis = direction(yaw)
    receiver = "left" if yaw < 0 else "right"
    key = item([0.165 if yaw < 0 else -0.165, -0.1], 0.016, 0.065, 0.01, yaw - pi / 2)
    rgb = np.full((245, 245, 3), (148, 81, 53), np.uint8)
    center = np.array([0.004, -0.003])
    rectangle(rgb, center + 0.005 * axis, [0.054, 0.005], yaw, (232, 229, 225), 2000)
    bow = center - 0.022 * axis
    cv2.circle(
        rgb, tuple(np.rint(122 + bow * [2000, -2000]).astype(int)), 20, (50, 48, 47), -1
    )
    c.wrist_metric_patch = lambda *args: patch(rgb)
    refined, blade = policy.shaft_center(c, "left", key, -direction(yaw + 0.1))
    assert blade @ axis > np.cos(np.deg2rad(2))
    assert abs(refined.w - 0.020) < 0.001
    assert np.linalg.norm(refined.xy - key.xy - center) < 0.001
    giver, path, ready, reach = policy.offer_plan(a, c, refined, blade, receiver, True)
    contact, frame = tip(c, giver, path[1])
    assert abs(frame[:2, 1] @ blade) < 1e-5
    assert contact[2] == pytest.approx(0.0115, abs=0.0001)
    np.testing.assert_allclose(contact[:2], key.xy + bow + 0.024 * axis, atol=0.001)
    assert reach == pytest.approx(0.054, abs=0.0015)
    offer, _ = tip(c, giver, path[-1])
    take, r = tip(c, receiver, ready[-1])
    np.testing.assert_allclose(take + 0.024 * r[:, 0], offer, atol=0.0001)


def lock(yaw, offset):
    rgb = np.full((125, 125, 3), (143, 84, 53), np.uint8)
    cv2.circle(rgb, (62, 62), 58, (99, 60, 38), -1)
    rectangle(rgb, offset, [0.017, 0.005], yaw, (15, 12, 11))
    return patch(rgb)


@pytest.mark.parametrize("yaw", [-1.46, -0.32, 0.22, 0.87])
def test_shaded_brown_lock(yaw):
    slot = item([0.14, -0.11], 0.005, 0.017, 0.046, yaw + 0.16)
    offset = np.array([0.005, -0.003])
    found = policy._opening(*lock(yaw, offset), slot, True)
    assert np.linalg.norm(found.xy - slot.xy - offset) < 0.0005
    assert abs(unwrap(found.jaw, yaw, pi) - yaw) < np.deg2rad(2)
    assert found.grasp_offset is None


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("fault", [None, "lip", "late lip", "blocked", "turn slip"])
def test_closed_loop_key(monkeypatch, sign, fault):
    a, c = scene()
    # Mirrored ep0/ep9 geometry. Only the last wrist observation supplies
    # the true slit direction and the few-mm correction to the head seed.
    key = item([sign * 0.15, -0.12], 0.020, 0.064, 0.010, sign * 0.2)
    slot = item([-sign * 0.15, -0.11], 0.005, 0.017, 0.046, 0.2)
    axis = direction(key.jaw + pi / 2)
    side, giver = arms(c, slot.xy, slot.xy)
    monkeypatch.setattr(policy, "key_scene", lambda camera: (key, slot, axis))
    yaw = 0.34
    offset = np.array([0.003, -0.004])
    probes = []

    def feedback(st):
        if st.label == "inspect keyhole":
            p, r = chain(st.goals[side][0], c.robot[side])[-1]
            np.testing.assert_allclose(
                (p + r @ WRIST_CAM_IN_EE)[:2], slot.xy, atol=0.0005
            )
            c.wrist_metric_patch = lambda *args: lock(yaw, offset)
        if st.label == "touch slit" and fault in ("lip", "blocked"):
            a.obs["state"][side + "_ee_pose"][2] += 0.004
        if st.label == "seat tool" and fault == "late lip" and not probes:
            a.obs["state"][side + "_ee_pose"][2] += 0.034
        if st.label == "probe lip":
            point, _ = tip(c, side, st.goals[side][0])
            probes.append(point[:2])
            if fault == "blocked" or len(probes) == 1:
                a.obs["state"][side + "_ee_pose"][2] += 0.003
        if st.label == "turn clockwise" and fault == "turn slip":
            a.obs["state"][side + "_ee_pose"][2] += 0.006

    labels, n, steps = rollout(a, policy.insert_key(a, c), feedback)
    assert n <= 300
    assert (
        labels.index("handoff")
        < labels.index("inspect keyhole")
        < labels.index("touch slit")
    )
    assert labels.index("take tool") < labels.index("handoff")
    local = carried(steps, c, side, giver, axis)
    edge = carried(steps, c, side, giver, [-axis[1], axis[0]])
    target = slot.xy + offset
    if fault == "blocked":
        assert len(probes) == 4
        assert "turn clockwise" not in labels and "release key" not in labels
        return
    if fault in ("lip", "late lip"):
        assert len(probes) == 2
        target -= 0.002 * direction(yaw + pi / 2)
    else:
        assert not probes
    heights = []
    turns = 0
    if fault == "late lip":
        steps = steps[
            next(i for i, st in enumerate(steps) if st.label == "clear opening") :
        ]
    for st in steps:
        if st.label not in ("seat tool", "turn clockwise", "release key"):
            continue
        point, frame = tip(c, side, st.goals[side][0])
        np.testing.assert_allclose(frame @ local, [0, 0, -1], atol=1e-5)
        np.testing.assert_allclose(point[:2], target, atol=0.0005)
        if st.label == "seat tool":
            heights.append(point[2])
        else:
            turns += st.label == "turn clockwise"
            assert abs(point[2] - heights[-1]) < 0.0001
        angle = yaw - turns * pi / 18
        assert abs((frame @ edge)[:2] @ direction(angle)) > np.cos(np.deg2rad(3))
    assert np.all(np.diff(heights) < 0) and turns == 6
    assert heights[-1] - 0.054 == pytest.approx(slot.h - 0.034, abs=0.0001)
    if fault == "turn slip":
        assert "release key" not in labels and a.holding
    else:
        assert labels[-3:] == ["release key", "clear key", "home"]
        assert steps[-2].goals[side][1] == 1


@pytest.mark.parametrize(
    "side,giver,yaw", [("left", "right", -0.36), ("right", "left", 0.26)]
)
@pytest.mark.parametrize("bite", [0.0, 0.045, 0.28])
def test_flat_key_transfer(side, giver, yaw, bite):
    """A thin face pinch can hold the bow. A blocked receiver must not turn."""
    a, c = scene()
    x = -0.15 if side == "left" else 0.15
    slit = replace(
        item([x, -0.19], 0.007, 0.018, 0.055, yaw),
        grasp_offset=-0.0055 * direction(yaw),
    )
    plan = policy._key_flat_plan(a, c, giver, side, slit, (1, -1), 0.056)
    assert plan is not None
    steps = []

    def program():
        for step in policy._key_flat_handoff(a, c, giver, side, slit, plan):
            if step:
                steps.append(step)
            yield step

    def feedback(n):
        for arm, gap in ((giver, 0.02), (side, bite)):
            key = arm + "_ee_joint_state"
            if a.hold[key][0] == 0:
                a.obs["state"][key] = np.array([gap])

    labels, _n = run(a, program(), feedback)
    if bite != 0.045:
        assert "handoff" not in labels and "touch slit" not in labels
        return
    assert labels.index("handoff") < labels.index("align tool")
    assert labels.count("turn clockwise") == 6
    _, donor = at(steps, c, giver, "handoff")
    _, receiver = at(steps, c, side, "take tool")
    entry, upright = at(steps, c, side, "align tool")
    carried_frame = upright @ receiver.T @ donor
    np.testing.assert_allclose(carried_frame[:, 2], [0, 0, -1], atol=1e-5)
    np.testing.assert_allclose(-carried_frame[:2, 1], direction(yaw), atol=1e-5)
    np.testing.assert_allclose(entry[:2], slit.xy + slit.grasp_offset, atol=0.0004)


def test_single_view_charger_parallax():
    camera = SimpleNamespace(org=np.array([0.08, -0.14, 0.189]), z=0.0)
    center = np.array([-0.002, -0.165])
    scale = (0.189 - 0.038) / (0.189 - 0.027)
    projected = camera.org[:2] + scale * (center - camera.org[:2])
    case = item(projected, 0.035 * scale, 0.0475 * scale, 0.038, 0.2)
    fitted = policy._single_case(case, camera)
    np.testing.assert_allclose(fitted.xy, center, atol=1e-6)
    assert fitted.h == pytest.approx(0.027)
    assert fitted.w == pytest.approx(0.035)
    for length in (0.034, 0.041, 0.053):
        clipped = replace(case, l=length)
        assert policy._single_case(clipped, camera) is clipped


@pytest.mark.parametrize("yaw", [-0.35, 0.28])
@pytest.mark.parametrize("slope", [-0.09, 0.06])
def test_watch_shaft_lean(yaw, slope):
    # The released hand looks across the vertical key. A uniformly
    # colored background is not evidence for a tilt correction.
    teeth = np.r_[direction(yaw), 0]
    frame = policy.R_downward(yaw + pi / 2)
    bow = np.array([0.04, -0.13, 0.135])
    lens = bow + [0.09, -0.18, 0.04]
    forward = bow - [0, 0, 0.035] - lens
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    transform = np.eye(4)
    transform[:3, 3] = lens
    transform[:3, :3] = np.column_stack((right, np.cross(right, forward), -forward))
    rgb = np.full((480, 640, 3), (137, 72, 49), np.uint8)
    view = View(
        {
            "intrinsic_matrix": [[399, 0, 320], [0, 399, 240], [0, 0, 1]],
            "extrinsic_matrix": transform,
            "color": rgb,
        },
        np.zeros(3),
        0,
    )
    assert policy._shaft_lean(view, bow, frame, teeth) is None
    down = frame[:, 0] * np.cos(slope) + teeth * np.sin(slope)
    normal = np.cross(down, lens - bow)
    normal /= np.linalg.norm(normal)
    for x0, x1, lo, hi in [(13, 56, -2.5, 2.5), (38, 42, 1, 12), (48, 52, 1, 12)]:
        vertices = np.array(
            [
                bow + 0.001 * (x * down + y * (normal if lo < 0 else teeth))
                for x, y in [(x0, lo), (x0, hi), (x1, hi), (x1, lo)]
            ]
        )
        uv = np.rint(view.project(vertices) * 16).astype(np.int32)
        cv2.fillConvexPoly(rgb, uv, (190, 193, 196), lineType=cv2.LINE_AA, shift=4)
    shift = policy._shaft_lean(view, bow, frame, teeth)
    assert shift == pytest.approx(-0.055 * slope, abs=0.0009)


@pytest.mark.parametrize("blocked", [False, True])
def test_angular_search_unloads_and_holds_pivot(blocked):
    a, c = scene()
    slit = replace(
        item([-0.16, -0.18], 0.007, 0.018, 0.055, -0.3),
        grasp_offset=-0.0055 * direction(-0.3),
    )
    plan = policy._key_flat_plan(a, c, "right", "left", slit, (1, -1), 0.056)
    target, path, height = plan[-3:]
    a.hold["left_arm_joint_state"] = path[0]
    steps = []

    def program():
        for step in policy._key_press(a, c, "left", target, path, height, 0.003):
            if step:
                steps.append(step)
            yield step

    def feedback(n):
        a.obs["state"]["left_ee_joint_state"] = np.array([0.066])
        if steps[-1].label == "touch slit" and (blocked or len(steps) == 2):
            a.obs["state"]["left_ee_pose"][2] += 0.0005

    labels, _ = run(a, program(), feedback)
    assert labels[:5] == [
        "realign",
        "touch slit",
        "clear opening",
        "realign",
        "touch slit",
    ]
    for step in steps:
        point, frame = tip(c, "left", step.goals["left"][0])
        np.testing.assert_allclose(point[:2], target.xy, atol=0.0004)
        if step.label == "turn clockwise":
            # The seated tool must retain the second approach tilt during the turn.
            assert frame[2, 0] == pytest.approx(-np.cos(0.005 / 0.055), abs=1e-5)
    if blocked:
        assert "seat tool" not in labels and "turn clockwise" not in labels
    else:
        assert labels.count("touch slit") == 2
        assert labels.count("turn clockwise") == 6
