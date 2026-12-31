"""RGB and rigid-grasp probes. Offline FK cannot model friction or contact.

The supplied JPEG montages have no extrinsics, so their annotations are in
image space. Millimetre tests use known metric renders, including two views.
"""

from dataclasses import replace
from math import pi
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from . import plug_key as policy
from .arm import TIP, chain, unwrap
from .motion import clear_view, interpolate, reset
from .skills import arms, direction
from .test_hl_c import SCOUTS, run, scene


def patch(rgb):
    return rgb, np.full(rgb.shape[:2], 255, np.uint8)


def rectangle(rgb, xy, size, yaw, color, ppm=1500):
    center = len(rgb) // 2 + np.asarray(xy, float) * [ppm, -ppm]
    corners = cv2.boxPoints(
        (tuple(center), tuple(np.asarray(size) * ppm), -np.rad2deg(yaw))
    )
    cv2.fillConvexPoly(
        rgb,
        np.rint(corners * 256).astype(np.int32),
        color,
        lineType=cv2.LINE_AA,
        shift=8,
    )


def opening(key, yaw, offset):
    rgb = np.full((253, 253, 3), (165, 102, 71) if key else (241, 239, 236), np.uint8)
    if key:
        rectangle(rgb, offset, [0.017, 0.005], yaw, (20, 17, 14))
    else:
        for i in (-1, 0, 1):
            rectangle(
                rgb,
                offset + i * 0.0066 * direction(yaw),
                [0.002, 0.008],
                yaw,
                (105, 108, 107),
            )
        # A splayed pair closer to the head estimate must not win.
        for i in (-1, 1):
            rectangle(
                rgb,
                offset - 0.016 * direction(yaw + pi / 2) + i * 0.007 * direction(yaw),
                [0.002, 0.008],
                yaw + i * 0.56,
                (23, 23, 23),
            )
    return patch(rgb)


@pytest.mark.parametrize("yaw", [-1.49, -0.84, -0.11, 0, 0.37, 1.31])
@pytest.mark.parametrize("key", [True, False])
def test_metric_opening(yaw, key):
    _, c = scene()
    target = policy.key_scene(scene(10)[1])[1]
    target.jaw = yaw + 0.17
    offset = 0.014 * direction(yaw + pi / 2) + 0.005 * direction(yaw)
    c.wrist_metric_patch = lambda *args: opening(key, yaw, offset)
    found = policy.inspect(c, "right", target, key)
    assert np.linalg.norm(found.xy - target.xy - offset) < 0.001
    assert abs(unwrap(found.jaw, yaw, pi) - yaw) < np.deg2rad(2)


@pytest.mark.parametrize("key", [True, False])
def test_stereo_removes_plane_parallax(key):
    _, c = scene()
    target = policy.key_scene(scene(10)[1])[1]
    yaw = 0.29
    target.jaw = 0.21
    true = np.r_[target.xy + [0.004, 0.011], c.z + target.h - 0.009]
    views = []
    hits = []
    for sign in (-1, 1):
        org = np.r_[target.xy + [sign * 0.034, -0.048], c.z + target.h + 0.15]
        projected = org + (true - org) * (
            (c.z + target.h - org[2]) / (true[2] - org[2])
        )
        rgb, valid = opening(key, yaw, projected[:2] - target.xy)
        views.append(SimpleNamespace(org=org, z=c.z))
        hits.append(policy._opening(rgb, valid, target, key))
    recovered = policy._stereo(*hits, *views)
    assert np.linalg.norm(np.r_[recovered.xy, c.z + recovered.h] - true) < 0.001
    assert abs(recovered.jaw - yaw) < np.deg2rad(2)


def charger(yaw, sign, metal):
    rgb = np.full((225, 225, 3), (159, 101, 76), np.uint8)
    rectangle(rgb, [0, 0], [0.042, 0.054], yaw, (240, 239, 237))
    for i in (-1, 1):
        xy = sign * 0.034 * direction(yaw + pi / 2) + i * 0.0065 * direction(yaw)
        rectangle(rgb, xy, [0.0017, 0.012], yaw, (metal,) * 3)
    return patch(rgb)


@pytest.mark.parametrize("yaw", [-0.75, 0.22, 1.42])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("metal", [121, 240])
def test_prong_end(yaw, sign, metal):
    _, c = scene(8)
    item = policy.charger_scene(c)[0]
    item.jaw = yaw + 0.15
    c.wrist_metric_patch = lambda *args: charger(yaw, sign, metal)
    case, axis = policy.charger_pose(c, "left", item)
    assert np.linalg.norm(case.xy - item.xy) < 0.001
    assert axis is not None
    assert axis @ (sign * direction(yaw + pi / 2)) > np.cos(np.deg2rad(2))


def montage(task, x, y, scale, n=126):
    path = SCOUTS / f"final_{task}_hw.jpg"
    if not path.exists():
        pytest.skip("local seed-zero montage unavailable")
    rgb = cv2.imread(str(path))[:, :, ::-1]
    affine = cv2.getRotationMatrix2D((x, y), 0, scale)
    affine[:, 2] += [n - x, n - y]
    return patch(cv2.warpAffine(rgb, affine, (2 * n + 1,) * 2))


@pytest.mark.parametrize(
    "key,x,y,scale,center,angle",
    [
        (True, 1445, 446, 1.5, (1444.8, 446), 83),
        (False, 1481, 430, 1.94, (1481.5, 429), 3),
        (False, 1389, 651, 2.3, (1416, 657), -13),
    ],
)
def test_diagnostic_wrist_openings(key, x, y, scale, center, angle):
    # LW 35%, manually read long axis or outer-slit midpoints. Scale only
    # normalizes feature size. The montage is perspective-distorted.
    task = "insert_key" if key else "plug_in_charger"
    target = policy.key_scene(scene(10)[1])[1]
    target.jaw = pi / 2 if key else 0.0
    rgb, valid = montage(task, x, y, scale)
    found = policy._opening(rgb, valid, target, key)
    pixels = [x, y] + (found.xy - target.xy) * [1500, -1500] / scale
    assert np.linalg.norm(pixels - center) < 1
    assert abs(found.jaw - np.deg2rad(angle)) < np.deg2rad(2)
    if key:
        assert found.grasp_offset[1] < -0.003


def test_diagnostic_glints():
    _, c = scene(8)
    item = policy.charger_scene(c)[0]
    crop = montage("plug_in_charger", 1752, 86, 1.38, n=112)
    c.wrist_metric_patch = lambda *args: crop
    case, pins = policy.charger_pose(c, "right", item)
    assert pins[1] < -0.999
    assert abs(case.jaw) < np.deg2rad(2)


def tip(c, side, joints):
    p, r = chain(joints, c.robot[side])[-1]
    return p + TIP * r[:, 0] - [0, 0, c.z], r


def replay(row, key, sign=1, miss=False, stall=False):
    agent, c = scene(row)
    item, target, axis = (policy.key_scene if key else policy.charger_scene)(c)
    side, giver = arms(c, target.xy, target.xy)
    if not key:
        axis = sign * direction(item.jaw + pi / 2)
    events = []
    samples = []

    def record():
        yield clear_view(agent)
        yield None
        for step in policy.insert_tool(agent, c, (item, target, axis), key):
            if step is not None:
                events.append(step.label)
                hold = agent.hold.copy()
                for label in interpolate(hold, step):
                    samples.append(
                        (
                            label,
                            *(
                                tip(c, s, hold[s + "_arm_joint_state"])
                                for s in (giver, side)
                            ),
                        )
                    )
            yield step
        if not agent.holding:
            yield reset(agent)

    def observe(n):
        if miss and events[-1] == "lift tool" and "miss" not in events:
            agent.obs["state"][giver + "_ee_joint_state"] = np.zeros(1)
        if stall and events[-1] == "seat tool":
            agent.obs["state"][side + "_ee_pose"][2] += 0.009

    labels, n = run(agent, record(), lambda n: observe(n) if events else None)
    assert n <= (290 if key else 390)
    if stall:
        assert "turn clockwise" not in labels and "release charger" not in labels
        assert "realign" in labels
        return
    if miss:
        assert labels.count("pinch shaft") == 2
    assert (
        labels.index("take tool") < labels.index("handoff") < labels.index("seat tool")
    )
    # Transport the actual initial tool axis through BOTH grasp transforms.
    # A downward final gripper alone would also pass with sideways pins.
    pick = next(g for label, g, r in samples if label == "pinch shaft")
    offer, receive = next((g, r) for label, g, r in samples if label == "handoff")
    transform = offer[1] @ pick[1].T
    local_axis = receive[1].T @ transform @ np.r_[axis, 0]
    local_pair = receive[1].T @ transform @ [-axis[1], axis[0], 0]
    edge = np.r_[item.xy + axis * item.l / 2, pick[0][2]]
    offset = receive[1].T @ (offer[0] + transform @ (edge - pick[0]) - receive[0])
    contacts = []
    turns = []
    for label, _, (p, r) in samples:
        end = p + r @ offset
        if (
            label in ("pitch tool", "align tool")
            and np.linalg.norm(end[:2] - target.xy) < 0.050
        ):
            assert end[2] > target.h
        if label not in ("seat tool", "turn clockwise", "release charger"):
            continue
        np.testing.assert_allclose(r @ local_axis, [0, 0, -1], atol=1e-5)
        assert np.linalg.norm(end[:2] - target.xy) < 0.001
        bearing = np.arctan2(*(r @ local_pair)[:2][::-1])
        angle = unwrap(bearing, target.jaw, pi) - target.jaw
        if label == "turn clockwise":
            turns.append(angle)
            assert abs(end[2] - contacts[-1]) < 0.0001
        else:
            assert abs(angle) < np.deg2rad(2)
            contacts.append(end[2])
    assert np.max(np.diff(contacts)) < 0.00001
    if key:
        assert contacts[-1] < target.h - 0.025
        assert np.all(np.diff(turns) <= 0)
        assert turns[-1] == pytest.approx(-pi / 3, abs=0.001)
        assert labels[-1] == "turn clockwise" and agent.holding
    else:
        assert contacts[-1] == pytest.approx(target.h, abs=0.001)
        assert labels.index("release charger") < labels.index("withdraw")
        assert labels[-1] == "home"
        for name, value in agent.home.items():
            np.testing.assert_allclose(agent.hold[name], value)


@pytest.mark.parametrize("row", [10, 11])
@pytest.mark.parametrize("miss", [False, True])
def test_key_insert_turn_and_hold(row, miss):
    replay(row, True, miss=miss)


@pytest.mark.parametrize("row", [8, 9])
@pytest.mark.parametrize("sign", [-1, 1])
def test_charger_insert_release_and_home(row, sign):
    replay(row, False, sign)


@pytest.mark.parametrize("key", [True, False])
def test_stall_never_turns_or_releases(key):
    replay(10 if key else 8, key, stall=True)


@pytest.mark.parametrize("sign", [-1, 1])
def test_shaft_and_tooth_side(sign):
    _, c = scene(10)
    key, slot, _ = policy.key_scene(c)
    rgb = np.full((245, 245, 3), (149, 77, 60), np.uint8)
    metal = (227, 219, 211)
    rectangle(rgb, [0.003, 0.004], [0.061, 0.005], 0, metal, 2000)
    cv2.circle(rgb, (81, 114), 18, metal, -1)
    rectangle(rgb, [0.029, 0.004 + sign * 0.005], [0.008, 0.008], 0, metal, 2000)
    c.wrist_metric_patch = lambda *args: patch(rgb)
    refined, axis = policy.shaft_center(c, "left", key, direction(0.07))
    assert abs((refined.xy - key.xy)[1] - 0.004) < 0.001
    assert axis[0] > np.cos(np.deg2rad(2))
    bulb = 0.004 * direction(slot.jaw)
    aligned, directed = policy._align_key(
        refined, axis, replace(slot, grasp_offset=bulb)
    )
    assert directed
    assert sign * direction(aligned.jaw) @ bulb < 0
    np.testing.assert_allclose(aligned.xy, slot.xy + bulb)


@pytest.mark.parametrize("initial_sign", [-1, 1])
def test_diagnostic_silver_stem(initial_sign):
    _, c = scene(11)
    item = policy.key_scene(c)[0]
    crop = montage("insert_key", 1788, 305, 3.05)
    c.wrist_metric_patch = lambda *args: crop
    fitted, axis = policy.shaft_center(c, "right", item, initial_sign * direction(1.84))
    # The straight stem runs from approximately (1792,315) to (1785,296).
    assert axis @ direction(np.deg2rad(110)) > np.cos(np.deg2rad(2))
    normal = np.array([-axis[1], axis[0]])
    assert abs((fitted.xy - item.xy) @ normal) * 2000 / 3.05 < 1
    assert fitted.grasp_offset @ normal > 0


def test_extended_lift_and_signed_bow():
    agent, c = scene(10)
    item, slot, axis = policy.key_scene(c)
    item.xy = np.array([-0.106, -0.001])
    item.grasp_offset = np.array([-axis[1], axis[0]])
    slot.grasp_offset = -0.004 * direction(slot.jaw)
    labels, n = run(agent, policy.insert_tool(agent, c, (item, slot, axis), True))
    assert n <= 290 and labels[-1] == "turn clockwise"
    p, r = tip(c, "right", agent.joints("right"))
    np.testing.assert_allclose(p[:2], slot.xy + slot.grasp_offset, atol=0.0005)
    assert r[:2, 1] @ direction(slot.jaw - pi / 3) > 0.999


def test_no_match_for_splayed_slots_or_a_single_pin():
    _, c = scene(8)
    case, target, _ = policy.charger_scene(c)
    rgb = np.full((253, 253, 3), 230, np.uint8)
    for i in (-1, 1):
        rectangle(rgb, [i * 0.007, 0], [0.002, 0.008], i * 0.5, (30, 30, 30))
    assert policy._opening(*patch(rgb), target, False) is None
    rgb, valid = charger(0, 1, 240)
    rgb[:70, :112] = [159, 101, 76]
    assert policy._prongs(rgb, valid, replace(case, jaw=0, l=0.054)) is None


def test_reverse_receiver_at_wrist_stop():
    agent, c = scene(11)
    item, slot, axis = policy.key_scene(c)
    # At this bearing the left wrist would cross its roll stop during turn.
    item.grasp_offset = np.array([-axis[1], axis[0]])
    slot.grasp_offset = -0.004 * direction(slot.jaw)
    steps = {}

    def record():
        for step in policy.insert_tool(agent, c, (item, slot, axis), True):
            if step is not None:
                steps[step.label] = step
            yield step

    labels, n = run(agent, record())
    assert labels[-1] == "turn clockwise" and n <= 290
    take = tip(c, "left", steps["take tool"].goals["left"][0])[1]
    assert take[2, 2] < -0.999
    p, r = tip(c, "left", agent.joints("left"))
    np.testing.assert_allclose(p[:2], slot.xy + slot.grasp_offset, atol=0.0005)
    assert -r[:2, 1] @ direction(slot.jaw - pi / 3) > 0.999


def test_same_side_staging_includes_home():
    agent, c = scene(8)
    item, target, _ = policy.charger_scene(c)
    item.xy[0] *= -1

    def task():
        yield clear_view(agent)
        yield None
        yield from policy.insert_tool(agent, c, (item, target, None), False)
        yield reset(agent)

    labels, n = run(agent, task())
    assert (
        labels.index("carry")
        < labels.index("handoff")
        < labels.index("release charger")
    )
    assert n <= 390


def r11_scene(task, row):
    stem = f"r11_{task}_hw"
    if not (SCOUTS / (stem + ".jpg")).exists():
        pytest.skip("Round 11 diagnostic montage unavailable")
    return scene(row, stem)


@pytest.mark.parametrize(
    "row,slot", [(0, (191, 136)), (1, (118, 135)), (2, (123, 132))]
)
def test_r11_keyhole_avoids_shadow(row, slot):
    _, c = r11_scene("insert_key", row)
    item, target, axis = policy.key_scene(c)
    assert axis[1] > 0.9 and item.l > 0.05
    # In ep9 the original size-only choice was (130, 145) on the rim.
    uv = c.project([*target.xy, c.z + target.h]) / 2
    assert np.linalg.norm(uv - slot) < 1.5


@pytest.mark.parametrize(
    "x,y,scale,angle,count",
    [(1800, 445, 1.24, 0.42, 2), (1489, 531, 1.35, 0.0, 3), (1545, 793, 1.5, 0.62, 2)],
)
def test_r11_wrist_socket_alternatives(x, y, scale, angle, count):
    _, c = r11_scene("plug_in_charger", 0)
    target = replace(policy.charger_scene(c)[1], jaw=angle)
    rgb = cv2.imread(str(SCOUTS / "r11_plug_in_charger_hw.jpg"))[:, :, ::-1]
    affine = cv2.getRotationMatrix2D((x, y), 0, scale)
    affine[:, 2] += [126 - x, 126 - y]
    crop = cv2.warpAffine(rgb, affine, (253, 253))
    hits = []
    hit = policy._opening(*patch(crop), target, False, hits)
    assert len(hits) == count
    assert np.linalg.norm(hit.xy - target.xy) < 0.001
    assert all(abs(a.jaw - angle) < 0.07 for a in hits)


def test_reach_boundary_switches_to_observed_socket():
    a, c = scene(8)
    item, target, _ = policy.charger_scene(c)
    target = replace(target, xy=np.array([0.235, 0.031]), jaw=0.76)
    assert policy.insertion_path(c, "right", target, 0.079, False, np.zeros(6)) is None
    offset = -0.047 * direction(target.jaw)
    rgb = np.minimum(
        opening(False, target.jaw, np.zeros(2))[0],
        opening(False, target.jaw, offset)[0],
    )
    original = c.wrist_metric_patch
    c.wrist_metric_patch = lambda side, *args: (
        patch(rgb) if side == "right" else original(side, *args)
    )
    steps = {}

    def record():
        yield clear_view(a)
        yield None
        for st in policy.insert_tool(
            a, c, (item, target, direction(item.jaw - pi / 2)), False
        ):
            if st:
                steps[st.label] = st
            yield st
        yield reset(a)

    labels, n = run(a, record())
    assert labels[-3:] == ["release charger", "withdraw", "home"] and n <= 380
    p, _ = tip(c, "right", steps["release charger"].goals["right"][0])
    np.testing.assert_allclose(p[:2], target.xy + offset, atol=0.001)


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize(
    "row,fault",
    [
        (0, None),
        (1, None),
        (1, "clear shaft"),
        (2, "clear shaft"),
        (3, "clear shaft"),
        (2, None),
        (3, None),
        (2, "obstructed"),
        (3, "obstructed"),
        (2, "empty"),
        (3, "empty"),
    ],
)
def test_r11_charger_handoff(row, sign, fault):
    # ep0 success control, ep2 opposite sides, ep9/ep7 both left/right.
    # Save head estimates in metres/radians so these motion tests also run
    # without the untracked montage. The wrist tests use the actual crops.
    a, c = scene(8)
    item, strip, _ = policy.charger_scene(c)
    x, y, angle, length, width, tx, ty, yaw = [
        (-0.29692, -0.04685, -0.12608, 0.06451, 0.04873, 0.21310, -0.07553, -0.37418),
        (-0.43345, -0.00255, 0.22089, 0.05640, 0.03864, 0.30172, -0.08717, 0.49546),
        (-0.38883, -0.01905, -0.29987, 0.06391, 0.04297, -0.18652, -0.01090, 0.49672),
        (0.24741, -0.10420, -0.17807, 0.05825, 0.04753, 0.15913, -0.03857, 0.52606),
    ][row]
    item = replace(item, xy=np.array([x, y]), l=length, w=width, jaw=angle)
    strip = replace(strip, xy=np.array([tx, ty]), jaw=yaw)
    side, giver = arms(c, strip.xy, strip.xy)
    axis = sign * direction(item.jaw + pi / 2)
    events = []
    recovery = {}
    fallen_jaw = pi / 2 - (0, 0, 0.30, 0.67)[row]
    pin_sign = 1 if side == "right" else -1

    def record():
        yield clear_view(a)
        yield None
        for st in policy.insert_tool(a, c, (item, strip, axis), False):
            if st:
                events.append(st.label)
                if st.label in ("recover case", "release charger"):
                    recovery[st.label] = tip(c, side, st.goals[side][0])
            yield st
        if not a.holding:
            yield reset(a)

    def observe(n):
        if not events:
            return
        if events[-1] == "take tool":
            a.obs["state"][giver + "_ee_joint_state"] = np.array([0.47])
            gap = 0.47
            if events.count("take tool") == 1:
                gap = {"obstructed": 0.62, "empty": 0.0}.get(fault, gap)
            a.obs["state"][side + "_ee_joint_state"] = np.array([gap])
        if (
            events[-1] == "clear shaft"
            and fault == "clear shaft"
            and events.count(fault) == 1
        ):
            a.obs["state"][side + "_ee_joint_state"] = np.zeros(1)
        if events[-1] == "look for case":
            c.wrist_metric_patch = lambda *args: charger(fallen_jaw, pin_sign, 125)
        if events[-1] in ("release charger", "withdraw"):
            c.wrist_metric_patch = lambda *args: patch(
                np.full((67, 67, 3), 213, np.uint8)
            )

    labels, steps = run(a, record(), observe)
    assert ("carry" in labels) == (row >= 2)
    assert labels[-3:] == ["release charger", "withdraw", "home"]
    assert steps <= 380
    assert a.mem["charger_stable"]
    if fault == "clear shaft":
        assert labels.index("look for case") < labels.index("recover case")
        # Propagate the actual table pin axis through the tilted re-grasp.
        _, start = recovery["recover case"]
        p, end = recovery["release charger"]
        blade = np.r_[pin_sign * direction(fallen_jaw + pi / 2), 0]
        assert (end @ start.T @ blade)[2] < -0.999
        np.testing.assert_allclose(p, [*strip.xy, strip.h + 0.7 * 0.054], atol=0.001)
    elif fault:
        assert labels.index("adjust bite") < labels.index("handoff")
        assert labels.count("take tool") == 2
    else:
        # Baseline FK counts on these exact head images, both pin directions.
        assert steps == [(234, 258), (233, 249), (361, 353), (351, 359)][row][sign > 0]
    for name, value in a.home.items():
        np.testing.assert_allclose(a.hold[name], value)


@pytest.mark.parametrize("yaw", [-1.16, 0.83])
def test_wrist_refits_rotated_silver_key_after_miss(yaw):
    _, c = scene(10)
    key, _, _ = policy.key_scene(c)
    rgb = np.full((245, 245, 3), (142, 83, 52), np.uint8)
    center = np.array([0.006, -0.005])
    blade, normal = direction(yaw), direction(yaw + pi / 2)
    metal = (218, 218, 221)
    rectangle(rgb, center + 0.005 * blade, [0.054, 0.004], yaw, metal, 2000)
    rectangle(
        rgb, center + 0.028 * blade + 0.004 * normal, [0.007, 0.009], yaw, metal, 2000
    )
    bow = np.rint(122 + (center - 0.022 * blade) * [2000, -2000]).astype(int)
    cv2.circle(rgb, tuple(bow), 20, metal, -1)
    cv2.circle(rgb, tuple(bow), 6, (136, 71, 48), -1)
    c.wrist_metric_patch = lambda *args: patch(rgb)
    fitted, axis = policy.shaft_center(c, "left", key, direction(pi))
    assert axis @ blade > np.cos(np.deg2rad(2))
    assert np.linalg.norm(fitted.xy - key.xy - center) < 0.001
    assert fitted.grasp_offset @ normal > 0.99


@pytest.mark.parametrize("row", [10, 11])
@pytest.mark.parametrize("fault", [None, "empty", "no metal", "persistent"])
def test_level_and_verify_bow_before_release(row, fault):
    from .eyes import Camera

    a, c = scene(row)
    item, slot, axis = policy.key_scene(c)
    side, giver = arms(c, slot.xy, slot.xy)
    events = []
    seen = []
    grips = []
    turns = []
    nominal = item.l / 2 - np.clip(item.w / 2, 0.008, 0.011)

    def observe(n):
        if not events:
            return
        label = events[-1]
        if label not in ("present and approach", "take tool"):
            return
        # Calibrated wrist looking down the pad centerline. Render the bow
        # 6.5 mm below its nominal height, on either side of the workspace.
        view = Camera(a.obs).wrists[side]
        c.wrists[side] = view
        p, r = policy._tip_pose(c, side, a.joints(side))
        forward = p - view.org
        forward /= np.linalg.norm(forward)
        view.R = np.column_stack((r[:, 1], np.cross(forward, r[:, 1]), forward))
        view.P = view.K @ view.R.T
        view.inv = np.linalg.inv(view.P)
        view.rgb[:] = [128, 76, 48]
        a.obs["state"][giver + "_ee_joint_state"] = np.array([0.041])
        if label == "present and approach":
            point = p + r[:, 0] * (0.088 - nominal) + [0, 0.002, -0.011]
            seen.append(point)
        else:
            point = p
            grips.append(p)
            first = len(grips) == 1
            a.obs["state"][side + "_ee_joint_state"] = np.array(
                [0 if fault == "empty" and first else 0.20]
            )
            if fault == "persistent" or (first and fault == "no metal"):
                return
        pixel = tuple(np.rint(view.project(point)).astype(int))
        cv2.ellipse(view.rgb, pixel, (32, 13), 0, 0, 360, (174, 177, 173), -1)

    def record():
        yield clear_view(a)
        yield None
        for st in policy.insert_tool(a, c, (item, slot, axis), True):
            if st:
                events.append(st.label)
                if st.label == "turn clockwise":
                    turns.append(tip(c, side, st.goals[side][0]))
                if st.label == "handoff":
                    assert len(grips) == (2 if fault else 1)
                    assert policy._secure(a, giver, side, True)
                elif (
                    "pinch shaft" in events
                    and "handoff" not in events
                    and giver in st.goals
                ):
                    assert st.goals[giver][1] == 0
            yield st
        if not a.holding:
            yield reset(a)

    labels, steps = run(a, record(), observe)
    assert labels.index("level bow") < labels.index("take tool")
    np.testing.assert_allclose(a.mem["bow_position"], seen[0], atol=0.0005)
    np.testing.assert_allclose(grips[0], seen[0] + [0, 0, 0.0065], atol=0.0005)
    assert steps <= 290 and a.holding
    if fault == "persistent":
        assert "handoff" not in labels and "home" not in labels and not turns
        return
    assert (
        labels.index("handoff")
        < labels.index("seat tool")
        < labels.index("turn clockwise")
    )
    assert labels[-1] == "turn clockwise" and len(turns) == 6
    for i, (p, r) in enumerate(turns, 1):
        assert np.linalg.norm(p[:2] - slot.xy) < 0.0015
        assert r[2, 0] < -0.9999
        assert abs(r[:2, 1] @ direction(slot.jaw - i * pi / 18)) > 0.9999


def test_r11_bow_in_receiving_wrist():
    # The montage has no recorded extrinsics. Normalize the ep3 crop with
    # an axial camera and compare in pixels, without inferring true depth.
    from .eyes import View

    r11_scene("insert_key", 2)
    rgb = cv2.imread(str(SCOUTS / "r11_insert_key_hw.jpg"))[480:720, 1280:1600, ::-1]
    view = View(
        {
            "color": rgb,
            "intrinsic_matrix": [[160, 0, 180], [0, 160, 104], [0, 0, 1]],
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
    seen = policy._bow_position(view, np.array([0.12, 0.0, 0.0]))
    assert np.linalg.norm(view.project(seen) - [184, 110]) < 4


@pytest.mark.parametrize("row", [10, 11])
def test_key_clears_lip_and_reseats_before_turn(row):
    a, c = scene(row)
    item, slot, axis = policy.key_scene(c)
    side = arms(c, slot.xy, slot.xy)[0]
    events = []

    def record():
        yield clear_view(a)
        yield None
        for st in policy.insert_tool(a, c, (item, slot, axis), True):
            if st:
                events.append(st.label)
            yield st

    def observe(n):
        if events and events[-1] == "seat tool" and events.count("realign") < 2:
            a.obs["state"][side + "_ee_pose"][2] += 0.009

    labels, n = run(a, record(), observe)
    assert n <= 290
    assert labels[: labels.index("turn clockwise")].count("clear opening") == 2
    p, r = tip(c, side, a.joints(side))
    assert 0.001 < np.linalg.norm(p[:2] - slot.xy) < 0.0015
    assert abs(r[:2, 1] @ direction(slot.jaw - pi / 3)) > 0.999
    assert a.holding
