"""Metric RGB controls for the carton with upright flaps.

When offline and live detections disagree, first reproject the same visible
seams with both camera matrices. This tests scale and perspective before
changing the color thresholds. It cannot diagnose contact or grip slip.
"""

from math import pi

import cv2
import numpy as np
import pytest

from . import packing, skills
from .arm import TIP, chain
from .test_hl_a import Replay, agent, execute


def scene(yaw=0.19, background=(165, 103, 72), focal=288):
    c = Replay()
    c.org = np.array([0, -0.41, 0.543])
    c.R = np.array([[1, 0, 0], [0, -np.sqrt(0.75), 0.5], [0, -0.5, -np.sqrt(0.75)]])
    c.P = np.array([[focal, 0, 320], [0, focal, 240], [0, 0, 1]]) @ c.R.T
    c.inv = np.linalg.inv(c.P)
    y, x = np.indices(c.mask.shape)
    c.rgb = np.clip(
        background + (8 * np.cos(x / 11 + y / 4))[:, :, None], 0, 255
    ).astype("uint8")
    center = np.array([0.084, 0.006])
    u, v = skills.direction(yaw), skills.direction(yaw + pi / 2)

    def face(a, b, color):
        pts = [
            [*(center + i * u + j * v), z] for i, z in (a, b) for j in (-0.084, 0.084)
        ]
        cv2.fillConvexPoly(
            c.rgb, cv2.convexHull(np.rint(c.project(pts)).astype("int32")), color
        )

    face((-0.095, 0.098), (0.095, 0.098), (98, 77, 64))
    face((-0.095, 0.006), (0.095, 0.006), (196, 160, 121))
    for s in (-1, 1):
        face((s * 0.095, 0.006), (s * 0.095, 0.098), (137, 106, 85))
        face(
            (s * 0.095, 0.098),
            (s * 0.146, 0.178),
            (56, 43, 27) if s < 0 else (219, 193, 169),
        )
    pts = [
        [*(center + i * u - 0.084 * v), z] for i in (-0.095, 0.095) for z in (0, 0.098)
    ]
    cv2.fillConvexPoly(
        c.rgb, cv2.convexHull(np.rint(c.project(pts)).astype("int32")), (151, 116, 85)
    )
    return c, (center, u, v)


def body(c, xy, length, width, color, angle=0.0, height=0.013):
    u, v = skills.direction(angle), skills.direction(angle + pi / 2)
    pts = [
        xy + i * length * u + j * width * v for i in (-0.5, 0.5) for j in (-0.5, 0.5)
    ]
    cv2.fillConvexPoly(c.rgb, cv2.convexHull(c.pixels(pts, height)), color)


@pytest.mark.parametrize(
    "yaw,table,focal",
    [
        (-0.24, (125, 78, 43), 288),
        (0.11, (232, 210, 218), 320),
        (0.31, (128, 169, 191), 305),
    ],
)
def test_opening(yaw, table, focal):
    c, actual = scene(yaw, table, focal)
    box = packing.rim_pose(c)
    assert box is not None
    np.testing.assert_allclose(box[0], actual[0], atol=0.008)
    assert box[1] @ actual[1] > 0.996


def tools(c):
    for xy, angle in [
        (np.array([-0.237, -0.166]), -0.49),
        (np.array([0.268, -0.197]), 0.43),
    ]:
        u = skills.direction(angle)
        if angle < 0:
            body(c, xy - 0.013 * u, 0.145, 0.015, (215, 172, 117), angle)
            body(c, xy + 0.070 * u, 0.028, 0.058, (43, 41, 38), angle)
        else:
            body(c, xy - 0.024 * u, 0.113, 0.024, (185, 44, 92), angle)
            body(c, xy + 0.055 * u, 0.057, 0.008, (247, 239, 232), angle)


def test_handle_profiles_and_directions():
    c, box = scene()
    tools(c)
    jobs = packing._inventory(c, box, {})
    assert set(jobs) == {"hammer", "brush"}
    for role, xy, angle in [
        ("hammer", [-0.237, -0.166], -0.49),
        ("brush", [0.268, -0.197], 0.43),
    ]:
        j = jobs[role]
        shift = j.obj.xy - xy
        assert np.linalg.norm(shift) < 0.027
        rotation = np.stack(
            [skills.direction(j.turn), skills.direction(j.turn + pi / 2)], 1
        )
        assert abs((j.dst - rotation @ shift - box[0]) @ box[1]) < 0.009
        assert skills.direction(angle + j.turn) @ box[1] < -0.98
        assert abs(skills.direction(j.obj.jaw) @ skills.direction(angle)) < 0.12


@pytest.mark.parametrize(
    "readings,success", [([0], False), ([0.14, 0], False), ([0.14, 0.14], True)]
)
def test_check_before_and_after_carry(readings, success):
    c, box = scene()
    tools(c)
    a = agent(c)
    j = packing._inventory(c, box, {})["brush"]
    samples = iter(readings)
    a.aperture = lambda _: next(samples)
    side, job, path = packing._route(a, j, [j], 0)[0]
    steps = execute(a, packing._move_piece(a, side, job, path))
    labels = [s.label for s in steps]
    assert ("release" in labels) == success
    assert ("carry" in labels) == bool(readings[0])
    assert ("miss" in labels) != success
    p, r = chain(steps[-1].goals[side][0], c.robot[side])[-1]
    assert (p + TIP * r[:, 0])[2] > 0.22


def test_handoff_moves_destination_with_carton():
    c, box = scene()
    tools(c)
    j = packing._inventory(c, box, {})["brush"]
    yaw = -0.51
    moved = (
        box[0] + [0.047, -0.03],
        skills.direction(yaw),
        skills.direction(yaw + pi / 2),
    )
    fresh = packing._retarget(j, box, moved)
    assert skills.direction(0.43 + fresh.turn) @ moved[1] < -0.98
    np.testing.assert_allclose(
        np.stack(moved[1:]) @ (fresh.dst - moved[0]),
        np.stack(box[1:]) @ (j.dst - box[0]),
        atol=0.0001,
    )


@pytest.mark.parametrize("width,shift", [(0.06, 0.034), (0.16, 0.0)])
def test_handoff_moves_off_a_thin_stem(monkeypatch, width, shift):
    c, box = scene()
    tools(c)
    a = agent(c)
    j = packing._inventory(c, box, {})["brush"]
    j.obj.xy[:] = [-0.30, -0.10]
    monkeypatch.setattr(packing, "_inventory", lambda *args: {"brush": j})
    samples = iter([width, width, 0.16, 0.16])
    a.aperture = lambda _: next(samples)
    contacts = []
    for step in execute(a, packing.run(a, box)):
        if step.label in ("release", "pinch"):
            side = next(iter(step.goals))
            p, r = chain(step.goals[side][0], c.robot[side])[-1]
            contacts.append((p + TIP * r[:, 0])[:2])
    assert len(contacts) == 4
    assert np.linalg.norm(contacts[1] - contacts[2]) == pytest.approx(shift, abs=0.003)
    assert abs((contacts[-1] - j.dst) @ box[1]) < 0.015


def test_second_pinch_on_thin_shaft():
    c, box = scene()
    box = (np.array([-0.175, 0.06]), *box[1:])
    tools(c)
    a = agent(c)
    j = packing._inventory(c, box, {})["hammer"]
    samples = iter([0, 0.11, 0.11])
    a.aperture = lambda _: next(samples)
    side, job, path = packing._route(a, j, [j], 0, box)[0]
    steps = execute(a, packing._move_piece(a, side, job, path))
    touches = []
    for step in steps:
        if step.label == "pinch":
            p, r = chain(step.goals[side][0], c.robot[side])[-1]
            touches.append(p + TIP * r[:, 0])
    assert len(touches) == 2
    assert touches[1][2] < touches[0][2] - 0.001
    delta = touches[1][:2] - touches[0][:2]
    assert abs(delta @ skills.direction(j.obj.jaw)) < 0.0004
    np.testing.assert_allclose(np.linalg.norm(delta), 0.029, atol=0.0004)
    release = next(step for step in steps if step.label == "release")
    p, r = chain(release.goals[side][0], c.robot[side])[-1]
    center = (p + TIP * r[:, 0])[:2] - 0.029 * box[1]
    np.testing.assert_allclose(center, j.dst, atol=0.0004)
    assert sum(s.label == "release" for s in steps) == 1


def test_dense_pattern_does_not_outvote_rim():
    c, box = scene(yaw=-0.22)
    y, x = np.indices(c.mask.shape)
    table = np.abs(c.rgb[:, :, 0].astype(float) - 165) < 9
    diamonds = (np.cos((x + y) * 0.46) + np.cos((x - y) * 0.46)) * 40
    c.rgb[table] = np.clip([90, 155, 183] + diamonds[table, None], 0, 255).astype(
        "uint8"
    )
    tools(c)
    fit = packing.rim_pose(c)
    assert fit is not None
    np.testing.assert_allclose(fit[0], box[0], atol=0.010)
    assert fit[1] @ box[1] > 0.99
    jobs = packing._inventory(c, fit, {})
    assert set(jobs) == {"hammer", "brush"}


def test_dispatch_rescans_after_each_payload():
    c, box = scene()
    tools(c)
    a = agent(c)
    a.obs = {
        "instruction": "Place all objects into the box with their front sides facing left."
    }
    moved, _ = scene()
    angle = -0.21
    brush = np.array([0.303, -0.172])
    u = skills.direction(angle)
    body(moved, brush - 0.024 * u, 0.113, 0.024, (185, 44, 92), angle)
    body(moved, brush + 0.055 * u, 0.057, 0.008, (247, 239, 232), angle)
    empty, _ = scene()
    frames = [c, moved, empty]

    def replay():
        for step in a.run():
            yield step
            if step is not None and step.label == "clear view":
                a._camera = frames.pop(0)

    steps = execute(a, replay())
    assert not frames
    places = []
    picks = []
    for step in steps:
        if step.label not in ("pinch", "release"):
            continue
        side = next(iter(step.goals))
        p, r = chain(step.goals[side][0], c.robot[side])[-1]
        tip = p + TIP * r[:, 0]
        if step.label == "pinch":
            picks.append(tip[:2])
        elif tip[2] > 0.08:
            places.append(tip[:2])
    assert len(places) == 2
    np.testing.assert_allclose(picks[-1], brush, atol=0.01)
    for xy in places:
        assert abs((xy - box[0]) @ box[1]) < 0.035
        assert abs((xy - box[0]) @ box[2]) < 0.05
    assert steps[-1].label == "home"


def test_low_contrast_heel_and_shadow():
    c, box = scene(background=(218, 165, 213))
    angle = 0.23
    center = np.array([-0.21, -0.18])
    heel = center + 0.05 * skills.direction(angle)
    body(c, center - [0, 0.017], 0.148, 0.047, (159, 100, 151), angle)
    body(c, heel, 0.027, 0.025, (29, 19, 28), angle, 0.04)
    result = packing._heel(c, box, [])
    assert result is not None
    shoe, sign = result
    assert skills.direction(shoe.jaw + pi / 2) @ skills.direction(angle) * sign < -0.95
    np.testing.assert_allclose(shoe.xy, center, atol=0.012)
    assert packing._heel(c, box, [center]) is None


def test_separate_heel_resolves_a_lone_short_shoe_detection(monkeypatch):
    from .vision import Item

    c, box = scene(background=(218, 165, 213))
    xy = np.array([0.24, -0.175])
    body(c, xy, 0.17, 0.062, (148, 19, 4))
    contour = cv2.findContours(
        np.uint8(c.rgb[:, :, 1] == 19), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )[0][0]
    car = Item(
        xy, 0.062, 0.17, 0.044, -pi / 2, np.array([148, 19, 4]), 1.0, contour, 0.83
    )
    monkeypatch.setattr(packing, "_match", lambda *args: {"shoe": (car, None)})
    assert "car" not in packing._inventory(c, box, {})
    center = np.array([-0.21, -0.18])
    body(c, center - [0, 0.017], 0.148, 0.047, (159, 100, 151), 0.23)
    body(
        c,
        center + 0.05 * skills.direction(0.23),
        0.027,
        0.025,
        (29, 19, 28),
        0.23,
        0.04,
    )
    jobs = packing._inventory(c, box, {})
    np.testing.assert_allclose(jobs["car"].obj.xy, xy)
    np.testing.assert_allclose(jobs["shoe"].obj.xy, center, atol=0.012)


def test_paint_distinguishes_the_hood_from_bright_glass():
    from .vision import Item

    c, _ = scene()
    center = np.array([-0.20, -0.18])
    for s in (-1, 1):
        body(c, center, 0.15, 0.05, (166, 112, 25), height=0.025)
        for offset in (0.017, -0.036):
            body(
                c, center + [s * offset, 0], 0.025, 0.04, (155, 202, 177), height=0.025
            )
        car = Item(
            center, 0.05, 0.15, 0.034, -pi / 2, np.array([161, 115, 25]), 1.0, None, 0.9
        )
        front = packing._body_front(c, car, "car")
        assert front is not None and front[0] * s > 0.99


def test_crossbar_and_grip_when_the_shaft_matches_the_table():
    c, box = scene(background=(232, 214, 174))
    head = np.array([-0.246, -0.186])
    angle = 0.74
    axis = skills.direction(angle)
    tail = head + 0.133 * axis
    body(c, head, 0.032, 0.061, (68, 49, 29), angle)
    assert packing._mallet(c, box) is None
    body(c, tail, 0.049, 0.016, (83, 57, 42), angle)
    a, sign = packing._mallet(c, box)
    np.testing.assert_allclose(a.xy, (head + tail) / 2, atol=0.005)
    assert sign * skills.direction(a.jaw + pi / 2) @ axis < -0.99


def test_mid_carry_adjustment_keeps_gripper_branch():
    c, box = scene()
    tools(c)
    a = agent(c)
    job = packing._inventory(c, box, {})["brush"]
    side, job, q = packing._route(a, job, [job], 0, box)[0]
    assert job.mode == "pack"
    moved = (box[0] + [0.032, -0.008], *box[1:])
    updated = packing._retarget(job, box, moved)
    plan = packing._path(c, side, updated, q[0], 0, loaded=q[0])
    assert plan is not None
    np.testing.assert_allclose(plan[1][0], q[0])
    p, r = chain(plan[1][-1], c.robot[side])[-1]
    np.testing.assert_allclose((p + TIP * r[:, 0])[:2], updated.dst, atol=0.0004)


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("angle", [-0.4, 0.3])
@pytest.mark.parametrize("table_height", [0.0, 0.765])
def test_white_brush_extension_across_shadow(sign, angle, table_height):
    c, box = scene(background=(235, 165, 210))
    xy = np.array([-0.235, -0.17])
    axis = skills.direction(angle)
    body(c, xy - [0, 0.012], 0.10, 0.019, (122, 52, 85), angle)
    body(c, xy, 0.10, 0.020, (255, 218, 251), angle)
    body(c, xy + sign * 0.077 * axis, 0.058, 0.007, (250, 212, 251), angle)
    # Moving both the table and the camera leaves every RGB pixel unchanged.
    c.z += table_height
    c.org[2] += table_height
    a, front = packing._white_handle(c, box, [])
    np.testing.assert_allclose(a.xy, xy, atol=0.009)
    assert skills.direction(a.jaw + pi / 2) @ axis * front * sign > 0.98


def test_black_shoe_lining_marks_heel():
    c, box = scene(background=(199, 205, 216))
    body(c, [-0.19, -0.18], 0.171, 0.064, (7, 16, 27), 0.12)
    body(c, [-0.244, -0.185], 0.028, 0.027, (81, 110, 110), 0.12)
    jobs = packing._inventory(c, box, {})
    assert list(jobs) == ["shoe"]
    assert skills.direction(jobs["shoe"].turn + 0.12) @ box[1] < -0.98


@pytest.mark.parametrize("sign", [-1, 1])
def test_unlined_dark_shoe_has_an_inset_cavity(sign):
    from .vision import Item

    c, _ = scene(background=(130, 118, 211))
    xy = np.array([0.26, -0.185])
    body(c, xy, 0.18, 0.07, (13, 12, 21), height=0.033)
    body(c, xy - [sign * 0.033, 0], 0.05, 0.04, (3, 3, 5), height=0.033)
    body(c, xy + [sign * 0.03, 0], 0.05, 0.04, (23, 26, 39), height=0.033)
    shoe = Item(xy, 0.07, 0.18, 0.044, -pi / 2, np.array([10, 9, 18]), 1.0, None, 0.74)
    assert packing._body_front(c, shoe, "shoe")[0] * sign > 0.99


def test_mallet_reacquired_after_rolling_in_handoff():
    c, box = scene()
    tools(c)
    job = packing._inventory(c, box, {})["hammer"]
    a = job.obj
    u = skills.direction(a.jaw)
    v = skills.direction(a.jaw + pi / 2 + 0.14)
    moved, _ = scene()
    center = a.xy + 0.016 * u
    body(moved, center, 0.132, 0.014, (227, 198, 127), a.jaw + pi / 2 + 0.14, 0.009)
    actual = packing._shaft(moved, a)
    assert np.linalg.norm(actual.xy - center) < 0.004
    assert abs(skills.direction(actual.jaw) @ v) < 0.08


def test_staged_body_recovers_a_slipped_payload_on_a_pattern():
    from .vision import Item

    before, _ = scene()
    after, _ = scene()
    expected = np.array([0.02, -0.315])
    actual = expected + [0.025, 0.014]
    a = Item(
        expected, 0.068, 0.16, 0.04, -pi / 2, np.array([25, 50, 65]), 1.0, None, 0.80
    )
    assert packing._staged_body(before, after, a) is a
    assert packing._staged_body(before, after, a, verify=True) is None
    body(after, actual, 0.16, 0.068, (25, 50, 65), 0.26, 0.022)
    b = packing._staged_body(before, after, a)
    np.testing.assert_allclose(b.xy, actual, atol=0.008)
    assert abs(b.jaw - a.jaw - 0.26) < 0.05
    assert packing._staged_body(before, after, a, verify=True) is not None


@pytest.mark.parametrize("sign", [-1, 1])
def test_claw_requires_a_dark_grip_in_line_with_the_paint(sign):
    c, box = scene(background=(211, 152, 177))
    angle = 0.46
    axis = sign * skills.direction(angle)
    red = np.array([-0.225, -0.19])
    body(c, red, 0.05, 0.014, (210, 38, 53), angle, 0.011)
    assert packing._claw(c, box) is None
    body(c, red - 0.06 * axis, 0.068, 0.016, (28, 40, 60), angle, 0.011)
    a, front = packing._claw(c, box)
    np.testing.assert_allclose(a.xy, red - 0.022 * axis, atol=0.005)
    assert front * skills.direction(a.jaw + pi / 2) @ axis > 0.98


@pytest.mark.parametrize("sign", [-1, 1])
def test_offset_cabin_marks_the_rear_of_the_car(sign):
    from .vision import Item

    c, _ = scene()
    xy = np.array([-0.228, -0.19])
    body(c, xy, 0.155, 0.066, (31, 54, 96), height=0.025)
    body(c, xy + [sign * 0.018, 0], 0.047, 0.054, (232, 240, 251), height=0.037)
    a = Item(xy, 0.066, 0.155, 0.034, -pi / 2, np.array([31, 54, 96]), 1.0, None, 0.86)
    front = packing._body_front(c, a, "car")
    assert front[0] * sign < -0.99


def test_dark_vehicle_has_glass_inside_its_silhouette():
    c, box = scene(background=(192, 206, 210))
    xy = np.array([-0.238, -0.19])
    body(c, xy, 0.174, 0.065, (3, 5, 9), height=0.019)
    body(c, xy + [0.021, 0], 0.035, 0.047, (115, 177, 235), height=0.036)
    jobs = packing._inventory(c, box, {})
    assert set(jobs) == {"car"}


def test_very_dark_truck_with_a_narrow_reflection_is_not_a_shoe():
    c, box = scene()
    truck = np.array([-0.218, -0.172])
    body(c, truck, 0.166, 0.071, (2, 2, 3), height=0.019)
    body(c, truck + [0.042, 0], 0.014, 0.054, (111, 145, 167), height=0.03)
    shoe = np.array([0.189, -0.203])
    body(c, shoe, 0.183, 0.069, (134, 9, 25), height=0.024)
    jobs = packing._inventory(c, box, {})
    np.testing.assert_allclose(jobs["car"].obj.xy, truck, atol=0.009)
    np.testing.assert_allclose(jobs["shoe"].obj.xy, shoe, atol=0.009)


@pytest.mark.parametrize("sign", [-1, 1])
def test_white_toe_panel_is_distinct_from_the_collar_lining(sign):
    from .vision import Item

    c, _ = scene()
    xy = np.array([-0.214, -0.183])
    body(c, xy, 0.193, 0.073, (5, 6, 7), height=0.024)
    body(c, xy + [sign * 0.057, 0], 0.043, 0.052, (192, 191, 190), height=0.032)
    shoe = Item(xy, 0.073, 0.193, 0.044, -pi / 2, np.array([5, 6, 7]), 1.0, None, 0.79)
    front = packing._body_front(c, shoe, "shoe")
    assert front[0] * sign > 0.99


def test_check_new_silhouette_after_a_long_slip():
    from .vision import Item

    before, _ = scene()
    after, _ = scene()
    xy = np.array([0.071, -0.315])
    target = xy + [-0.096, 0.015]
    shoe = Item(
        xy, 0.072, 0.17, 0.044, -pi / 2, np.array([188, 84, 4]), 1.0, None, 0.74
    )
    body(after, target, 0.166, 0.072, (188, 84, 4), height=0.024)
    result = packing._staged_body(before, after, shoe, verify=True)
    assert result is not None
    np.testing.assert_allclose(result.xy, target, atol=0.006)


def test_handoff_slip_into_a_narrow_tool():
    from .vision import Item

    before, _ = scene(background=(242, 228, 126))
    after, _ = scene(background=(242, 228, 126))
    expected = np.array([0.052, -0.315])
    target = expected + [-0.018, 0.094]
    shoe = Item(
        expected, 0.064, 0.178, 0.044, -pi / 2, np.array([46, 33, 7]), 1.0, None, 0.76
    )
    body(after, target, 0.178, 0.064, (46, 33, 7), -0.4, 0.024)
    body(after, target + [-0.03, 0.052], 0.088, 0.012, (27, 36, 58), pi / 2, 0.024)
    result = packing._staged_body(before, after, shoe, verify=True)
    assert result is not None
    np.testing.assert_allclose(result.xy, target, atol=0.008)
    assert abs(result.jaw - shoe.jaw + 0.4) < 0.06


@pytest.mark.parametrize("sign", [-1, 1])
def test_dark_red_car_with_blue_glass_on_a_red_table(sign):
    from .vision import Item

    c, _ = scene(background=(235, 129, 147))
    xy = np.array([-0.172, -0.185])
    body(c, xy, 0.15, 0.066, (93, 14, 11), height=0.025)
    for offset in (-0.042, 0.022):
        body(c, xy + [sign * offset, 0], 0.023, 0.052, (19, 72, 117), height=0.025)
    car = Item(xy, 0.066, 0.15, 0.034, -pi / 2, np.array([93, 14, 11]), 1.0, None, 0.9)
    assert packing._body_front(c, car, "car")[0] * sign > 0.99


@pytest.mark.parametrize("sign", [-1, 1])
def test_hood_stripes_extend_beyond_the_trunk_stripes(sign):
    from .vision import Item

    c, _ = scene(focal=410)
    center = np.array([0.15, -0.19])
    body(c, center, 0.16, 0.068, (165, 163, 176), height=0.034)
    for y in (-0.010, 0.010):
        for direction, length in ((sign, 0.044), (-sign, 0.023)):
            p = center + [direction * (0.078 - length / 2), y]
            body(c, p, length, 0.010, (31, 32, 44), height=0.034)
    car = Item(
        center, 0.068, 0.16, 0.034, -pi / 2, np.array([165, 163, 176]), 1.0, None, 0.89
    )
    assert packing._body_front(c, car, "car")[0] * sign > 0.99


def test_isolate_upper_when_the_contour_includes_a_shadow():
    from .vision import Item

    c, box = scene()
    xy = np.array([-0.209, -0.181])
    body(c, xy, 0.183, 0.062, (38, 91, 93), 0.54, height=0.025)
    shoe = Item(
        xy, 0.127, 0.195, 0.044, -pi / 2, np.array([38, 91, 93]), 1.0, None, 0.74
    )
    fit = packing._upper(c, shoe, 0.032)
    assert abs(fit.jaw - shoe.jaw - 0.54) < 0.05
    body(c, xy, 0.175, 0.075, (106, 8, 26), 0.54, height=0.025)
    found = packing._upper(c, None, box=box)
    np.testing.assert_allclose(found.xy, xy, atol=0.008)


@pytest.mark.parametrize("sign", [-1, 1])
def test_trunk_slot_resolves_a_symmetric_cabin(sign):
    from .vision import Item

    c, _ = scene(focal=370)
    center = np.array([-0.201, -0.171])
    body(c, center, 0.14, 0.069, (196, 197, 199), height=0.028)
    body(c, center, 0.063, 0.05, (10, 12, 15), height=0.028)
    body(c, center + [sign * 0.055, 0], 0.006, 0.044, (15, 18, 20), height=0.028)
    car = Item(
        center, 0.069, 0.14, 0.034, -pi / 2, np.array([99, 98, 97]), 1.0, None, 0.83
    )
    front = packing._body_front(c, car, "car")
    assert front[0] * sign < -0.99


def test_body_hull_connects_across_a_reflection_but_not_to_a_shaft():
    c, box = scene()
    center = np.array([-0.229, -0.146])
    body(c, center, 0.16, 0.065, (6, 6, 6))
    body(c, center, 0.018, 0.066, (195, 197, 201))
    body(c, center + [0, -0.11], 0.145, 0.019, (8, 7, 12))
    mask = c.rgb.max(2) < 25
    hulls = list(packing._body_hulls(c, packing._field(c, box), [mask]))
    assert len(hulls) == 1
    _, p, w, length, _, solid, _ = hulls[0]
    np.testing.assert_allclose(p, center, atol=0.007)
    assert w < 0.079 and length > 0.15 and solid > 0.84
