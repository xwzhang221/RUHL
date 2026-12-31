"""Rounds 23–26 RGB replay and kinematic probes, without simulated contact.

R24 ep0: the cyan pen was already visible at 98%, about 110 mm from
the cup in this calibration. The second pass stopped after another miss.
Ep9's final table looks empty despite a score of 40. Ep4's full cup gave
a spurious cleanup target. Test those negatives alongside the recovery.
Ep2: the first insertion crossed the palm envelope in the replay. The
montage shows the cup falling later, but cannot identify the contact.

R23 ep6 and ep3 finished with zero logged misses and a fallen holder.
Ep4 stayed upright but logged two misses before completion. The old ep6
replay grasped gold 28 mm below mid-shaft and its first vertical path
bowed 2.3 mm on descent and 5.4 mm on exit. Check the intervening poses
and the occupied volume of the hand whenever endpoints look correct.
These probes can rule out a planned rim strike, not predict tip-over.

R18 ep2 produced three baseline picks. The two purple picks projected to
(106,102) and (94,89) on shadow edges. The fourth shaft touched the parked
finger. In ep7 and ep1 zero logged misses still left pens outside the cup.
Separate mask, visibility, orientation and loaded-motion tests so a good
endpoint cannot conceal a missing pick or a rim crossing on the way there.

A rule to try on other long-reach grasps: when a wrist correction appears
ineffective, check visibility of both edges at the actual capture pose before
adjusting thresholds. These checks cannot establish friction or retention.
"""

from copy import copy
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from . import pens
from .arm import TIP, WRIST_CAM_IN_EE, chain
from .eyes import Camera
from .motion import clear_view, interpolate
from .skills import direction
from .test_hl_c import SCOUTS, run, scene
from .test_r13_desk_pen import select, tip, trace

# Hand-read 320 px head frames. Each pair goes from the lower end to the
# upper end. The exposed clip with gold trim is in R13 ep6.
VIEWS = [
    pytest.param(
        "r24",
        0,
        (234, 81),
        [
            ("cyan", (140, 101), (155, 80)),
            ("cyan", (98, 126), (89, 100)),
            ("black", (113, 142), (146, 124)),
            ("gold", (116, 116), (120, 83)),
        ],
        id="r24-ep4",
    ),
    pytest.param(
        "r24",
        1,
        (191.5, 82.5),
        [
            ("purple", (76, 102), (99, 80)),
            ("purple", (85, 109), (115, 94)),
            ("black", (78, 134), (104, 114)),
            ("black", (121, 119), (155, 113)),
        ],
        id="r24-ep2",
    ),
    pytest.param(
        "r24",
        2,
        (196.5, 78),
        [
            ("cyan", (152, 75), (143, 98)),
            ("cyan", (80, 113), (110, 98)),
            ("white", (84, 97), (112, 84)),
            ("gold", (126, 114), (167, 113)),
        ],
        id="r24-ep9",
    ),
    pytest.param(
        "r24",
        3,
        (166.5, 108),
        [
            ("cyan", (133, 134), (146, 107)),
            ("purple", (118, 110), (147, 94)),
            ("white", (100, 132), (111, 103)),
            ("gold", (70, 92), (109, 90)),
        ],
        id="r24-ep0",
    ),
    pytest.param(
        "r23",
        0,
        (225, 99),
        [
            ("cyan", (118, 148), (113, 117)),
            ("purple", (80, 145), (91, 119)),
            ("white", (79, 95), (109, 87)),
            ("gold", (133, 158), (161, 122)),
        ],
        id="ep6",
    ),
    pytest.param(
        "r23",
        1,
        (253, 127),
        [
            ("cyan", (106, 136), (121, 108)),
            ("purple", (80, 90), (112, 89)),
            ("white", (81, 135), (101, 107)),
            ("gold", (149, 111), (134, 81)),
        ],
        id="ep3",
    ),
    pytest.param(
        "r23",
        2,
        (234, 82),
        [
            ("cyan", (140, 101), (155, 80)),
            ("cyan", (98, 126), (89, 100)),
            ("black", (113, 142), (146, 124)),
            ("gold", (116, 116), (120, 83)),
        ],
        id="ep4",
    ),
    (
        "r18",
        0,
        (191.5, 82.5),
        [
            ("purple", (76, 102), (99, 80)),
            ("purple", (85, 109), (115, 94)),
            ("black", (78, 134), (104, 114)),
            ("black", (121, 119), (155, 113)),
        ],
    ),
    (
        "r18",
        1,
        (245.5, 99),
        [
            ("white", (93, 97), (111, 78)),
            ("cyan", (119, 105), (119, 81)),
            ("cyan", (137, 98), (148, 76)),
            ("black", (130, 141), (157, 119)),
        ],
    ),
    (
        "r18",
        2,
        (251, 100.5),
        [
            ("white", (80, 96), (107, 82)),
            ("white", (115, 140), (119, 111)),
            ("purple", (102, 157), (100, 123)),
            ("cyan", (149, 106), (136, 84)),
        ],
    ),
    (
        "r13",
        1,
        (225, 99),
        [
            ("white", (79, 96), (109, 88)),
            ("purple", (80, 145), (92, 119)),
            ("cyan", (117, 148), (112, 118)),
            ("gold", (133, 157), (161, 122)),
        ],
    ),
]


def replay(tag, row):
    name = tag + "_fill_pen_holder_hw"
    if not (SCOUTS / (name + ".jpg")).is_file():
        pytest.skip("Local diagnostic montage unavailable")
    a, c = scene(row, name)
    a.obs["instruction"] = "Place every pen into the pen holder."
    return a, c


def render_lip(camera, center, height):
    for radius, color in [(0.041, (228, 126, 32)), (0.034, (127, 51, 12))]:
        xy = [center + radius * direction(t) for t in np.arange(8) * np.pi / 4 + 0.27]
        uv = camera.project(np.c_[xy, np.full(8, camera.z + height)])
        cv2.fillConvexPoly(camera.rgb, np.rint(uv).astype("i"), color)


def assert_hand_clear(c, hold, side, center, rim):
    # Project the same palm, camera and finger boxes as Camera.robot_mask_head
    # into world-aligned bounds. Require a separating gap in height or XY
    # against a solid cylinder enclosing the entire octagonal holder.
    p, r = chain(hold[side + "_arm_joint_state"], c.robot[side])[-1]
    gap = 0.044 * hold[side + "_ee_joint_state"][0]
    boxes = [
        ([0.042, 0, 0], [0.049, 0.054, 0.034]),
        (WRIST_CAM_IN_EE, [0.018, 0.048, 0.016]),
    ]
    for sign in (-1, 1):
        for x, length, w in ((0.106, 0.019, 0.009), (0.137, 0.015, 0.005)):
            boxes.append(([x, sign * (gap + w), 0], [length, w, 0.012]))
    centers, radii = np.array(boxes).transpose(1, 0, 2)
    delta = p + centers @ r.T - [*center, c.z + rim]
    extent = radii @ abs(r.T)
    lateral = np.maximum(0, abs(delta[:, :2]) - extent[:, :2])
    assert np.all(
        (delta[:, 2] > extent[:, 2]) | (np.linalg.norm(lateral, axis=1) > 0.041)
    )


@pytest.mark.parametrize("tag,row,rim,annotations", VIEWS)
def test_rgb_to_home(tag, row, rim, annotations):
    a, c = replay(tag, row)
    # The agent evaluates the mask after parking both arms. In particular,
    # the original home pose obscures the near edge of the ep3 opening.
    if tag in ("r23", "r24"):
        probe, parked = replay(tag, row)
        run(probe, iter([clear_view(probe), None]))
    else:
        parked = c
    hole, tools = pens.pen_scene(parked)
    # The montage calibration is approximate. Check the observed lip in
    # pixels here and measure metric accuracy on known 3D rims below.
    np.testing.assert_allclose(c.project([*hole, c.z + 0.105]) / 2, rim, atol=1)
    assert len(tools) == 4
    for kind, lower, upper in annotations:
        start, end = c.xy(2 * np.array([lower, upper]), 0.008)
        mid = (start + end) / 2
        src, yaw, length = min(tools, key=lambda t: np.linalg.norm(t[0] - mid))
        axis = (end - start) / np.linalg.norm(end - start)
        assert axis @ direction(yaw) > 0.98, kind
        assert abs((src - mid) @ axis) < 0.024, kind
        assert abs((src - mid) @ direction(yaw + np.pi / 2)) < 0.009, kind
        if tag == "r23":
            assert axis @ direction(yaw) > 0.997, kind
            assert abs((src - mid) @ direction(yaw + np.pi / 2)) < 0.005, kind
            assert abs((src - start) @ axis - length) < 0.012, kind

    # The JPEG has no synchronized wrist stream. Render a known mouth at
    # the actual inspection poses, deliberately offset from the head fit.
    height = 0.105
    if tag == "r23":
        hole = hole + [-0.005, 0.004]
        height = (0.097, 0.105, 0.111)[row]

    def observe(_):
        if tag == "r23":
            a._camera = copy(c)
            a._camera.wrists = Camera(a.obs).wrists
            wrist = a._camera.wrists["right"]
            wrist.rgb[:] = [139, 79, 54]
            render_lip(wrist, hole, height)

    moves, count = trace(a, a.run(), observe)
    if tag == "r23":
        assert len(select(moves, "rim parallax")) == 1
    assert (count + 7) // 8 <= 125
    assert len(select(moves, "pinch")) == 4 and not select(moves, "miss")
    assert len(select(moves, "insert")) == len(select(moves, "open")) == 4
    assert moves[-1].label == "home" and moves[-1].goals.keys() == c.robot.keys()
    for side, (q, opening) in moves[-1].goals.items():
        np.testing.assert_allclose(q, a.home[side + "_arm_joint_state"])
        assert opening == 1
    assert all(a.hold[s + "_ee_joint_state"][0] == 1 for s in c.robot)
    hold = a.home.copy()
    index = 0
    staged = None
    for step in moves:
        side, (_, aperture) = next(iter(step.goals.items()))
        if step.label in ("tube hover", "relay hover"):
            probe, _ = scene()
            run(probe, iter([step, None]))
            src = tools[index][0] if staged is None else staged
            _, valid = Camera(probe.obs).wrist_metric_patch(
                side, src, 0.009, 0.026, 1000, True
            )
            assert np.mean(valid > 0) > 0.95
        if step.label in ("grip tube", "relay touch"):
            assert aperture * 0.088 * np.linalg.norm(tip(c, step)[1][:2, 1]) >= 0.045
        if step.label in ("relay grip", "pinch"):
            src, yaw, length = tools[index]
            p, r = tip(c, step)
            assert aperture == 0 and 0.0079 <= p[2] <= 0.012
            # At reach limits the planner may slide 6 mm along the same
            # shaft. Its lower endpoint must stay fixed in world space.
            shift = p[:2] - (src if staged is None else staged)
            slide = shift @ direction(yaw)
            assert -0.0065 < slide < 0.0005
            assert abs(shift @ direction(yaw + np.pi / 2)) < 0.002
            length += slide
            local = r.T @ np.r_[direction(yaw), 0]
            assert abs(local[1]) < 0.001
        if step.label == "relay release":
            p, r = tip(c, step)
            staged = p[:2]
            np.testing.assert_allclose(r @ local, np.r_[direction(yaw), 0], atol=0.001)
        if step.label in ("vertical", "open"):
            p, r = tip(c, step)
            np.testing.assert_allclose(r @ local, [0, 0, 1], atol=0.001)
            assert np.linalg.norm(p[:2] - hole) < 0.002
            if step.label == "vertical":
                assert p[2] - length >= height + 0.080
            else:
                assert height - 0.026 <= p[2] - length <= height - 0.012
                assert p[2] >= height + 0.060 and aperture > 0.5
                index += 1
                staged = None
        for label in interpolate(hold, step):
            if tag in ("r23", "r24"):
                for moving in step.goals:
                    assert_hand_clear(c, hold, moving, hole, height)
                    if tag == "r24":
                        p, r = chain(
                            hold[moving + "_arm_joint_state"], c.robot[moving]
                        )[-1]
                        tcp = p + TIP * r[:, 0]
                        if (
                            np.linalg.norm(tcp[:2] - hole) < 0.15
                            and tcp[2] - c.z < height + 0.055
                        ):
                            # Only vertical pickup/lift is allowed below
                            # transit height, directly over the active pen.
                            assert index < len(tools)
                            assert np.linalg.norm(tcp[:2] - tools[index][0]) < 0.002
            if label in (
                "turn clear of rim",
                "vertical",
                "align hole",
                "guide",
                "enter",
                "insert",
                "open",
                "withdraw",
                "up",
            ):
                p, r = chain(hold[side + "_arm_joint_state"], c.robot[side])[-1]
                tcp = p + TIP * r[:, 0]
                lower = tcp - length * (r @ local)
                distance = np.linalg.norm(lower[:2] - hole)
                if label in ("turn clear of rim", "vertical"):
                    if distance < 0.055:
                        assert lower[2] - c.z >= height + 0.080
                else:
                    assert distance < 0.002
                    assert np.linalg.norm(tcp[:2] - hole) < 0.002
                    np.testing.assert_allclose(r @ local, [0, 0, 1], atol=0.001)
                    # 15 mm half-width against the inscribed radius of
                    # a 33 mm octagon, including both shaft endpoints.
                    assert distance + 0.015 < 0.033 * np.cos(np.pi / 8)
                if label in ("open", "withdraw", "up"):
                    assert aperture > 0.5
                else:
                    assert aperture == 0


@pytest.mark.parametrize(
    "kind,color",
    [
        ("white", (239, 238, 233)),
        ("black", (23, 24, 22)),
        ("gold", (31, 28, 24)),
        ("purple", (116, 41, 182)),
        ("cyan", (180, 229, 246)),
        ("yellow", (247, 222, 21)),
        ("pink", (245, 90, 148)),
        ("green", (70, 222, 98)),
    ],
)
def test_official_ends_when_reversed(kind, color):
    c = SimpleNamespace(
        z=0, project=lambda xyz: xyz[..., :2] * [1000, -1000] + [100, 30]
    )
    width = 5 if kind in ("white", "black", "gold") else 10
    img = np.full((61, 201, 3), (144, 80, 46), np.uint8)
    img[30 - width : 31 + width, 30:171] = color
    if kind == "gold":
        img[25:36, 32:35] = img[25:36, 165:168] = (233, 183, 48)
        img[25:29, 123:165] = (235, 185, 39)
    elif kind in ("white", "black"):
        img[25:36, 30:34] = 12
        img[25:36, 34:54] = 238
        if kind == "black":
            img[25:36, 151:156] = 244
    else:
        img[20:41, 128:131] = np.array(color) // 2
        img[20:22, 144:171] = img[39:41, 144:171] = (144, 80, 46)
    obj = SimpleNamespace(xy=np.zeros(2), jaw=-np.pi / 2, w=width * 0.002, l=0.14)
    for sign in (1, -1):
        c.rgb = img[:, ::sign].copy()
        assert sign * pens.pen_end(c, obj)[0] > 0.999


@pytest.mark.parametrize("center", [(-0.18, 0.11), (0.33, 0.16), (0.12, -0.09)])
def test_metric_octagonal_rim(center):
    _, c = scene()
    center = np.array(center)
    for radius, rgb in [(0.041, (238, 132, 26)), (0.033, (126, 52, 9))]:
        xy = [center + radius * direction(t) for t in np.arange(8) * np.pi / 4 + 0.19]
        uv = c.project(np.c_[xy, np.full(8, c.z + 0.105)])
        cv2.fillConvexPoly(c.rgb, np.rint(uv).astype("i"), rgb)
    measured = pens.rim_center(c, 0.105)
    assert np.linalg.norm(measured - center) < 0.003


@pytest.mark.parametrize("row", [0, 1, 2])
def test_empty_pinch_reacquires_same_pen(row):
    a, c = replay("r18", row)
    feedback = iter([0.0])
    a.aperture = lambda side: next(feedback, 0.18)
    steps, count = trace(a, a.run())
    picks = [s for s in steps if s.label in ("pinch", "relay grip")]
    assert len(select(steps, "miss")) == 1
    assert len(select(steps, "insert")) == 4 and count <= 1100
    assert picks[0].label == picks[1].label
    first, second = [tip(c, s)[0] for s in picks[:2]]
    assert 0.005 < np.linalg.norm(first - second) < 0.015
    assert second[2] < first[2]


@pytest.mark.parametrize("row", [0, 2, 3], ids=["ep4", "ep9", "ep0"])
def test_r24_final_table(row):
    _, c = replay("r24", row)
    hole, _ = pens.pen_scene(c)
    _, late = scene(row, "r24_fill_pen_holder_hw", 3)
    _, remaining = pens.pen_scene(late, hole, cleanup=True)
    if row != 3:
        assert not remaining  # protruding caps are not a tabletop target
        return
    ((p, yaw, length),) = remaining
    np.testing.assert_allclose(c.project([*p, c.z + 0.008]) / 2, [141, 119], atol=2)
    assert 0.09 < np.linalg.norm(p - hole) < 0.13
    assert direction(yaw)[1] > 0.9 and 0.08 < length < 0.10


def test_r24_ep0_rescan_after_three_misses():
    a, c = replay("r24", 3)
    _, late = scene(3, "r24_fill_pen_holder_hw", 3)
    # Two empty pinches, three successful transfers and an empty first
    # cleanup pinch. The cyan pen stays put through the next observation.
    feedback = iter([0, 0] + [0.19] * 6 + [0])
    a.aperture = lambda side: next(feedback, 0.19)

    def program():
        placements = 0
        for step in a.run():
            if step is not None:
                if step.label == "open":
                    placements += 1
                if step.label == "clear view" and placements == 3:
                    a._camera = late
                if step.label == "rescan" and placements == 4:
                    # No success image exists for ep0. Remove the recovered
                    # marker from this simulated post-release observation.
                    late.rgb[208:278, 252:302] = (144, 80, 46)
            yield step

    steps, n = trace(a, program())
    assert len(select(steps, "miss")) == 3
    assert len(select(steps, "rescan")) == 2
    assert len(select(steps, "insert")) == len(select(steps, "open")) == 4
    assert n <= 125 * 8 and steps[-1].label == "home"
    third, last = select(steps, "pinch")[-2:]
    p, q = (tip(c, s)[0] for s in (third, last))
    assert 0.005 < np.linalg.norm(p - q) < 0.025
    np.testing.assert_allclose(c.project([*q[:2], c.z + 0.008]) / 2, [140, 121], atol=3)


@pytest.mark.parametrize(
    "color", [(180, 229, 246), (116, 41, 182), (239, 238, 233), (26, 23, 21)]
)
def test_close_pen_avoids_wall(color):
    a, c = scene()
    hole = np.array([0.0, -0.10])
    render_lip(c, hole, pens.RIM_Z)
    # Parallel to a wall, 59 mm from the axis. A centered open jaw
    # would extend into the cup even with a perfectly vertical descent.
    mid = hole + [0, 0.059]
    xy = mid + np.array([[-78, 7], [78, 7], [78, -7], [-78, -7]]) / 1000
    uv = c.project(np.c_[xy, np.full(4, c.z + 0.008)])
    cv2.fillConvexPoly(c.rgb, np.rint(uv).astype("i"), color)
    if color == (26, 23, 21):
        clip = mid + np.array([[29, 3], [71, 3]]) / 1000
        a1, a2 = c.project(np.c_[clip, np.full(2, c.z + 0.008)])
        cv2.line(
            c.rgb, np.rint(a1).astype("i"), np.rint(a2).astype("i"), (235, 185, 39), 2
        )
    _, (tool,) = pens.pen_scene(c, hole, cleanup=True)
    if color == (26, 23, 21):
        assert direction(tool[1])[0] > 0.99
    steps, _ = trace(a, pens.insert_pens(a, "left", [tool], hole, free=True))
    (pick,) = select(steps, "pinch")
    (release,) = select(steps, "open")
    p, r = tip(c, pick)
    assert abs(p[1] - mid[1]) < 0.003 and 0.04 < abs(p[0]) < 0.075
    end, upright = tip(c, release)
    local = r.T @ np.r_[direction(tool[1]), 0]
    np.testing.assert_allclose(upright @ local, [0, 0, 1], atol=0.001)
    assert end[2] - (tool[2] + (p[:2] - tool[0]) @ direction(tool[1])) < pens.RIM_Z
    hold = a.home.copy()
    for step in steps:
        for _ in interpolate(hold, step):
            for side in step.goals:
                assert_hand_clear(c, hold, side, hole, pens.RIM_Z)


def test_displaced_pair_at_rear_edge():
    _, c = replay("r18", 2)
    hole, _ = pens.pen_scene(c)
    _, late = scene(2, "r18_fill_pen_holder_hw", 3)
    _, remaining = pens.pen_scene(late, hole, cleanup=True)
    assert len(remaining) == 2
    p, q = sorted(remaining, key=lambda t: t[0][0])
    for tool, pixel in [(p, (119, 74)), (q, (177, 78))]:
        uv = c.project([*tool[0], c.z + 0.008]) / 2
        assert np.linalg.norm(uv - pixel) < 4


def test_long_relay_budget_with_three_empty_pinches():
    a, _ = replay("r18", 2)
    feedback = iter([0.0, 0.19, 0.19, 0.19] * 3)
    a.aperture = lambda side: next(feedback, 0.19)
    labels, count = run(a, a.run())
    assert labels.count("miss") == 3
    assert labels.count("insert") == 4 and labels[-1] == "home"
    assert count <= 1100


def test_wrist_corrects_skew_and_offset():
    _, c = scene()
    image = np.full((111, 111, 3), (138, 74, 44), np.uint8)
    y, x = np.indices(image.shape[:2])
    image[abs(55 - y - 4 - 0.12 * (x - 55)) < 10] = (161, 213, 247)
    valid = np.full_like(image[:, :, 0], 255)
    c.wrist_metric_patch = lambda *args: (image, valid)
    p, yaw, length = pens.barrel_center(c, "left", (np.zeros(2), 0.0, 0.084))
    np.testing.assert_allclose(p, [0, 0.004], atol=0.001)
    assert abs(yaw - np.arctan(0.12)) < 0.03 and length == 0.084


@pytest.mark.parametrize("offset", [-10, 7])
@pytest.mark.parametrize(
    "kind,color,width",
    [
        ("white", (239, 238, 233), 6),
        ("black", (23, 24, 22), 6),
        ("gold", (31, 28, 24), 6),
        ("cyan", (180, 229, 246), 13),
    ],
)
def test_wrist_finds_both_edges_of_displaced_relay(kind, color, width, offset):
    image = np.full((111, 111, 3), (143, 82, 56), np.uint8)
    y, x = np.indices(image.shape[:2])
    distance = 55 - y - offset - 0.09 * (x - 55)
    image[abs(distance) < width] = color
    if kind == "gold":
        image[(distance > 1) & (distance <= 4)] = (255, 211, 42)
        image[(abs(distance) < width) & (abs(x - 60) < 5)] = (255, 221, 64)
    elif kind == "black":
        image[(abs(distance) < 2) & (x > 52)] = 235
    image = cv2.GaussianBlur(image, (3, 3), 0.55)
    valid = np.full(image.shape[:2], 255, np.uint8)
    c = SimpleNamespace(wrist_metric_patch=lambda *args: (image, valid))
    p, yaw, _ = pens.barrel_center(c, "left", (np.zeros(2), 0, 0.095))
    np.testing.assert_allclose(p, [0, offset / 1000], atol=0.001)
    assert abs(yaw - np.arctan(0.09)) < 0.01


def test_tilted_housing_limits_insertion_depth():
    # Same approach, different lengths below the fingers. A short pen
    # needs another wrist pose to get inside before the palm meets the lip.
    tilted = pens.R_side(0.5, -0.55)
    assert pens._release_height(tilted, 0.079) is None
    assert 0.092 <= pens._release_height(tilted, 0.116) <= 0.104
    assert pens._release_height(tilted, 0.116, braced=False) is None
    assert 0.055 <= pens._release_height(pens.R_side(0.5), 0.079) <= 0.067


def test_four_relay_budget():
    # The tracked far-cup view needs both arms for every pen. Include
    # parking, inspection, observation padding and the return home.
    a, c = scene(8, "r5_lh_prec")
    a.obs["instruction"] = "Place every pen into the pen holder."
    hole, tools = pens.pen_scene(c)
    moves, count = trace(a, a.run())
    assert len(tools) == len(select(moves, "relay grip")) == 4
    assert len(select(moves, "pinch")) == len(select(moves, "open")) == 4
    assert count <= 1000 and moves[-1].label == "home"
    for step in select(moves, "open"):
        assert np.linalg.norm(tip(c, step)[0][:2] - hole) < 0.002
    # A direct swing between the parking pose and a far handoff can
    # cross the neighborhood of the cup even when both endpoints are far.
    hold = a.home.copy()
    for step in moves:
        for _ in interpolate(hold, step):
            for side in step.goals:
                p, r = chain(hold[side + "_arm_joint_state"], c.robot[side])[-1]
                tcp = p + TIP * r[:, 0]
                if np.linalg.norm(tcp[:2] - hole) < 0.15:
                    assert tcp[2] - c.z >= pens.RIM_Z + 0.055


def test_skewed_gold_relay_to_rim():
    """Exercise the far-side pickup without needing any diagnostic files."""
    a, c = scene()
    hole = np.array([0.325, 0.130])
    src, yaw, length = np.array([-0.193, 0.117]), 1.55, 0.116
    # Let the shaft roll 9 mm and turn 0.09 rad on the table at handoff.
    actual = yaw + 0.09
    axis = np.r_[direction(actual), 0]

    def patch(side, *args):
        image = np.full((111, 111, 3), (143, 82, 56), np.uint8)
        if side == "right":
            y, x = np.indices(image.shape[:2])
            distance = (55 - y) * axis[0] - (x - 55) * axis[1] - 9
            image[abs(distance) < 6] = (31, 28, 24)
            image[(distance > 1) & (distance < 4)] = (255, 211, 42)
        return image, np.full(image.shape[:2], 255, np.uint8)

    c.wrist_metric_patch = patch
    tool = (src, yaw, length)
    moves, n = trace(a, pens.insert_pens(a, "left", [tool], hole, free=True))
    assert n <= 300 and not select(moves, "miss")
    (lay,) = select(moves, "relay release")
    (pick,) = select(moves, "pinch")
    target = tip(c, lay)[0][:2] + 0.009 * direction(actual + np.pi / 2)
    p, r = tip(c, pick)
    np.testing.assert_allclose(p[:2], target, atol=0.001)
    local = r.T @ axis
    hold = a.home.copy()
    for step in moves:
        for label in interpolate(hold, step):
            if label in ("align hole", "guide", "enter", "insert", "open"):
                pos, frame = chain(hold["right_arm_joint_state"], c.robot["right"])[-1]
                lower = pos + TIP * frame[:, 0] - length * (frame @ local)
                assert np.linalg.norm(lower[:2] - hole) < 0.002
                assert (frame @ local)[2] > 0.9999
    assert len(select(moves, "open")) == 1


@pytest.mark.parametrize("height", [0.097, 0.105, 0.111])
def test_wrist_recovers_mouth_height_and_xy(height):
    a, c = scene()
    center = np.array([0.21, 0.08])
    pixels = c.project([*center, c.z + height])
    estimate = c.xy(pixels, 0.105)
    side = "right"
    view = estimate + 0.08 * (c.robot[side][0][:2] - estimate) / np.linalg.norm(
        c.robot[side][0][:2] - estimate
    )
    q = pens.down(c, side, view, 0.212, 0, a.joints(side))
    run(a, iter([pens.move("inspect rim", side, q, 1), None]))
    c.wrists = Camera(a.obs).wrists
    render_lip(c.wrists[side], center, height)
    hole, rim = pens.measured_rim(c, side, estimate)
    assert np.linalg.norm(hole - center) < 0.002
    assert abs(rim - height) < 0.003
