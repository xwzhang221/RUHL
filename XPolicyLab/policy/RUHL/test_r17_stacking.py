"""Synthetic metric controls and optional head replays. No contact simulation.

When two rankings miss the same object, inspect the pre-ranking pool first.
An isolated top and a full silhouette can disagree on textured tables. These
checks distinguish proposal loss from ranking errors, not slip after a grasp.

R17 block ep8 completed without a lift. The nearby-pair control reproduced
one accepted cube before the sparse-scene change. Keep the cluttered ep4
triple as a positive control. In contrast, both wide-bowl failures and all
packing traces reached lift. Packing ep8 could queue four jobs while aiming
twice at the sneaker. When job counts look right but the scene is unchanged,
check distinct source locations and interpolated motion before relaxing
filters. These probes cannot distinguish a slipped grasp from a collision.

R22 ep8 changed from two cubes to one under a different arm mask. Inspect
both the suppressed fits and the shared parent before relaxing a shape
threshold. For completed four-item queues, compare the pickup tilt and
loaded arc with a staged route on the same RGB. This rules out unreachable
commands on the replay camera, but does not establish contact success.

R24 opening tiles yielded all four block triples with the replay mask,
despite zero queued moves in live ep8 and two misses in ep4. Remove the
dark and pale proposals while keeping their pixels to isolate recovery.
Random bowl ep8 initially yielded two rims. The first six hidden-rim
votes were all fully visible texture. Packing ep6 selected a gripper edge
at (249, 131) for the hammer and ep2 selected the shoe for the brush.
When the queue length is right, test physical source identity, orientation
and post-lift feedback separately before attributing misses to detection.
"""

from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from . import motion, packing, policy, pouring, skills, stacking, vision
from .arm import chain
from .test_hl_a import Replay, agent, execute
from .test_r8_w1 import replay, unseen
from .test_r15_pour import BLACK, DST, SRC, balls, liquid, table
from .test_r15_tower import rectangle

WOOD = (143, 83, 51)
TABLES = [WOOD, (215, 17, 122), (247, 182, 17), (48, 87, 124)]
DIAG = Path(__file__).resolve().parents[3] / "diag"


def cube(c, center, color, grain=False, size=0.041, yaw=0.21):
    axes = np.stack([skills.direction(yaw), skills.direction(yaw + np.pi / 2)])
    corners = vision.VERTS[[0, 2, 6, 4], :2] @ axes * size + center
    low, high = [c.pixels(corners, z) for z in (0, size)]
    cv2.fillConvexPoly(
        c.rgb,
        cv2.convexHull(np.vstack([low, high])),
        tuple(int(v * 0.53) for v in color),
    )
    cv2.fillConvexPoly(c.rgb, high, color)
    if grain:
        for k in range(1, 10):
            segment = np.rint(high[:2] + k / 10 * (high[[3, 2]] - high[:2])).astype(int)
            cv2.line(c.rgb, *segment, tuple(v + (-1) ** k * 34 for v in color), 1)


@pytest.mark.parametrize("surface", TABLES)
def test_cube_family(surface):
    c = table(surface)
    centers = [(-0.216, -0.086), (0.011, -0.053), (0.219, -0.101)]
    cube(c, centers[0], WOOD, True)
    cube(c, centers[1], (21, 21, 20), yaw=-0.37)
    cube(c, centers[2], (211, 190, 138), yaw=0.05)
    # Eraser, calculator, wrench and a row of flat printed tiles.
    rectangle(c, [-0.125, -0.102], (0.022, 0.041), 0.007)
    rectangle(c, [0.31, 0.063], (0.089, 0.149), 0.009, (30, 30, 32))
    rectangle(c, [-0.31, 0.044], (0.019, 0.16), 0.005)
    rectangle(c, [-0.31, 0.113], (0.052, 0.033), 0.005)
    for i in range(8):
        rectangle(
            c,
            [-0.217 + 0.061 * i, 0.083],
            (0.041, 0.041),
            0.002,
            (235, 225, 210),
            angle=i * 0.12,
        )
    group = sorted(stacking.blocks(c, vision.proposals(c)), key=lambda a: a.xy[0])
    np.testing.assert_allclose([a.xy for a in group], centers, atol=0.004)
    np.testing.assert_allclose([a.h for a in group], 0.041, atol=0.003)


def rim(c, xy, d, color):
    t = np.linspace(0, 2 * np.pi, 100)
    uv = c.pixels(np.c_[np.cos(t), np.sin(t)] * d / 2 + xy, 0.42 * d)
    cv2.fillConvexPoly(c.rgb, uv, color)
    cv2.polylines(c.rgb, [uv], True, (160, 129, 83), 2)


def carries(c, steps, a):
    # Probe the interpolated joint arcs, including the two relay halves.
    hold = a.home.copy()
    for step in steps:
        for label in motion.interpolate(hold, step):
            if label == "carry":
                side = next(iter(step.goals))
                p, r = chain(hold[side + "_arm_joint_state"], c.robot[side])[-1]
                yield (p + 0.145 * r[:, 0])[2] - c.z


@pytest.mark.parametrize("surface", TABLES)
def test_wide_bowls(surface):
    c = table(surface)
    c.wrist_metric_patch = unseen
    centers = [(-0.212, -0.038), (0.002, -0.125), (0.216, -0.016)]
    for xy in centers:
        rim(c, xy, 0.16, (229, 224, 219))
    rim(c, [-0.012, 0.12], 0.188, (192, 185, 140))
    rim(c, [0.326, 0.139], 0.105, (12, 15, 20))
    rim(c, [-0.32, 0.135], 0.083, (224, 64, 35))
    jobs = skills.plan(c, vision.proposals(c), "stack bowls")
    assert len(jobs) == 2
    observed = [jobs[0].target.xy] + [j.obj.xy for j in jobs]
    np.testing.assert_allclose(
        sorted(observed, key=lambda v: v[0]), centers, atol=0.006
    )
    height = jobs[0].target.h
    for job in jobs:
        assert job.clearance >= 0.22
        a = agent(c)
        offsets = {s: motion._grasp(job, s, c, False)[0] for s in c.robot}
        steps = execute(a, motion.transfer(a, job))
        assert steps[-1].label == "withdraw"
        assert min(carries(c, steps, a)) >= 0.22
        side = next(iter(steps[0].goals))
        offset = offsets[side]
        assert np.linalg.norm(offset) == pytest.approx(job.obj.l / 2 - 0.0075)
        heights = {}
        for step in steps:
            if step.label in ("pinch", "release", "withdraw"):
                p, r = chain(step.goals[side][0], c.robot[side])[-1]
                tip = p + 0.145 * r[:, 0]
                heights[step.label] = tip[2]
                center = job.obj.xy if step.label == "pinch" else job.dst
                np.testing.assert_allclose(tip[:2] - offset, center, atol=0.0005)
        gap = heights["release"] - heights["pinch"] + job.obj.h - height
        expected = max(0.010, 0.017 + job.obj.h - height, 0.43 * job.obj.h - 0.012)
        assert gap == pytest.approx(expected, abs=0.0005)
        assert heights["withdraw"] > heights["release"]
        height += 0.3 * job.obj.h


def carton(yaw, surface, empty=False):
    c = table(surface)
    center = np.array([0.017, 0.022])
    for dims, color in [
        ((0.212, 0.16), (178, 134, 80)),
        ((0.162, 0.121), (64, 41, 20)),
    ]:
        rectangle(c, center, dims, 0.095, color, angle=yaw)
    for axis in (0, 1):
        for sign in (-1, 1):
            angle = yaw + axis * np.pi / 2
            p = center + sign * (0.134 if not axis else 0.108) * skills.direction(angle)
            rectangle(
                c,
                p,
                (0.054, 0.151 if not axis else 0.202),
                0.095,
                (213, 174, 116),
                angle=angle,
            )
    centers = [(-0.393, -0.071), (0.24, -0.168), (-0.184, -0.157), (0.401, -0.071)]
    if empty:
        return c, center, centers
    for xy, dims, color, z in zip(
        centers,
        [(0.06, 0.144), (0.052, 0.106), (0.014, 0.122), (0.018, 0.128)],
        [(28, 101, 96), (43, 45, 52), (224, 164, 97), (190, 220, 239)],
        [0.02, 0.017, 0.008, 0.007],
    ):
        rectangle(c, xy, dims, z, color)
    rectangle(c, [-0.184, -0.096], (0.048, 0.018), 0.008, (60, 66, 76))
    return c, center, centers


@pytest.mark.parametrize(
    "yaw,surface", [(0.42, WOOD), (-1.06, TABLES[1]), (1.48, TABLES[3])]
)
def test_carton_and_edge_jobs(yaw, surface):
    c, center, centers = carton(yaw, surface)
    for xy, dims in [
        ([-0.32, 0.14], [0.085, 0.123]),
        ([0.28, 0.135], [0.065, 0.09]),
        ([-0.06, -0.21], [0.017, 0.158]),
        ([0.103, -0.125], [0.028, 0.035]),
    ]:
        rectangle(c, xy, dims, 0.005, (25, 30, 40), angle=0.32)
    items = vision.proposals(c)
    box = skills._carton(c, items)
    np.testing.assert_allclose(box[0], center, atol=0.009)
    assert abs(box[1] @ skills.direction(yaw)) > 0.98
    jobs = skills.plan(c, items, "place all objects into the box")
    assert len(jobs) == 4
    a = agent(c)
    for job, xy in zip(jobs, centers):
        assert job.clearance >= 0.26
        np.testing.assert_allclose(job.obj.xy, xy, atol=0.012)
        np.testing.assert_array_less(
            abs(np.stack(box[1:]) @ (job.dst - center)), [0.020, 0.052]
        )
        front = packing.front_axis(c, job.obj)
        axes = np.stack(
            [skills.direction(job.turn), skills.direction(job.turn + np.pi / 2)], 1
        )
        np.testing.assert_allclose(axes @ front, -box[1], atol=1e-5)
        steps = execute(a, motion.transfer(a, job))
        assert steps and steps[-1].label == "withdraw"
        assert min(carries(c, steps, a)) >= 0.26
        release = steps[-2]
        side = next(iter(release.goals))
        p, r = chain(release.goals[side][0], c.robot[side])[-1]
        z = 0.16 if job.mode == "place" else 0.13
        np.testing.assert_allclose(p + 0.145 * r[:, 0], [*job.dst, z], atol=0.0005)
    assert a.frames <= 1100


@pytest.mark.parametrize("is_balls", [True, False])
def test_unbroken_vessels(is_balls):
    c = balls(BLACK, 0.19, 0.035) if is_balls else liquid(height=0.22)
    items = vision.proposals(c)
    assert any(a.l > 0.13 for a in items)
    (job,) = skills.vessels(c, items, "pour balls" if is_balls else "pour liquid")
    assert job.mode == "pour"
    a = agent(c)
    assert execute(a, pouring.pour(a, job))[-1].label == "withdraw"
    np.testing.assert_allclose(job.obj.xy, SRC, atol=0.006)
    np.testing.assert_allclose(job.dst, DST, atol=0.006)
    if is_balls:
        (recovered,) = skills.vessels(c, [], "pour balls")
        np.testing.assert_allclose(recovered.dst, DST, atol=0.006)
    else:
        assert skills.vessels(c, [], "pour liquid")[0].obj.h == pytest.approx(
            0.22, abs=0.006
        )


def block_pixels(c, group):
    return sorted((c.project([*a.xy, a.h / 2]) / 2).tolist() for a in group)


def head(name, row):
    if not (DIAG / (name + ".jpg")).exists():
        pytest.skip("local diagnostic sheet unavailable")
    if not name.startswith("r17_"):
        return replay(row, name)
    # Replay(row) loads an unrelated R4 sheet before replacing its RGB.
    # Read this sheet alone so the R17 probes work in a fresh checkout.
    c = Replay()
    tile = cv2.imread(str(DIAG / (name + ".jpg")))[240 * row : 240 * (row + 1), :320]
    c.rgb = cv2.resize(tile[:, :, ::-1], (640, 480))
    c.rgb[:46] = WOOD
    c.wrist_metric_patch = unseen
    if "pack" in name:
        # Approximate the two home grippers. Keep the gap between their
        # fingers visible, including the partly hidden tool on the left.
        arm = [
            (0, 264),
            (74, 264),
            (99, 239),
            (110, 294),
            (139, 294),
            (152, 237),
            (166, 254),
            (171, 306),
            (118, 310),
            (127, 480),
            (0, 480),
        ]
        for edge in (0, 640):
            cv2.fillPoly(c.mask, [np.int32([(abs(edge - x), y) for x, y in arm])], 255)
        c.mask[405:] = 255
    return c


@pytest.mark.parametrize(
    "random,row,pixels",
    [
        (False, 1, [(85, 131), (103, 103), (162, 104)]),
        (False, 2, [(151, 108), (204, 103), (239, 111)]),
        (False, 3, [(75, 102), (109, 101), (205, 110)]),
        (True, 0, [(150, 110), (218, 102), (243, 118)]),
        (True, 1, [(83, 115), (224, 140), (241, 112)]),
        (True, 2, [(88, 130), (172, 105), (194, 132)]),
        (True, 3, [(97, 122), (149, 104), (234, 103)]),
    ],
)
def test_visible_cube_triples(random, row, pixels):
    name = "final_stack_blocks" + ("_random" if random else "") + "_hw"
    c = head(name, row)
    group = stacking.blocks(c, vision.proposals(c))
    np.testing.assert_allclose(block_pixels(c, group), pixels, atol=4)


@pytest.mark.parametrize("row", range(4))
def test_bowl_replays(row):
    c = head("final_stack_bowls_hw", row)
    jobs = skills.stack(c, vision.proposals(c), "stack bowls")
    assert len(jobs) == 2
    for job in jobs:
        a = agent(c)
        steps = execute(a, motion.transfer(a, job))
        assert steps[-1].label == "withdraw"
        assert min(carries(c, steps, a)) > 0.22


@pytest.mark.parametrize(
    "row,pixels",
    [
        (0, [(250, 116), (197, 119), (133, 136), (60, 114)]),
        (1, [(115, 123), (208, 133), (244, 111), (79, 118)]),
        (2, [(77, 143), (266, 124), (160, 126), (71, 111)]),
    ],
)
def test_pack_replays(row, pixels):
    c = head("final_pack_objects_into_box_hw", row)
    jobs = skills.plan(c, vision.proposals(c), "place all the objects into the box")
    assert len(jobs) == 4
    a = agent(c)
    for j, expected in zip(jobs, pixels):
        point = c.project([*j.obj.xy, j.obj.h / 2]) / 2
        # The left shoe in the last tile is partly masked by the arm.
        np.testing.assert_allclose(
            point, expected, atol=12 if row == 2 and j == jobs[0] else 5
        )
        steps = execute(a, motion.transfer(a, j))
        assert steps[-1].label == "withdraw"
        assert min(carries(c, steps, a)) >= 0.24
    assert a.frames < 1300


@pytest.mark.parametrize(
    "name,row,text,expected",
    [
        ("r11_pour_balls_into_vase_hw", 1, "pour balls", (222, 77)),
        ("r11_pour_liquid_into_cup_hw", 3, "pour liquid", (153, 96)),
    ],
)
def test_pour_replays(name, row, text, expected):
    c = head(name, row)
    (job,) = skills.vessels(c, vision.proposals(c), text)
    a = agent(c)
    assert execute(a, pouring.pour(a, job))[-1].label == "withdraw"
    np.testing.assert_allclose(c.project([*job.dst, job.z]) / 2, expected, atol=3)


def test_wrist_on_both_sides_of_carry():
    c = table(WOOD)
    for xy in ((-0.16, -0.09), (0.012, -0.08), (0.162, -0.11)):
        cube(c, xy, (205, 198, 170), yaw=0)
    job = skills.stack(c, vision.proposals(c), "stack blocks")[0]
    views = []

    def wrist(side, xy, z, half, ppm, with_mask):
        views.append(z)
        n = round(half * ppm)
        patch = np.full((2 * n + 1, 2 * n + 1, 3), WOOD, np.uint8)
        dx = 6 if len(views) == 1 else -5
        cv2.rectangle(
            patch, (n - 20 + dx, n - 20), (n + 20 + dx, n + 20), (33, 33, 33), -1
        )
        return patch, np.full(patch.shape[:2], 255, np.uint8)

    c.wrist_metric_patch = wrist
    a = agent(c)
    src = job.obj.xy.copy()
    steps = execute(a, motion.transfer(a, job))
    assert len(views) == 2
    for label, expected in [
        ("pinch", src + [0.006, 0]),
        ("release", job.dst + [-0.005, 0]),
    ]:
        step = next(s for s in steps if s.label == label)
        side = next(iter(step.goals))
        p, r = chain(step.goals[side][0], c.robot[side])[-1]
        np.testing.assert_allclose((p + 0.145 * r[:, 0])[:2], expected, atol=0.002)


@pytest.mark.parametrize("surface", TABLES)
def test_tiles_alone_are_not_a_tower(surface):
    c = table(surface)
    for i in range(8):
        rectangle(
            c,
            [-0.217 + 0.061 * i, 0.083],
            (0.041, 0.041),
            0.002,
            (235, 225, 210),
            angle=i * 0.12,
        )
    assert not skills.stack(c, vision.proposals(c), "stack blocks")


def test_pack_feedback():
    c, _, _ = carton(0.42, WOOD)
    planned = skills.pack(c, vision.proposals(c))
    # The transfer primitive samples the real ee_joint_state after lift.
    a = agent(c)
    del a.aperture
    a.obs = {"state": {s + "_ee_joint_state": [0.0] for s in c.robot}}

    def transfer_with_retry():
        for step in motion.transfer(a, planned[-1]):
            yield step
            if step and step.label == "miss":
                a.obs["state"][next(iter(step.goals)) + "_ee_joint_state"] = [0.18]

    steps = execute(a, transfer_with_retry())
    assert [s.label for s in steps].count("miss") == 1
    assert steps[-1].label == "withdraw"
    # Only a displaced brush remains visible outside the carton.
    fresh, _, _ = carton(0.42, WOOD, empty=True)
    rectangle(fresh, [0.38, -0.073], (0.018, 0.128), 0.007, (190, 220, 239))
    a = agent(c)
    steps = execute(a, skills.retry_pack(a, planned), [fresh])
    assert sum(s.label == "release" for s in steps) == 1
    pinch = next(s for s in steps if s.label == "pinch")
    side = next(iter(pinch.goals))
    p, r = chain(pinch.goals[side][0], c.robot[side])[-1]
    np.testing.assert_allclose((p + 0.145 * r[:, 0])[:2], [0.38, -0.073], atol=0.003)
    empty, _, _ = carton(0.42, WOOD, empty=True)
    assert [s.label for s in execute(a, skills.retry_pack(a, planned), [empty])] == [
        "clear view"
    ]


def tip(c, step):
    side = next(iter(step.goals))
    p, r = chain(step.goals[side][0], c.robot[side])[-1]
    return p + 0.145 * r[:, 0] - [0, 0, c.z]


def check_stack(c, items, bowls=False):
    """Check the complete commanded stack, assuming the grasp stays rigid."""
    c.wrist_metric_patch = unseen
    jobs = skills.plan(c, items, "stack bowls" if bowls else "stack blocks")
    assert len(jobs) == (3 if jobs[0].target is None else 2)
    a = agent(c)
    target = jobs[0].dst.copy()
    for job in jobs:
        steps = execute(a, motion.transfer(a, job))
        assert steps[-1].label == "withdraw"
        pinch, release = [tip(c, s) for s in steps if s.label in ("pinch", "release")]
        offset = pinch[:2] - job.obj.xy
        if bowls:
            inset = 0.0075 if job.obj.l > 0.14 else 0.0035
            assert np.linalg.norm(offset) == pytest.approx(job.obj.l / 2 - inset, abs=0.0005)
            assert min(carries(c, steps, a)) >= 0.22
            assert [s.label for s in steps][-3:] == [
                "unload rim",
                "release",
                "withdraw",
            ]
            # Shared IK has a 17 mm minimum rise between pickup and release.
            rise = max(0.017, job.target.h - job.obj.h + 0.010)
            if job.obj.l > 0.14:
                rise = max(rise, job.target.h - pinch[2] - 0.012)
            np.testing.assert_allclose(release[2] - pinch[2], rise, atol=0.0005)
            np.testing.assert_allclose(job.dst, target, atol=0.006)
        else:
            np.testing.assert_allclose(offset, 0, atol=0.0005)
            np.testing.assert_allclose(
                release[2] - pinch[2], job.z + 0.003, atol=0.0005
            )
        np.testing.assert_allclose(release[:2] - offset, job.dst, atol=0.0005)


@pytest.mark.parametrize("size,yaw", [(0.035, 0), (0.041, 0.2), (0.048, 0.5)])
def test_nearby_black_white_and_wood(size, yaw):
    # The black and white silhouettes can merge into an elongated parent.
    c = table(WOOD)
    centers = [(-0.245, 0.01), (-0.20, -0.062), (0.24, 0.01)]
    for xy, col in zip(centers, [(25, 22, 20), (241, 240, 236), (206, 161, 100)]):
        cube(c, xy, col, size=size, yaw=yaw)
    items = vision.proposals(c)
    group = sorted(stacking.blocks(c, items), key=lambda a: a.xy[0])
    np.testing.assert_allclose([a.xy for a in group], centers, atol=0.006)
    check_stack(c, items)


@pytest.mark.parametrize(
    "random,row,pixels",
    [
        (False, 0, [(225, 148), (233, 110), (255, 133)]),
        (False, 1, [(90, 106), (102, 123), (226, 106)]),
        (False, 2, [(128, 106), (224, 128), (249, 130)]),
        (False, 3, [(108, 131), (235, 126), (266, 123)]),
        (True, 0, [(97, 122), (149, 104), (235, 104)]),
        (True, 1, [(57, 133), (195, 116), (257, 111)]),
        (True, 2, [(143, 106), (210, 118), (240, 122)]),
        (True, 3, [(150, 110), (218, 103), (243, 118)]),
    ],
)
def test_r17_cube_replays(random, row, pixels):
    c = head("r17_stack_blocks" + ("_random" if random else "") + "_hw", row)
    items = vision.proposals(c)
    group = sorted(stacking.blocks(c, items), key=lambda a: a.xy[0])
    np.testing.assert_allclose(
        [c.project([*a.xy, a.h / 2]) / 2 for a in group], pixels, atol=4
    )
    check_stack(c, items)


@pytest.mark.parametrize("size", [0.025, 0.041, 0.048])
def test_two_displaced_tops_behind_finger(size):
    c = table(WOOD)
    for xy in ((-0.16, -0.09), (0, -0.12), (0.16, -0.11)):
        cube(c, xy, (214, 175, 118), size=size, yaw=0)
    jobs = skills.stack(c, vision.proposals(c), "stack blocks")
    assert len(jobs) == 2
    a = agent(c)
    for j, delta in zip(jobs, ([7, -5], [-6, 4])):

        def wrist(side, xy, z, half, ppm, with_mask, delta=delta, dst=j.dst):
            if z < 1.5 * size and np.linalg.norm(xy - dst) > 0.03:
                return unseen(side, xy, z, half, ppm, with_mask)
            n = round(half * ppm)
            rgb = np.full((2 * n + 1, 2 * n + 1, 3), WOOD, np.uint8)
            center = n + np.array(delta)
            r = round(size * ppm / 2)
            cv2.rectangle(rgb, center - r, center + r, (230, 225, 211), -1)
            mask = np.full(rgb.shape[:2], 255, np.uint8)
            mask[:, center[0] + r - 1 :] = 0
            return rgb, mask

        c.wrist_metric_patch = wrist
        steps = execute(a, motion.transfer(a, j))
        xy = tip(c, steps[-2])[:2]
        assert np.linalg.norm(xy - j.dst - delta * np.array([0.001, -0.001])) < 0.002


@pytest.mark.parametrize("color", [(218, 231, 245), (232, 225, 243)])
@pytest.mark.parametrize("diameter", [0.08, 0.16, 0.22])
def test_rim_diameter_range(color, diameter):
    c = table(WOOD)
    centers = [(-0.25, -0.05), (0, -0.14), (0.25, -0.05)]
    for xy in centers:
        rim(c, xy, diameter, color)
    items = vision.proposals(c)
    group = sorted(vision.bowls(c, items), key=lambda a: a.xy[0])
    np.testing.assert_allclose([a.xy for a in group], centers, atol=0.006)
    np.testing.assert_allclose([a.w for a in group], diameter, atol=0.007)
    check_stack(c, items, True)


@pytest.mark.parametrize(
    "row,pixels",
    [
        (0, [(94, 108), (171, 124), (218, 103)]),
        (1, [(72, 126), (144, 110), (198, 85)]),
        (2, [(101, 110), (212, 147), (262, 116)]),
        (3, [(113, 94), (181, 85), (223, 126)]),
    ],
)
def test_r17_bowl_replays(row, pixels):
    c = head("r17_stack_bowls_hw", row)
    items = vision.proposals(c)
    group = sorted(vision.bowls(c, items), key=lambda a: a.xy[0])
    np.testing.assert_allclose(
        [c.project([*a.xy, a.h]) / 2 for a in group], pixels, atol=4
    )
    check_stack(c, items, True)


def check_carton_path(c):
    """Run the policy including switches and relays with ideal grasp feedback."""
    a = agent(c)
    a.obs = {
        "instruction": "Place all the objects into the box with their front sides facing left."
    }
    steps = execute(a, a.run())
    assert a.frames <= 1100
    assert min(carries(c, steps, a)) >= 0.27
    items = vision.proposals(c)
    center = skills._carton(c, items)[0]
    jobs = skills.pack(c, items)
    releases = []
    turn = 0.0
    for i, s in enumerate(steps):
        if s.label not in ("pinch", "release"):
            continue
        side = next(iter(s.goals))
        axis = chain(s.goals[side][0], c.robot[side])[-1][1][:2, 1]
        angle = np.arctan2(axis[1], axis[0])
        if s.label == "pinch":
            turn -= angle
            continue
        turn += angle
        p = tip(c, s)
        if p[2] < 0.05:  # Intermediate table handoff on a cross-arm path.
            assert np.linalg.norm(p[:2] - center) > 0.16
            continue
        job = jobs[len(releases)]
        assert np.cos(turn - job.turn) > 0.999
        turn = 0.0
        releases.append(p)
        np.testing.assert_allclose(p[:2], job.dst, atol=0.0005)
        assert p[2] == pytest.approx(0.16 if job.mode == "place" else 0.13, abs=0.0005)
        assert steps[i + 1].label == "withdraw"
        up = tip(c, steps[i + 1])
        assert up[2] >= 0.26
        np.testing.assert_allclose(up[:2], p[:2], atol=0.0005)
    assert len(releases) == 4
    assert steps[-1].label == "home"


@pytest.mark.parametrize(
    "row,pixels",
    [
        (0, [(100, 142), (218, 112), (168, 136), (181, 108)]),
        (1, [(262, 105), (226, 106), (66, 136), (160, 143)]),
        (2, [(196, 148), (124, 152), (62, 136), (101, 133)]),
    ],
)
def test_r17_pack_replays(row, pixels):
    c = head("r17_pack_objects_into_box_hw", row)
    items = vision.proposals(c)
    roles = skills._contents(c, items, skills._carton(c, items))
    assert list(roles) == ["shoe", "car", "hammer", "brush"]
    np.testing.assert_allclose(
        [c.project([*a.xy, a.h / 2]) / 2 for a in roles.values()], pixels, atol=5
    )
    check_carton_path(c)


@pytest.mark.parametrize(
    "color,surface",
    [
        ((181, 12, 28), (177, 22, 22)),
        ((30, 111, 115), WOOD),
        ((229, 227, 222), (35, 61, 88)),
    ],
)
def test_long_shoe_black_car_at_opposite_edges(color, surface):
    c, _, _ = carton(0.15, surface, empty=True)
    centers = [(-0.44, -0.09), (0.44, -0.07), (-0.198, -0.17), (0.22, -0.16)]
    for xy, dims, col, z, angle in zip(
        centers,
        [(0.073, 0.22), (0.055, 0.114), (0.014, 0.132), (0.018, 0.13)],
        [color, (11, 10, 8), (225, 156, 76), (230, 226, 235)],
        [0.023, 0.018, 0.008, 0.007],
        [0.22, -0.15, 0.15, -0.3],
    ):
        rectangle(c, xy, dims, z, col, angle)
    rectangle(c, [-0.207, -0.106], (0.048, 0.018), 0.008, (52, 60, 70), angle=0.15)
    jobs = skills.pack(c, vision.proposals(c))
    np.testing.assert_allclose([j.obj.xy for j in jobs], centers, atol=0.006)
    check_carton_path(c)


@pytest.mark.parametrize("level", [1, 2])
def test_held_cube_hides_support_in_wrist(level):
    c = table(WOOD)
    c.wrist_metric_patch = unseen
    estimate = np.array([0.0, -0.14])
    actual = estimate + [0.005, -0.004]
    z = level * 0.041
    rectangle(c, actual, (0.041, 0.041), z, (240, 232, 223), angle=-0.15)

    def refine():
        return vision.wrist_servo_refine(
            c, "left", estimate, z, 0.041, -0.15, placing=True
        )[0]

    assert np.linalg.norm(refine() - actual) < 0.002
    c.mask[:] = 255
    np.testing.assert_array_equal(refine(), estimate)


@pytest.mark.parametrize("diameter", [0.08, 0.16, 0.22])
def test_wrist_lip_plane_and_radius(diameter):
    c = table(WOOD)
    h = 0.42 * diameter
    planes = []

    def wrist(side, xy, z, half, ppm, with_mask):
        planes.append(z)
        n = round(half * ppm)
        rgb = np.full((2 * n + 1, 2 * n + 1, 3), WOOD, np.uint8)
        cv2.circle(rgb, (n + 5, n - 4), round(diameter * ppm / 2), (224, 238, 250), -1)
        mask = np.full(rgb.shape[:2], 255, np.uint8)
        mask[: n // 2] = 0
        return rgb, mask

    c.wrist_metric_patch = wrist
    for level in (0, 1, 2):
        width = diameter if level else diameter / 0.88
        z = h if not level else (1 + 0.30 * (level - 1)) * h + 0.005 - 0.31 * h
        xy, span, _ = vision.wrist_servo_refine(
            c, "left", np.zeros(2), z, width, 0, True, bool(level)
        )
        np.testing.assert_allclose(xy, [0.005, 0.004], atol=0.001)
        assert span == pytest.approx(width)
    np.testing.assert_allclose(planes, [h, h, 1.3 * h])


def test_r24_tower_bytes():
    """Freeze both functions, including comments and intervening whitespace."""
    from hashlib import sha256

    source = Path(skills.__file__).read_bytes()
    tower = source[source.index(b"def tower(") : source.index(b"def vessels(")]
    assert sha256(tower).hexdigest() == (
        "2d4f6ebb73e066fc0e339a84b0dbfdaf182e183f68f3cf5a9310c2062cb66169"
    )


def r22_head(task, row, column=0, *, version=22):
    path = DIAG / f"r{version}_{task}_hw.jpg"
    if not path.exists():
        pytest.skip(f"local R{version} diagnostic sheet unavailable")
    c = Replay()
    x, y = 320 * column, 240 * row
    tile = cv2.imread(str(path))[y : y + 240, x : x + 320, ::-1]
    c.rgb = cv2.resize(tile, (640, 480))
    c.rgb[:46] = WOOD
    c.wrist_metric_patch = unseen
    # The H 0% tiles precede clear_view. Preserve the visible space
    # between the fingers in all rows, including the partly hidden shoe.
    arm = [
        (0, 136),
        (16, 136),
        (25, 133),
        (41, 133),
        (48, 120),
        (50, 122),
        (48, 134),
        (57, 134),
        (60, 144),
        (72, 144),
        (76, 121),
        (79, 122),
        (86, 151),
        (83, 154),
        (50, 154),
        (62, 170),
        (58, 240),
        (0, 240),
    ]
    for side in (0, 320):
        cv2.fillPoly(
            c.mask, [np.int32([(abs(side - x) * 2, y * 2) for x, y in arm])], 255
        )
    c.mask[406:] = 255
    return c


@pytest.mark.parametrize(
    "row,pixels",
    [
        (0, [(225, 148), (233, 110), (255, 133)]),
        (1, [(91, 106), (102, 123), (226, 106)]),
        (2, [(128, 106), (224, 128), (249, 129)]),
        (3, [(59, 112), (201, 134), (258, 127)]),
    ],
    ids=["success", "ep8", "ep9", "ep4"],
)
def test_r22_block_routes(row, pixels):
    c = r22_head("stack_blocks", row)
    items = vision.proposals(c)
    group = sorted(stacking.blocks(c, items), key=lambda a: a.xy[0])
    np.testing.assert_allclose(block_pixels(c, group), pixels, atol=3)
    check_stack(c, items)
    jobs = skills.stack(c, items, "stack the three blocks")
    assert jobs[-1].z == pytest.approx(2 * group[0].h)
    a = agent(c)
    for j in jobs:
        release = execute(a, motion.transfer(a, j))[-2]
        side = next(iter(release.goals))
        rotation = chain(release.goals[side][0], c.robot[side])[-1][1]
        assert rotation[2, 0] < -0.999
    if row == 1:
        # With a wider robot mask, the scene becomes sparse. Before
        # cross-scale selection a 46 mm white lid displaced the 29 mm fit.
        c = head("r22_stack_blocks_hw", row)
        group = sorted(stacking.blocks(c, vision.proposals(c)), key=lambda a: a.xy[0])
        np.testing.assert_allclose(block_pixels(c, group), pixels, atol=3)


@pytest.mark.parametrize(
    "row,top_pixel,loose_index",
    [(2, (146.5, 110), 1), (3, (146.5, 106.5), 0)],
    ids=["ep9", "ep4"],
)
def test_r22_last_cube_after_two_misses(row, top_pixel, loose_index):
    start = r22_head("stack_blocks", row)
    c = r22_head("stack_blocks", row, 3)
    group = sorted(
        stacking.blocks(start, vision.proposals(start)), key=lambda a: a.xy[0]
    )
    loose = group.pop(loose_index)
    base, top = group
    # Reconstruct the R22 placement order and destination on the replay
    # camera. The current planner chooses a nearer vertical landing.
    dst = c.xy(np.multiply(top_pixel, 2), 2 * base.h)
    jobs = [
        skills.Job(base, dst, 0, "stack"),
        skills.Job(top, dst, base.h, "stack", target=base),
        skills.Job(loose, dst, 2 * base.h, "stack", target=top),
    ]
    extra = stacking.repair(c, jobs, jobs[:2])
    assert extra is not None
    assert np.linalg.norm(extra.obj.xy - loose.xy) < 0.008
    assert extra.z == pytest.approx(2 * base.h)
    a = agent(c)
    release = execute(a, motion.transfer(a, extra))[-2]
    assert np.linalg.norm(tip(c, release)[:2] - dst) < 0.005


def test_random_cube_replay_against_shadow():
    c = replay(0, "r1_random_failures")
    group = sorted(stacking.blocks(c, vision.proposals(c)), key=lambda a: a.xy[0])
    np.testing.assert_allclose(
        [c.project([*a.xy, a.h / 2]) / 2 for a in group],
        [(84, 116), (224, 140), (241, 112)],
        atol=4,
    )


@pytest.mark.parametrize(
    "row,pixels",
    [
        (0, [(94, 108), (171, 124), (218, 103)]),
        (1, [(72, 126), (145, 110), (198, 85)]),
        (2, [(89, 138), (138, 143), (200, 102)]),
        (3, [(74, 84), (97, 116), (150, 141)]),
    ],
    ids=["success", "ep1", "ep3", "ep5"],
)
def test_r22_rim_centers(row, pixels):
    c = head("r22_stack_bowls_hw", row)
    items = vision.proposals(c)
    group = sorted(vision.bowls(c, items), key=lambda a: a.xy[0])
    np.testing.assert_allclose(
        [c.project([*a.xy, a.h]) / 2 for a in group], pixels, atol=4
    )
    check_stack(c, items, True)


@pytest.mark.parametrize(
    "radius,color",
    [(0.07, (211, 233, 248)), (0.08, (27, 26, 25)), (0.095, (231, 218, 240))],
)
def test_measured_wrist_radius_and_vertical_nest(radius, color):
    c = table(WOOD)
    centers = [(-0.235, -0.065), (0, -0.12), (0.235, -0.065)]
    for xy in centers:
        rim(c, xy, 2 * radius, color)
    jobs = skills.stack(c, vision.proposals(c), "stack the three bowls")
    assert len(jobs) == 2
    for j in jobs:
        # Perturb the pickup span and center only. The destination wrist
        # sees the correct rim, independent of the pickup error.
        src = np.array(min(centers, key=lambda xy: np.linalg.norm(j.obj.xy - xy)))
        j.obj.xy = src + [0.005, -0.003]
        j.obj.w = vision.RimSpan(2 * radius * 0.96)

        def wrist(side, xy, z, half, ppm, with_mask, src=src):
            n = round(half * ppm)
            patch = np.full((2 * n + 1, 2 * n + 1, 3), WOOD, np.uint8)
            center = src if np.linalg.norm(src - xy) < 0.05 else centers[1]
            uv = np.rint(n + (center - xy) * [ppm, -ppm]).astype(int)
            cv2.circle(patch, uv, round(radius * ppm), color, -1)
            return patch, np.full(patch.shape[:2], 255, np.uint8)

        c.wrist_metric_patch = wrist
        a = agent(c)
        steps = execute(a, motion.transfer(a, j))
        pinch = next(s for s in steps if s.label == "pinch")
        radial = tip(c, pinch)[:2] - src
        assert abs(np.linalg.norm(radial) - (radius - 0.0035)) < 0.002
        side = next(iter(pinch.goals))
        rotation = chain(pinch.goals[side][0], c.robot[side])[-1][1]
        # Track the lip center in the gripper frame, including changes
        # in tilt and yaw between the two contacts.
        local = rotation.T @ (np.r_[src, j.obj.h] - tip(c, pinch))
        assert sum(s.label == "nest" for s in steps) == 3
        for s in steps:
            if s.label in ("nest", "land", "release"):
                rotation = chain(s.goals[side][0], c.robot[side])[-1][1]
                center = tip(c, s) + rotation @ local
                assert np.linalg.norm(center[:2] - centers[1]) < 0.005


@pytest.mark.parametrize(
    "row,pixels",
    [
        (0, [(100, 142), (218, 112), (168, 136), (181, 108)]),
        (1, [(52, 123), (143, 135), (200, 116), (215, 138)]),
        (2, [(251, 122), (197, 119), (133, 136), (60, 114)]),
    ],
    ids=["ep1", "ep9", "ep0"],
)
def test_r22_four_carton_transfers(row, pixels):
    c = r22_head("pack_objects_into_box", row)
    items = vision.proposals(c)
    roles = skills._contents(c, items, skills._carton(c, items))
    assert list(roles) == ["shoe", "car", "hammer", "brush"]
    np.testing.assert_allclose(
        [c.project([*a.xy, a.h / 2]) / 2 for a in roles.values()], pixels, atol=4
    )
    jobs = skills.plan(c, items, "place all the objects into the box")
    assert sum(j.mode == "pack" for j in jobs) == 4
    # Independently annotated directions of the toe, hammer head and
    # brush tip in the head tile. Test the sign of the planned rotation.
    ends = [
        [(79, 142), (180, 147), (189, 124)],
        [(73, 122), (185, 117), (195, 129)],
        [(264, 140), (148, 137), (74, 101)],
    ][row]
    u = skills._carton(c, items)[1]
    goals = [j for j in jobs if j.mode == "pack"]
    for index, end in zip((0, 2, 3), ends):
        obj = list(roles.values())[index]
        front = c.xy(np.multiply(end, 2), obj.h / 2) - obj.xy
        turn = goals[index].turn
        assert skills.direction(np.arctan2(front[1], front[0]) + turn) @ u < -0.8
    for i, j in enumerate(jobs):
        assert j.side in c.robot
        if j.mode == "relay":
            assert jobs[i + 1].side != j.side
            np.testing.assert_allclose(j.dst, jobs[i + 1].obj.xy)
            assert abs(j.dst[0]) < 0.08
    if row == 2:
        assert jobs[0].mode == "relay" and jobs[0].side == "right"
    check_carton_path(c)


@pytest.mark.parametrize(
    "row,pixels",
    [
        (0, [(225, 148), (234, 110), (255, 133)]),
        (1, [(91, 106), (102, 123), (226, 106)]),
        (2, [(128, 106), (224, 128), (249, 129)]),
        (3, [(59, 112), (201, 134), (258, 127)]),
    ],
    ids=["ep0", "ep8", "ep9", "ep4"],
)
def test_r24_cube_recovery(row, pixels):
    c = r22_head("stack_blocks", row, version=24)
    items = vision.proposals(c)
    jobs = skills.stack(c, items, "stack the three blocks")
    assert len(jobs) == (3 if jobs[0].target is None else 2)
    a = agent(c)
    for job in jobs:
        steps = execute(a, motion.transfer(a, job))
        assert steps[-1].label == "withdraw"
        # The head perimeter can refine an occluded base after the lift.
        assert np.linalg.norm(tip(c, steps[-2])[:2] - job.dst) < 0.006
        assert steps[-2].label == "release"
    missing = [[(234, 110)], [(91, 106), (226, 106)], [(224, 128)], [(59, 112)]][row]
    for omitted in ([], missing):
        kept = [
            a
            for a in items
            if all(
                np.linalg.norm(a.contour[:, 0].mean(0) / 2 - p) > 15 for p in omitted
            )
        ]
        group = sorted(stacking.blocks(c, kept), key=lambda a: a.xy[0])
        np.testing.assert_allclose(block_pixels(c, group), pixels, atol=3)
        assert np.ptp([a.w for a in group]) < 0.009


@pytest.mark.parametrize(
    "random,row,pixels",
    [
        (False, 0, [(94, 108), (171, 124), (218, 103)]),
        (False, 1, [(72, 126), (145, 110), (198, 85)]),
        (False, 2, [(101, 110), (212, 147), (262, 116)]),
        (False, 3, [(113, 94), (181, 85), (223, 126)]),
        (True, 0, [(80, 101), (231, 148), (246, 94)]),
        (True, 1, [(55, 106), (176, 89), (263, 128)]),
        (True, 2, [(106, 114), (170, 149), (247, 137)]),
        (True, 3, [(46, 106), (92, 133), (165, 126)]),
    ],
    ids=["ep0", "ep1", "ep7", "ep4", "random0", "random1", "random8", "random6"],
)
def test_r24_bowl_pinches(random, row, pixels):
    c = r22_head("stack_bowls_random" if random else "stack_bowls", row, version=24)
    jobs = skills.stack(c, vision.proposals(c), "stack the three bowls")
    assert len(jobs) == 2
    group = sorted([jobs[0].target, *(j.obj for j in jobs)], key=lambda a: a.xy[0])
    np.testing.assert_allclose(
        [c.project([*a.xy, a.h]) / 2 for a in group], pixels, atol=4
    )
    for j in jobs:
        a = agent(c)
        steps = execute(a, motion.transfer(a, j))
        pinch = next(s for s in steps if s.label == "pinch")
        radial = tip(c, pinch)[:2] - j.obj.xy
        inset = 0.0075 if j.obj.l > 0.14 else 0.0035
        assert np.linalg.norm(radial) == pytest.approx(j.obj.l / 2 - inset, abs=0.0005)
        assert 0.045 < j.obj.l / 2 < 0.081
        assert steps[-1].label == "withdraw"
        np.testing.assert_allclose(tip(c, steps[-2])[:2] - radial, j.dst, atol=0.001)


@pytest.mark.parametrize("partial", [False, True])
def test_r24_empty_rim_reobserves_shifted_bowl(partial):
    c = table(WOOD)
    for p in [(-0.23, -0.08), (0, -0.12), (0.23, -0.08)]:
        rim(c, p, 0.16, (202, 221, 237))
    job = skills.stack(c, vision.proposals(c), "stack bowls")[0]
    centers = [job.obj.xy.copy(), job.obj.xy + [0.005, -0.003]]
    views = []

    def wrist(side, xy, z, half, ppm, with_mask):
        if np.linalg.norm(xy - job.dst) < 0.05:
            return unseen(side, xy, z, half, ppm, with_mask)
        center = centers[len(views)]
        views.append(xy)
        n = round(half * ppm)
        rgb = np.full((2 * n + 1, 2 * n + 1, 3), WOOD, np.uint8)
        uv = np.rint(n + (center - xy) * [ppm, -ppm]).astype(int)
        cv2.circle(rgb, uv, 80, (202, 221, 237), -1)
        mask = np.full(rgb.shape[:2], 255, np.uint8)
        if partial:
            mask[:, :n] = 0
        return rgb, mask

    c.wrist_metric_patch = wrist
    a = agent(c)
    openings = iter([0.003, 0.12])
    a.aperture = lambda side: next(openings)
    steps = execute(a, motion.transfer(a, job))
    assert len(views) == 2
    assert sum(s.label == "miss" for s in steps) == 1
    assert steps[-1].label == "withdraw"
    pinches = [tip(c, s)[:2] for s in steps if s.label == "pinch"]
    radii = np.linalg.norm(np.array(pinches) - centers, axis=1)
    np.testing.assert_allclose(radii, [0.0725, 0.0725], atol=0.002)


@pytest.mark.parametrize(
    "row,pixels,ends",
    [
        (
            0,
            [(251, 121), (197, 119), (133, 136), (61, 113)],
            [(264, 140), (211, 119), (148, 137), (74, 101)],
        ),
        (
            1,
            [(262, 105), (226, 106), (66, 136), (160, 143)],
            [(241, 102), (226, 121), (73, 125), (183, 149)],
        ),
        (
            2,
            [(76, 125), (155, 120), (117, 131), (268, 126)],
            [(86, 141), (168, 124), (124, 142), (263, 138)],
        ),
    ],
    ids=["ep0", "ep6", "ep2"],
)
def test_r24_packing_sources_lanes_and_fronts(row, pixels, ends):
    c = r22_head("pack_objects_into_box", row, version=24)
    items = vision.proposals(c)
    center, u, v = skills._carton(c, items)
    jobs = skills.pack(c, items)
    assert [j.pack_role for j in jobs] == ["shoe", "car", "hammer", "brush"]
    np.testing.assert_allclose(
        [c.project([*j.obj.xy, j.obj.h / 2]) / 2 for j in jobs], pixels, atol=4
    )
    lanes = []
    for j, end in zip(jobs, ends):
        # Test the physical front in the image, independently of the
        # width profile and color heuristic that chose the signed axis.
        axis = c.xy(np.multiply(end, 2), j.obj.h / 2) - j.obj.xy
        rotated = skills.direction(np.arctan2(axis[1], axis[0]) + j.turn)
        assert rotated @ u < -0.85
        assert abs(skills.direction(j.obj.jaw + j.turn) @ u) < 0.001
        assert abs((j.dst - center) @ u) < 0.164 / 2 - 0.03
        lane = (j.dst - center) @ v
        assert abs(lane) + j.obj.w / 2 <= 0.0675
        lanes.append(lane)
    assert lanes[1] - lanes[0] >= (jobs[0].obj.w + jobs[1].obj.w) / 2 + 0.002
    # Both thin tools now share the floor with the broad bodies.
    assert lanes[0] < lanes[2] < lanes[3] < lanes[1]
    assert (
        lanes[3] - lanes[2]
        > (min(jobs[2].obj.w, 0.014) + min(jobs[3].obj.w, 0.019)) / 2
    )
    for job in stacking.carton_routes(c, jobs):
        assert job.side in c.robot
        path = stacking._carton_path(c, job, job.side, np.zeros(6))
        assert path is not None
        assert np.linalg.norm(path[0][:2, 0]) < 0.15
    check_carton_path(c)


@pytest.mark.parametrize(
    "row,remaining",
    [
        (0, {"shoe": (251, 121)}),
        (1, {"car": (224, 78)}),
        (2, {"car": (155, 120), "hammer": (117, 131)}),
    ],
)
def test_r24_rescan_visible_sources(row, remaining):
    # The H 98% tiles include a partly hidden car under the carton in
    # ep0 and a shoe behind its flap in ep6. Do not grab through a wall.
    start = r22_head("pack_objects_into_box", row, version=24)
    end = r22_head("pack_objects_into_box", row, 3, version=24)
    items = vision.proposals(start)
    box = skills._carton(start, items)
    reserved = {j.pack_role: j for j in skills.pack(start, items, box)}
    jobs = skills.pack(end, vision.proposals(end), box, reserved)
    assert {j.pack_role for j in jobs} == set(remaining)
    for j in jobs:
        uv = end.project([*j.obj.xy, j.obj.h / 2]) / 2
        np.testing.assert_allclose(uv, remaining[j.pack_role], atol=4)


@pytest.mark.parametrize(
    "instruction,packing_task",
    [
        (
            "Place all the objects into the box with their front sides facing left.",
            True,
        ),
        ("Place all the objects into a box.", True),
        ("Stack the three blocks with different textures.", False),
        ("Stack the three bowls.", False),
        ("Build a tower with wooden boards and blocks.", False),
        ("Arrange the digits to form the largest possible number.", False),
        ("Pour the balls into the vase.", False),
        ("Pour the liquid into the cup.", False),
    ],
)
def test_pack_program_dispatch(monkeypatch, instruction, packing_task):
    pack_steps = [object(), None, object()]
    pack_program = Mock(return_value=iter(pack_steps))
    proposals = Mock(return_value=[])
    plan = Mock(return_value=[])
    monkeypatch.setattr(skills, "pack_program", pack_program)
    monkeypatch.setattr(policy, "proposals", proposals)
    monkeypatch.setattr(policy, "plan", plan)

    a = agent(None)
    a.obs = {"instruction": instruction}
    program = a.run()
    if not instruction.startswith("Pour"):
        assert next(program).label == "clear view"
        assert next(program) is None
    a._camera = object()
    *steps, reset = program
    assert reset.label == "home"
    if packing_task:
        pack_program.assert_called_once_with(a, a.camera)
        assert steps == pack_steps
        proposals.assert_not_called()
        plan.assert_not_called()
    else:
        pack_program.assert_not_called()
        proposals.assert_called_once_with(a.camera)
        plan.assert_called_once_with(
            a.camera, proposals.return_value, instruction.lower()
        )
        assert not steps


def test_multi_pass_pack_uses_new_rgb_and_stops_when_empty():
    start, _, _ = carton(0.42, WOOD)
    frames = []
    for x in (0.38, 0.34, None):
        c, _, _ = carton(0.42, WOOD, empty=True)
        if x is not None:
            rectangle(c, [x, -0.073], (0.018, 0.128), 0.007, (190, 220, 239))
        frames.append(c)
    a = agent(start)

    def observations():
        for step in skills.pack_program(a, start):
            yield step
            if step is not None and step.label == "clear view":
                a._camera = frames.pop(0)

    steps = execute(a, observations())
    assert not frames
    pinches = [tip(c, s)[:2] for s in steps if s.label == "pinch"]
    np.testing.assert_allclose(
        pinches[-2:], [[0.38, -0.073], [0.34, -0.073]], atol=0.003
    )
    assert sum(s.label == "release" for s in steps) == 6
    a.frames = 1200
    assert not list(skills.retry_pack(a, []))


@pytest.mark.parametrize("surface,primary", list(zip(TABLES, [3, 1, 2, 3])))
def test_local_cube_masks_without_global_proposals(surface, primary, monkeypatch):
    c = table(surface)
    rectangle(c, [0.13, -0.12], (0.04, 0.04), 0.001, (78, 45, 27))
    c.rgb = cv2.GaussianBlur(c.rgb, (13, 13), 3)
    centers = [(-0.24, -0.04), (0, -0.14), (0.24, -0.04)]
    for xy, color in zip(centers, [(25, 23, 21), (243, 239, 240), (238, 220, 153)]):
        cube(c, xy, color, size=0.028, yaw=0.23)
    assert len(stacking.blocks(c, [], return_pool=True)) == primary
    monkeypatch.setattr(stacking, "_contrast_cubes", Mock(wraps=stacking._contrast_cubes))
    pool = sorted(stacking.blocks(c, []), key=lambda a: a.xy[0])
    assert stacking._contrast_cubes.called == (primary < 3)
    np.testing.assert_allclose([a.xy for a in pool], centers, atol=0.003)


def test_four_floor_lanes_when_footprints_fit():
    c, _, centers = carton(0.12, WOOD, empty=True)
    centers[0] = (-0.30, -0.071)
    for xy, dims, color in zip(
        centers,
        [(0.044, 0.14), (0.035, 0.106), (0.012, 0.115), (0.015, 0.125)],
        [(228, 216, 213), (42, 46, 55), (230, 172, 98), (212, 215, 224)],
    ):
        rectangle(c, xy, dims, 0.012, color)
    items = vision.proposals(c)
    box = skills._carton(c, items)
    jobs = skills.pack(c, items, box)
    assert len(jobs) == 4
    edge = -0.0675
    for j in sorted(jobs, key=lambda j: j.dst @ box[2]):
        assert j.z == pytest.approx(0.005)
        center = (j.dst - box[0]) @ box[2]
        assert center - j.obj.w / 2 > edge
        edge = center + j.obj.w / 2
    assert edge < 0.0675


# R25: replay actions as well as detections. A full queue can hide a toy
# substituted for a cube, or two different regions of a partly masked shoe.
# The head tiles predate clear_view. Use wrist controls for the metric servo
# since the montage wrist views do not coincide with the observation barriers.
@pytest.mark.parametrize(
    "row,pixels",
    [
        (0, [(225, 148), (234, 110), (255, 133)]),
        (1, [(206, 118), (219, 113), (230, 137)]),
        (2, [(167, 111), (194, 124), (230, 116)]),
        (3, [(59, 112), (201, 134), (258, 127)]),
    ],
    ids=["ep0", "ep1", "ep6", "ep4"],
)
def test_r25_final_block_settle(row, pixels):
    c = r22_head("stack_blocks", row, version=25)
    jobs = skills.stack(c, vision.proposals(c), "stack blocks")
    sources = [j.obj for j in jobs] + ([jobs[0].target] if jobs[0].target else [])
    np.testing.assert_allclose(block_pixels(c, sources), pixels, atol=3)
    job = jobs[-1]
    a = agent(c)
    steps = execute(a, motion.transfer(a, job))
    pinch = next(s for s in steps if s.label == "pinch")
    land, release, withdraw = steps[-3:]
    assert [s.label for s in steps[-3:]] == ["land", "release", "withdraw"]
    assert land.stay >= 2
    side = next(iter(land.goals))
    np.testing.assert_array_equal(land.goals[side][0], release.goals[side][0])
    rise = tip(c, release)[2] - tip(c, pinch)[2]
    assert rise == pytest.approx(2 * job.obj.h + 0.003, abs=0.0005)
    np.testing.assert_allclose(tip(c, withdraw)[:2], tip(c, release)[:2], atol=0.0005)
    hold = a.home.copy()
    hold[side + "_arm_joint_state"] = land.goals[side][0]
    hold[side + "_ee_joint_state"] = np.zeros(1)
    openings = [
        hold[side + "_ee_joint_state"][0] for _ in motion.interpolate(hold, release)
    ]
    assert len(openings) >= 6 and 0 < openings[0] < openings[1] < 1
    assert openings[-1] == 1.0
    final = r22_head("stack_blocks", row, 3, version=25)
    # Reconstruct ep6's observed destination and ep4's one queued transfer.
    if row == 2:
        job.dst = final.xy([336, 234], 2 * job.obj.h)
    if row == 3:
        base = jobs[0].obj
        jobs = [skills.Job(job.obj, base.xy, base.h, "stack", target=base)]
    retry = stacking.repair(final, jobs, jobs)
    if row == 0:
        assert retry is None
    else:
        pixel = [(209, 117), (169, 133), (59, 112)][row - 1]
        np.testing.assert_allclose(block_pixels(final, [retry.obj])[0], pixel, atol=2)
        assert retry.z + 0.003 == pytest.approx(2 * retry.obj.h + 0.001)


@pytest.mark.parametrize(
    "row,pixels",
    [
        (0, [(65, 115), (196, 117), (218, 139)]),
        (1, [(197, 150), (220, 143), (262, 110)]),
        (2, [(143, 106), (211, 118), (228, 100)]),
        (3, [(88, 153), (108, 122), (159, 103)]),
    ],
    ids=["ep2", "ep0", "ep4", "ep9"],
)
def test_r25_clutter_workspace(row, pixels):
    c = r22_head("stack_blocks_random", row, version=25)
    items = vision.proposals(c)
    jobs = skills.stack(c, items, "stack blocks")
    sources = [j.obj for j in jobs] + ([jobs[0].target] if jobs[0].target else [])
    # Freeze da52bb3's complete selections (including distractors on these
    # pre-clear tiles). Only ep9 had fewer than three detections.
    assert (len(stacking._cube_pool(c, items)) < 3) == (row == 3)
    np.testing.assert_allclose(block_pixels(c, sources), pixels, atol=3)
    if row == 3:
        # Remove the wood lid proposals. The square and its contact
        # crease must survive independently of the global masks.
        reduced = [
            a
            for a in items
            if np.linalg.norm(a.contour[:, 0].mean(0) / 2 - [159, 103]) > 14
        ]
        np.testing.assert_allclose(block_pixels(c, stacking.blocks(c, reduced)), pixels, atol=3)
    a = agent(c)
    for job in jobs:
        assert execute(a, motion.transfer(a, job))[-1].label == "withdraw"


@pytest.mark.parametrize("row", range(4), ids=["ep0", "ep1", "ep6", "ep2"])
def test_r25_receiver_after_first_drop(row):
    c = r22_head("stack_bowls", row, version=25)
    jobs = skills.stack(c, vision.proposals(c), "stack bowls")
    assert len(jobs) == 2
    j = jobs[-1]
    radial = np.linalg.norm(motion._grasp(j, "left", c, False)[0])
    assert j.obj.l / 2 - radial == pytest.approx(0.0075 if j.obj.l > 0.14 else 0.0035)
    after = r22_head("stack_bowls", row, 1, version=25)
    center = stacking.perimeter_center(after, j.dst, j.target.h, j.target.w, 0, True)
    if row in (2, 3):
        assert center is not None
        uv = after.project([*center, j.target.h]) / 2
        np.testing.assert_allclose(uv, (122, 128) if row == 2 else (170, 135), atol=4)
        assert np.linalg.norm(center - j.dst) > 0.015
        a = agent(c)
        steps = execute(a, motion.transfer(a, j), [c, after, after])
        pinch = next(s for s in steps if s.label == "pinch")
        release = steps[-2]
        offset = tip(c, pinch)[:2] - j.obj.xy
        np.testing.assert_allclose(tip(c, release)[:2] - offset, center, atol=0.001)
        assert release.stay >= 2
        rise = tip(c, release)[2] - tip(c, pinch)[2]
        assert rise == pytest.approx(max(0.017, 0.3 * j.obj.h), abs=0.0005)
        for s in steps:
            if s.label in ("nest", "land", "withdraw"):
                np.testing.assert_allclose(
                    tip(c, s)[:2], tip(c, release)[:2], atol=0.0005
                )
    else:
        assert center is None or np.linalg.norm(center - j.dst) < 0.01
    if row == 1:
        final = r22_head("stack_bowls", row, 3, version=25)
        retry = stacking.repair(final, jobs, jobs[1:])
        a = agent(final)
        steps = execute(a, motion.transfer(a, retry))
        pinch = next(tip(final, s) for s in steps if s.label == "pinch")
        assert retry.obj.l / 2 - np.linalg.norm(pinch[:2] - retry.obj.xy) == pytest.approx(0.0075)
    if row == 2:
        fallen = r22_head("stack_bowls", row, 3, version=25)
        assert stacking.top_center(fallen, j.dst, j.z, j.target, True) is None


@pytest.mark.parametrize(
    "row,pixels,ends",
    [
        (
            0,
            [(101, 143), (218, 113), (171, 138), (180, 105)],
            [(80, 142), (212, 128), (181, 148), (188, 124)],
        ),
        (
            1,
            [(229, 147), (208, 101), (91, 132), (140, 141)],
            [(215, 151), (195, 101), (71, 132), (164, 134)],
        ),
        (
            2,
            [(75, 124), (155, 120), (118, 131), (269, 124)],
            [(86, 141), (168, 124), (124, 142), (263, 138)],
        ),
    ],
    ids=["ep1", "ep5", "ep2"],
)
def test_r25_carton_transit_and_left_facing_roles(row, pixels, ends):
    c = r22_head("pack_objects_into_box", row, version=25)
    items = vision.proposals(c)
    box = skills._carton(c, items)
    center, u, v = box
    jobs = skills.pack(c, items, box)
    assert [j.pack_role for j in jobs] == ["shoe", "car", "hammer", "brush"]
    np.testing.assert_allclose(
        [c.project([*j.obj.xy, j.obj.h / 2]) / 2 for j in jobs], pixels, atol=4
    )
    for j, end in zip(jobs, ends):
        front = c.xy(np.multiply(end, 2), j.obj.h / 2) - j.obj.xy
        rotated = skills.direction(np.arctan2(front[1], front[0]) + j.turn)
        assert rotated @ u < -0.85 and rotated[0] < -0.85
        assert abs(skills.direction(j.obj.jaw + j.turn) @ u) < 1e-5
        assert j.z == pytest.approx(0.005)
    # Compare the body/shaft strips; the full oblique silhouettes include
    # sidewalls and cannot all fit in the measured 135 mm floor depth.
    edge = -0.0675
    for j in sorted(jobs, key=lambda j: j.dst @ v):
        width = min(
            j.obj.w,
            {"shoe": 0.046, "car": 0.041, "hammer": 0.014, "brush": 0.019}[j.pack_role],
        )
        y = (j.dst - center) @ v
        assert y - width / 2 > edge
        edge = y + width / 2
    assert edge < 0.0675
    a = agent(c)
    a.obs = {
        "instruction": "Place all the objects into the box with their front sides facing left."
    }
    steps = execute(a, a.run())
    assert steps[-1].label == "home" and a.frames < 1300
    hold = a.home.copy()
    releases = []
    for s in steps:
        if s.label == "release" and tip(c, s)[2] > 0.05:
            releases.append(tip(c, s)[:2])
        for label in motion.interpolate(hold, s):
            if label in ("carry", "over pickup"):
                side = next(iter(s.goals))
                p, r = chain(hold[side + "_arm_joint_state"], c.robot[side])[-1]
                assert p[2] + 0.145 * r[2, 0] - c.z >= 0.27
    np.testing.assert_allclose(releases, [j.dst for j in jobs], atol=0.0005)
    end = r22_head("pack_objects_into_box", row, 3, version=25)
    remaining = skills.pack(
        end, vision.proposals(end), box, {j.pack_role: j for j in jobs}
    )
    if row == 1:
        assert not remaining
    if row == 2:
        assert [j.pack_role for j in remaining] == ["car", "hammer"]
        np.testing.assert_allclose(
            [j.obj.xy for j in remaining], [j.obj.xy for j in jobs[1:3]], atol=0.005
        )


def test_r25_empty_after_carry_stays_above_carton():
    c = r22_head("pack_objects_into_box", 1, version=25)
    job = skills.pack(c, vision.proposals(c))[0]
    a = agent(c)
    readings = iter([0.20, 0.002])
    a.aperture = lambda side: next(readings)
    steps = execute(a, stacking.carton_transfer(a, job))
    assert steps[-1].label == "miss"
    assert tip(c, steps[-1])[2] >= 0.27
    assert all(s.label not in ("land", "release") for s in steps)


@pytest.mark.parametrize("rim_target", [False, True])
def test_r25_wrist_corrects_one_centimeter_with_masked_edge(rim_target):
    c = table(WOOD)
    diameter = 0.134 if rim_target else 0.025
    top = 1.30 * 0.42 * diameter if rim_target else 2 * diameter
    plane = top + (0.005 - 0.31 * 0.42 * diameter if rim_target else 0)

    def wrist(side, xy, z, half, ppm, with_mask):
        assert z == pytest.approx(top)
        n = round(half * ppm)
        center = np.array([n + 10, n - 3])
        rgb = np.full((2 * n + 1, 2 * n + 1, 3), WOOD, np.uint8)
        mask = np.full(rgb.shape[:2], 255, np.uint8)
        r = round(diameter * ppm / 2)
        if rim_target:
            cv2.circle(rgb, center, r + 1, (220, 225, 210), -1)
        else:
            cv2.rectangle(rgb, center - r, center + r, (220, 225, 210), -1)
        mask[:, center[0] + r - 2 :] = 0
        return rgb, mask

    c.wrist_metric_patch = wrist
    xy, _, _ = vision.wrist_servo_refine(
        c, "left", np.zeros(2), plane, diameter, 0, rim_target, True
    )
    np.testing.assert_allclose(xy, [0.010, 0.003], atol=0.001)
