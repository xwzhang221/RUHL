"""RGB and FK probes. Neither force feedback nor contacts are simulated.

The old detector returned no scene on ep2 and selected (134,129) and
(27,158) on the ep27/33 JPEGs, using nominal intrinsics. On screw ep4
it reversed red and omitted yellow and white. Contrast a translated rim
with a fixed head estimate and a shaded bore with an unchanged hue.
When a motion fails, first check whether the candidate existed before
tuning its ranking. This probe requires a visible target in at least one view.
"""

from dataclasses import replace
from math import pi
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from . import arm, assembly, coin
from .test_engine import Camera, observation
from .test_hl_b import replay, wrist


def table():
    c = Camera(observation(np.zeros(3)))
    c.rgb[:] = (145, 84, 53)
    c.robot_mask_head = lambda: np.zeros(c.rgb.shape[:2], np.uint8)
    return c


def rectangle(rgb, xy, size, angle, color):
    box = cv2.boxPoints((tuple(map(float, xy)), size, angle))
    cv2.fillConvexPoly(rgb, np.rint(box).astype(np.int32), color)


def coin_table(sign):
    c = table()
    pig = np.array([sign * 0.332, -0.145])
    piece = np.array([-sign * 0.215, -0.083])
    center = np.rint(c.project([*pig, c.z + 0.108])).astype(int)
    cv2.ellipse(c.rgb, center, (45, 34), 0, 0, 360, (246, 166, 160), -1)
    rectangle(c.rgb, center, (17, 3), 0, (22, 14, 16))
    uv = c.project([*piece, c.z + 0.021])
    rectangle(c.rgb, uv, (13, 6), 8, (99, 58, 20))
    rectangle(c.rgb, uv - [0, 3], (12, 1), 8, (228, 167, 31))
    return c, piece, pig


@pytest.mark.parametrize("sign", [-1, 1])
def test_coin_bank_both_sides(sign):
    c, piece, pig = coin_table(sign)
    disk, slot = coin.coin_scene(c)
    assert np.linalg.norm(disk.xy - piece) < 0.009
    assert np.linalg.norm(slot.xy - pig) < 0.005
    source = disk.xy + [0.008, 0.004]
    target = slot.xy + [-0.006, 0.004]
    pick = "left" if sign == 1 else "right"

    def patches(side, center, z, half, ppm, mask):
        n = round(half * ppm)
        image = np.empty((2 * n + 1, 2 * n + 1, 3), np.uint8)
        if side == pick:
            image[:] = (145, 84, 53)
            p = n + (source - center) * [ppm, -ppm]
            rectangle(image, p, (43, 5), 19, (226, 170, 30))
        else:
            image[:] = (245, 162, 154)
            p = n + (target - center) * [ppm, -ppm]
            rectangle(image, p, (35, 5), -sign * 12, (14, 10, 11))
        return image, np.full(image.shape[:2], 255, np.uint8)

    c.wrist_metric_patch = patches
    trace = {}
    steps, count = replay(c, "deposit coin", [0.031], trace)
    assert count <= 290
    assert steps[-1] == "home"
    assert steps.index("center coin") < steps.index("pinch") < steps.index("insert")
    for label, xy, degrees in (("pinch", source, -19), ("insert", target, sign * 12)):
        for tip, r, g in trace[label]:
            assert g == 0
            assert np.linalg.norm(tip[:2] - xy) < 0.0015
            jaw = np.arctan2(r[1, 1], r[0, 1])
            desired = pi / 2 + np.deg2rad(degrees)
            assert abs(arm.unwrap(jaw, desired, pi) - desired) < np.deg2rad(3)
    assert trace["lift coin"][-1][0][2] > 0.10


def test_slot_height_by_parallax():
    slot = SimpleNamespace(xy=np.array([-0.24, -0.11]), jaw=pi / 2, quality=0)
    xyz = np.r_[slot.xy + [0.007, -0.005], 0.119]
    views = []
    for offset in (-0.027, 0.027):
        c = table()
        v = c.wrists["left"]
        v.org = np.r_[slot.xy + [0.048, offset], c.z + 0.274]
        uv = v.project(xyz + [0, 0, c.z])
        apparent = v.xy(uv, 0.108)
        img = np.full((111, 111, 3), 220, np.uint8)
        rectangle(
            img, 55 + (apparent - slot.xy) * [1000, -1000], (35, 4), 0, (10, 10, 10)
        )
        c.wrist_metric_patch = wrist(img).wrist_metric_patch
        views.append(c)
    xy, jaw, z = coin._slot_3d(*views, "left", slot)
    assert np.linalg.norm(xy - xyz[:2]) < 0.0015
    assert abs(z - xyz[2]) < 0.002
    assert abs(jaw - pi / 2) < 0.05


def nuts_table():
    c = table()
    colors = [(246, 230, 158), (237, 189, 217), (219, 219, 219)]
    for x, color in zip((-0.395, -0.125, 0.395), colors):
        uv = np.rint(c.project([x, -0.07, c.z + 0.009])).astype(int)
        cv2.circle(c.rgb, uv, 10, color, -1)
        cv2.circle(c.rgb, uv, 4, (65, 43, 28), -1)
        bolt = np.rint(c.project([x, -0.172, c.z + 0.022])).astype(int)
        cv2.ellipse(c.rgb, bolt, (9, 13), 0, 0, 360, color, -1)
    jobs = sorted(assembly.fasteners(c), key=lambda j: j.obj.xy[0])
    assert len(jobs) == 3
    for j, color in zip(jobs, colors):
        np.testing.assert_array_equal(j.obj.color, color)
        np.testing.assert_array_equal(j.target.color, color)
        assert j.obj.xy[1] > j.dst[1]
    return c, jobs


def hardware(half, delta, color, bolt=False):
    n = round(half * 1000)
    image = np.full((2 * n + 1, 2 * n + 1, 3), (140, 80, 49), np.uint8)
    center = np.rint(n + delta * [1000, -1000]).astype(int)
    angle = np.arange(6) * pi / 3 + 0.21
    hull = center + 21 * np.stack((np.cos(angle), np.sin(angle)), 1)
    cv2.fillConvexPoly(
        image, np.rint(hull).astype(np.int32), tuple(color * (0.63 if bolt else 1))
    )
    cv2.circle(image, center, 9, tuple(color * (1 if bolt else 0.73)), -1)
    return image, np.full(image.shape[:2], 255, np.uint8)


def test_three_pairs_wrist_retry_and_home():
    c, jobs = nuts_table()
    sources = [j.obj.xy + [0.007, -0.006] for j in jobs]
    targets = [j.dst + [-0.006, 0.004] for j in jobs]

    def patches(side, center, z, half, ppm, mask):
        bolt = z > 0.03
        points = targets if bolt else sources
        i = np.argmin(np.linalg.norm(points - center, axis=1))
        return hardware(half, points[i] - center, jobs[i].obj.color, bolt)

    c.wrist_metric_patch = patches
    for j, src, dst in zip(jobs, sources, targets):
        xy = assembly.bore_center(c, "left", j.obj, nut=True)
        cap = assembly.bolt_center(c, "left", j)
        assert np.linalg.norm(xy - src) < 0.0015
        assert np.linalg.norm(cap - dst) < 0.0015
    trace = {}
    steps, count = replay(c, "fasten screws", [0.0], trace)
    assert steps.count("miss") == 1
    assert steps.count("pinch") == 4
    assert steps.count("thread") == 81
    assert steps.count("clear nut") == 3
    assert steps[-1] == "home"
    assert count <= 1750
    for label, centers in (("pinch", sources), ("seat", targets), ("thread", targets)):
        for tip, _, _ in trace[label]:
            assert min(np.linalg.norm(tip[:2] - p) for p in centers) < 0.0015


def test_fallen_nut_requires_separate_bore():
    _, jobs = nuts_table()
    j = jobs[-1]
    part = replace(j.obj, xy=j.dst)
    for d in (np.zeros(2), np.array([-0.049, 0.018])):
        img, _ = hardware(0.109, d, part.color)
        center = assembly.bore_center(wrist(img), "right", part, nut=True, fallen=True)
        if d.any():
            assert np.linalg.norm(center - j.dst - d) < 0.0015
        else:
            assert center is None


def test_slot_partially_merged_into_finger():
    slot = SimpleNamespace(xy=np.zeros(2), jaw=pi / 2, quality=0)
    patch = np.full((111, 111, 3), (249, 162, 165), np.uint8)
    rectangle(patch, (60, 50), (34, 4), 0, (13, 10, 9))
    patch[:, 71:] = 12
    xy, jaw = coin.slot_pose(wrist(patch), "left", slot)
    assert np.linalg.norm(xy - [0.005, 0.005]) < 0.0015
    assert abs(jaw - pi / 2) < np.deg2rad(3)


def test_carry_slip_reacquires_same_color_near_bolt():
    c, jobs = nuts_table()
    first = assembly.fasteners(c)[0]
    fallen = first.dst + [0.047, 0.011]
    exposed = False

    def patches(side, center, z, half, ppm, mask):
        nonlocal exposed
        if half > 0.1 and not exposed:
            exposed = True
            return hardware(half, fallen - center, first.obj.color)
        if half > 0.1:
            return hardware(half, np.zeros(2), first.obj.color, True)
        match = min(
            jobs,
            key=lambda j: min(
                np.linalg.norm(center - j.obj.xy), np.linalg.norm(center - j.dst)
            ),
        )
        return hardware(half, np.zeros(2), match.obj.color, z > 0.03)

    c.wrist_metric_patch = patches
    trace = {}
    steps, count = replay(c, "fasten screws", [0.43, 0.0], trace)
    assert count <= 1750
    assert steps.count("miss") == 1
    assert steps.count("pinch") == 4
    assert steps.count("thread") == 81
    assert (
        min(np.linalg.norm(tip[:2] - fallen) for tip, _, _ in trace["pinch"]) < 0.0015
    )


def test_protruding_rim_correction_reserves_return_home():
    c, _, _ = coin_table(1)
    disk, _ = coin.coin_scene(c)

    def patches(side, center, z, half, ppm, mask):
        n = round(half * ppm)
        image = np.full((2 * n + 1, 2 * n + 1, 3), (245, 162, 154), np.uint8)
        if side == "left" and z < 0.05:
            image[:] = (145, 84, 53)
            rectangle(
                image, n + (disk.xy - center) * [ppm, -ppm], (43, 5), 0, (231, 167, 27)
            )
        else:
            rectangle(image, (n, n), (34, 5), 0, (22, 14, 16))
            if side == "left":
                rectangle(image, (n, n), (19, 3), 0, (231, 167, 27))
        return image, np.full(image.shape[:2], 255, np.uint8)

    c.wrist_metric_patch = patches
    steps, count = replay(c, "deposit coin", [0.03])
    assert steps.index("release") < steps.index("press rim")
    assert steps[-1] == "home"
    assert count <= 290
