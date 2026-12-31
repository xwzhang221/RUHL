"""Small metric controls for ambiguous RGB stacking views.

A complete queue can hide a substitution. When a pick misses twice, compare
physical source centers before changing pinch geometry. For a tilted stack,
compare loaded wrist inclinations on identical rays. These controls check
geometry, while only a live rollout can establish contact and settling.
"""

from dataclasses import replace

import cv2
import numpy as np
import pytest

from . import motion, skills, stacking, vision
from .arm import chain
from .test_hl_a import agent, execute
from .test_r8_w1 import unseen
from .test_r17_stacking import carries, cube, rectangle, rim, table, tip


def clutter(surface, size):
    c = table(surface)
    centers = np.array([[-0.305, -0.086], [0.04, -0.012], [0.31, -0.065]])
    colors = [(215, 144, 83), (182, 46, 55), (235, 203, 186)]
    rectangle(c, [-0.14, 0.025], (0.055, 0.084), 0.008, (50, 44, 32))
    cube(c, [0.31 + 0.056, -0.057], (202, 127, 60), size=0.075, yaw=0.4)
    for xy, color in zip(centers, colors):
        cube(c, xy, color, size=size, yaw=0)
    c.rgb = cv2.GaussianBlur(c.rgb, (3, 3), 0.7)
    return c, centers


@pytest.mark.parametrize("surface", [(165, 45, 55), (37, 101, 104), (46, 78, 120)])
@pytest.mark.parametrize("size", [0.024, 0.032])
def test_overlapping_cube_and_patterned_object(surface, size):
    c, centers = clutter(surface, size)
    # Deny the contour pool its pale cube. Only the lid pixels remain.
    items = [a for a in vision.proposals(c) if a.xy[0] < 0.2]
    group = sorted(stacking.blocks(c, items), key=lambda a: a.xy[0])
    np.testing.assert_allclose([a.xy for a in group], centers, atol=0.003)
    np.testing.assert_allclose([a.h for a in group], size, atol=0.0025)


def test_same_colored_labels_are_not_a_triple():
    c = table((65, 44, 37))
    for x in [-0.21, 0, 0.21]:
        rectangle(c, [x, -0.08], (0.028, 0.028), 0.001, (231, 218, 191))
    assert not stacking._lid_group(c)


def test_recheck_after_staging_two_visible_cubes():
    c, _ = clutter((46, 78, 120), 0.032)
    a, b, _ = stacking._lid_group(c)
    dst = np.array([-0.045, -0.08])
    jobs = [
        skills.Job(a, dst, 0, "stack"),
        skills.Job(b, dst, a.h, "stack", target=a),
    ]
    end = table((143, 90, 49))
    # A loose lid without a confirmed pair must not trigger a transfer.
    spare = [0.375, -0.092]
    cube(end, spare, (234, 218, 198), size=0.032, yaw=0)
    assert stacking.repair(end, jobs, jobs) is None
    corners = vision.VERTS[[0, 2, 6, 4], :2] * a.h + dst
    cv2.fillConvexPoly(end.rgb, end.pixels(corners, 2 * a.h), (170, 198, 225))
    retry = stacking.repair(end, jobs, jobs)
    assert retry and retry.mode == "stack"
    np.testing.assert_allclose(retry.obj.xy, spare, atol=0.004)
    np.testing.assert_allclose(retry.dst, dst, atol=0.003)
    assert retry.z == pytest.approx(2 * a.h)
    # Neither an incomplete pair nor two competing spares justify a retry.
    assert stacking.repair(end, jobs, jobs[:1]) is None
    cube(end, [-0.25, -0.08], (225, 152, 71), size=0.032, yaw=0)
    assert stacking.repair(end, jobs, jobs) is None


@pytest.mark.parametrize("size", [0.028, 0.038])
def test_wide_view_outer_cubes(size):
    c = table((60, 99, 102))
    c.org = np.array([0.0, -0.41, 0.543])
    co = np.sqrt(0.75)
    c.R = np.array([[1, 0, 0], [0, -co, 0.5], [0, -0.5, -co]])
    c.P = np.array([[288, 0, 320], [0, 288, 240], [0, 0, 1]]) @ c.R.T
    c.inv = np.linalg.inv(c.P)
    centers = [[-0.433, -0.11], [0.045, -0.03], [0.439, -0.06]]
    for xy, col in zip(centers, [(170, 211, 199), (190, 95, 112), (209, 199, 130)]):
        cube(c, xy, col, size=size, yaw=0)
    group = sorted(stacking._lid_group(c), key=lambda a: a.xy[0])
    np.testing.assert_allclose([a.xy for a in group], centers, atol=0.003)
    assert [a.jaw for a in group] == [0, -np.pi / 2, 0]


def test_slipped_middle_cube_uses_overlap(monkeypatch):
    c = table((143, 90, 49))
    dst = np.array([0.0, -0.14])
    side = 0.032
    mid = dst + [0.015, 0]
    spare = dst - [0.052, 0]
    color = (96, 83, 81)
    cube(c, spare, color, size=side, yaw=0)
    corners = vision.VERTS[[0, 2, 6, 4], :2] * side + mid
    cv2.fillConvexPoly(c.rgb, c.pixels(corners, 2 * side), (170, 94, 125))
    item = vision.Item(spare, side, side, side, 0, np.array(color), 1, None, 1)
    jobs = [skills.Job(item, dst, i * side, "stack") for i in range(3)]
    # Exercise the independent face pass even without a closed silhouette.
    monkeypatch.setattr(stacking, "_contrast_cubes", lambda c: [])
    retry = stacking.repair(c, jobs, jobs)
    assert retry
    np.testing.assert_allclose(retry.obj.xy, spare, atol=0.003)
    np.testing.assert_allclose(retry.dst, (dst + mid) / 2, atol=0.002)
    item.color = np.array([0, 255, 0])
    assert stacking.repair(c, jobs, jobs) is None


def test_displaced_bowl_after_missed_pinch():
    c = table((140, 82, 45))
    diameter = 0.10
    color = (235, 232, 224)
    for x in (-0.23, 0, 0.23):
        rim(c, (x, -0.1), diameter, color)
    jobs = skills.stack(c, vision.proposals(c), "stack bowls")
    end = table((140, 82, 45))
    # Draw the top of a nested pair on the raised plane.
    z = 1.3 * diameter * 0.42
    t = np.linspace(0, 2 * np.pi, 100)
    lid = [0, -0.1] + diameter / 2 * np.c_[np.cos(t), np.sin(t)]
    cv2.fillConvexPoly(end.rgb, end.pixels(lid, z), color)
    assert stacking.repair(end, jobs, jobs) is None
    spare = [0.26, -0.179]
    rim(end, spare, diameter, color)
    extra = stacking.repair(end, jobs, jobs[:1])
    assert extra and extra.mode == "rim"
    np.testing.assert_allclose(extra.obj.xy, spare, atol=0.006)
    np.testing.assert_allclose(extra.dst, [0, -0.1], atol=0.006)


def test_pair_slid_farther_than_loose_bowl():
    c = table((138, 87, 41))
    color = (231, 228, 221)
    diameter = 0.158
    dst = np.array([0.22, -0.15])
    spare = np.array([0.18, -0.10])
    pair = np.array([-0.06, -0.13])
    rim(c, spare, diameter, color)
    top = vision.bowls(c, vision.proposals(c), return_pool=True)[0]
    height = 1.3 * top.h
    t = np.linspace(0, 2 * np.pi, 100)
    lid = pair + diameter / 2 * np.c_[np.cos(t), np.sin(t)]
    cv2.fillConvexPoly(c.rgb, c.pixels(lid, height), color)
    # Project the elevated lip back onto a single-bowl estimate.
    w = 1.07 * top.w
    p = c.xy(c.project([*pair, c.z + height]), 0.42 * w)
    raised = replace(top, w=w, h=0.42 * w, xy=p)
    retry = stacking._separate_rims(c, [top, raised], dst, top, height, None)
    assert retry
    np.testing.assert_allclose(retry.obj.xy, spare, atol=0.005)
    np.testing.assert_allclose(retry.dst, pair, atol=0.005)
    # Without a confirmed receiver a lone circle cannot establish a pair.
    assert stacking._separate_rims(c, [top], dst, top, height, None) is None
    retry = stacking._separate_rims(c, [top], dst, top, height, pair)
    assert retry
    np.testing.assert_allclose(retry.dst, pair)


def test_incomplete_plan_looks_beyond_the_stack():
    c = table((182, 169, 97))
    diameter = 0.16
    dst = np.array([0.10, -0.045])
    color = (119, 82, 19)
    rim(c, dst, diameter, color)
    top = vision.bowls(c, vision.proposals(c), return_pool=True)[0]
    end = table((182, 169, 97))
    height = 1.3 * top.h
    t = np.linspace(0, 2 * np.pi, 100)
    lid = dst + diameter / 2 * np.c_[np.cos(t), np.sin(t)]
    cv2.fillConvexPoly(end.rgb, end.pixels(lid, height), color)
    spare = [-0.42, -0.08]
    rim(end, spare, diameter, (62, 45, 12))
    assert stacking._recover_rim(end, dst, top, height) is None
    retry = stacking._recover_rim(end, dst, top, height, short=True)
    assert retry
    np.testing.assert_allclose(retry.obj.xy, spare, atol=0.006)
    np.testing.assert_allclose(retry.dst, dst, atol=0.006)
    rim(end, [0.33, -0.08], diameter, color)
    assert stacking._recover_rim(end, dst, top, height, short=True) is None


def test_touching_lips_need_a_unique_spare():
    c = table((138, 87, 41))
    color = (231, 228, 221)
    diameter = 0.158
    dst = np.array([0.0, -0.10])
    rim(c, dst, diameter, color)
    top = vision.bowls(c, vision.proposals(c), return_pool=True)[0]
    c = table((138, 87, 41))
    t = np.linspace(0, 2 * np.pi, 100)
    lid = dst + diameter / 2 * np.c_[np.cos(t), np.sin(t)]
    height = 1.3 * top.h
    cv2.fillConvexPoly(c.rgb, c.pixels(lid, height), color)
    assert stacking._recover_rim(c, dst, top, height) is None
    spare = dst - [diameter, 0]
    rim(c, spare, diameter, color)
    retry = stacking._recover_rim(c, dst, top, height)
    assert retry
    np.testing.assert_allclose(retry.obj.xy, spare, atol=0.006)
    rim(c, dst + [diameter, 0], diameter, color)
    assert stacking._recover_rim(c, dst, top, height) is None


@pytest.mark.parametrize("diameter", [0.098, 0.134, 0.162])
def test_loaded_bowl_arc(diameter):
    c = table((138, 87, 41))
    c.wrist_metric_patch = unseen
    for xy in [(-0.23, -0.06), (0, -0.12), (0.23, -0.06)]:
        rim(c, xy, diameter, (222, 215, 212))
    jobs = skills.stack(c, vision.proposals(c), "stack bowls")
    assert len(jobs) == 2
    for job in jobs:
        a = agent(c)
        steps = execute(a, motion.transfer(a, job))
        assert min(carries(c, steps, a)) > 1.3 * job.obj.h + 0.57 * job.obj.h + 0.025
        nest = [tip(c, s) for s in steps if s.label in ("nest", "land")]
        np.testing.assert_allclose(
            np.diff(nest, axis=0), np.tile([0, 0, -0.006], (3, 1)), atol=0.0005
        )
        lift = next(s for s in steps if s.label == "lift")
        side = next(iter(lift.goals))
        rotation = chain(lift.goals[side][0], c.robot[side])[-1][1]
        assert -rotation[2, 0] > 0.96
