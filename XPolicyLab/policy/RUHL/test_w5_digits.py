"""RGB controls for selecting and handling molded digits.

When the source count matches the pad count but many pinches are empty,
compare the *locations* obtained from independent masks on the same view.
Add colorful distractors while keeping the original targets fixed. A
consistent count alone cannot distinguish a printed pattern from a set of
pieces. This check assumes matching paint and cannot diagnose a lost grasp.
"""

from dataclasses import replace

import cv2
import numpy as np
import pytest

from . import digits
from .test_hl_a import Replay
from .test_r8_w1 import digit_scene, glyph, item
from .vision import proposals


def test_check_weak_rims_when_strong_circles_crop_the_row(monkeypatch):
    from .test_r37_digits import textured_rims

    c = textured_rims(5)
    row = digits._rim_row(c)
    assert len(row) == 5
    monkeypatch.setattr(digits, "circles", lambda *args: row[:4])
    monkeypatch.setattr(digits, "_pad_edges", lambda *args, **kwargs: [])
    found = digits.pads(c, [])
    np.testing.assert_allclose([a.xy for a in found], [a.xy for a in row], atol=0.003)


def muted_scene(clutter):
    table = (32, 87, 51)
    paint = (173, 165, 143)
    c, _ = digit_scene(range(4), table=table, face=table, masked=False)
    centers = np.array(
        [[-0.30, -0.10], [-0.14, -0.15], [0.06, -0.15], [0.21, -0.10]]
    )
    for (u, v), value in zip(c.pixels(centers, 0.015), [5, 2, 9, 1]):
        tile = c.rgb[v - 48 : v + 48, u - 48 : u + 48]
        mask = glyph(value, 0)
        tile[cv2.dilate(mask, np.ones((5, 5), np.uint8)) > 0] = (44, 47, 29)
        tile[mask > 0] = paint
    u, v = c.pixels(centers[:1], 0.015)[0]
    cv2.circle(c.mask, (u, v), 38, 255, -1)
    if clutter:
        # Fragments of the same saturated print at the edge of the table.
        for x in (0.26, 0.32, 0.38, 0.44):
            u, v = c.pixels(np.array([[x, -0.24]]), 0.015)[0]
            cv2.ellipse(c.rgb, (u, v), (14, 22), 0, 0, 360, (37, 205, 246), -1)
    return c, centers


@pytest.mark.parametrize("clutter", [False, True])
def test_muted_group_recovers_masked_stroke(clutter):
    c, centers = muted_scene(clutter)
    found = digits.numbers(c, proposals(c))
    assert [v for _, _, v in found] == [9, 5, 2, 1]
    np.testing.assert_allclose(
        [a.xy for a, _, _ in found], centers[[2, 0, 1, 3]], atol=0.008
    )


def test_no_inferred_stroke_from_three_matches():
    c, centers = muted_scene(False)
    u, v = c.pixels(centers[:1], 0.015)[0]
    c.rgb[v - 48 : v + 48, u - 48 : u + 48] = (32, 87, 51)
    items = proposals(c)
    assert not digits._muted_faces(c, items, digits.pads(c, items))


def test_local_contrast_breaks_tie_with_uniform_table_fragments():
    c, _ = muted_scene(False)
    items = proposals(c)
    group = digits._muted_faces(c, items, digits.pads(c, items))
    assert len(group) == 4
    # Vary the illumination estimate on the pieces. A repeated table
    # color is more consistent but indistinguishable from its surround.
    pieces = [replace(p, color=p.color + 4 * i) for i, p in enumerate(group)]
    background = [
        replace(p, color=np.array([32, 87, 51]), contour=p.contour + [0, -230])
        for p in group
    ]
    assert digits._paint_cost(c, pieces) < digits._paint_cost(c, background)


def test_table_visible_inside_loops_does_not_replace_paint():
    table, paint = (205, 224, 250), (153, 70, 243)
    c, _ = digit_scene(range(4), table=table, face=table, masked=False)
    row = digits.pads(c, proposals(c))
    assert len(row) == 4
    faces = []
    for x in (-0.3, -0.1, 0.1, 0.3):
        xy = np.array([x, -0.15])
        center = tuple(c.pixels(xy[None], 0.015)[0])
        outline = cv2.ellipse2Poly(center, (15, 22), 0, 0, 360, 10)
        cv2.fillPoly(c.rgb, [outline], paint)
        cv2.ellipse(c.rgb, center, (9, 13), 0, 0, 360, table, -1)
        faces.append(replace(item(0.030, 0.044), xy=xy, contour=outline))
    group = digits._face_group(c, faces, row, np.median([p.w for p in row]))
    assert len(group) == len(row)
    for a in group:
        np.testing.assert_array_equal(a.color, paint)


@pytest.mark.parametrize(
    "shift, dark", [((0, 0), False), ((10, 23), False), ((10, 23), True)]
)
def test_wrist_retains_center_when_lower_stroke_clipped(shift, dark):
    c = Replay()
    color = np.array([218, 110, 186])
    source = replace(item(height=0.014), color=color)
    mask = glyph(2, -16, stroke=7)
    x, y, w, h = cv2.boundingRect(mask)
    offset = np.array(shift) * [1, -1]
    translation = 64 + offset - [x + w // 2, y + h // 2]
    transform = np.float32([[1, 0, translation[0]], [0, 1, translation[1]]])
    ink = cv2.warpAffine(mask, transform, (129, 129))
    patch = np.full((129, 129, 3), [215, 166, 224], np.uint8)
    patch[ink > 0] = color - (30 if dark else 0)

    def view(side, xy, height, half, ppm, with_mask):
        n = round(half * ppm)
        rgb = patch[64 - n : 65 + n, 64 - n : 65 + n]
        return rgb, np.full(rgb.shape[:2], 255, np.uint8)

    c.wrist_metric_patch = view
    reading = digits.read_wrist(c, "right", source)
    if dark:
        # A mismatched stroke outside the initial crop cannot move the grip.
        assert reading is None
        return
    value, seen = reading
    assert value == 2
    np.testing.assert_allclose(1000 * (seen.xy - source.xy), shift, atol=2)
    assert abs(np.rad2deg(seen.jaw) + 16) < 5


@pytest.mark.parametrize("angle", [-27, 0, 18])
def test_seven_grip_clears_hook_at_both_jaw_bearings(angle):
    mask = np.zeros((97, 97), np.uint8)
    cv2.polylines(mask, [np.int32([(39, 30), (58, 30), (42, 66)])], False, 1, 12)
    mask = cv2.warpAffine(mask, cv2.getRotationMatrix2D((48, 48), angle, 1), (97, 97))
    value, a = digits.glyph_pose(item(height=0.014), mask, [48, 48], 1000)
    assert value == 7
    vertical = np.array([-np.sin(a.jaw), np.cos(a.jaw)])
    for bias in np.deg2rad([-24, 48]):
        adjusted = digits._seven_grip(a, bias)
        grasp = replace(adjusted, jaw=a.jaw + bias)
        assert digits._jaw_span(grasp, bias) <= 0.088 * 0.74
        if bias < 0:
            assert adjusted.grasp_offset @ vertical < -0.006
            stem = np.array([-np.sin(grasp.jaw), np.cos(grasp.jaw)])
            assert adjusted.grasp_offset @ stem < -0.009
        pos = adjusted.xy + adjusted.grasp_offset
        u, v = np.rint(48 + pos * [1000, -1000]).astype(int)
        assert mask[v - 1 : v + 2, u - 1 : u + 2].all()


@pytest.mark.parametrize("value", [1, 3])
@pytest.mark.parametrize("drift", [0.006, 0.014])
def test_leave_centered_thin_strokes_but_repair_slipped_ones(value, drift):
    from .skills import Job
    from .test_r17_dolls_digits import metric_face

    c = Replay()
    source = replace(item(height=0.014), color=np.array([35, 58, 209]))
    job = Job(source, np.array([0.04, -0.05]), 0.003, "digit", digit=value)
    c.wrist_metric_patch = lambda *args: metric_face(value, 10, (drift, 0), 0.046)
    correction = digits.pad_correction(c, "right", job)
    assert (correction is not None) == (drift > 0.01)


def test_oblique_two_prefers_level_opposite_arm():
    from . import arm, motion
    from .skills import Job, arms
    from .test_hl_a import agent

    c = Replay()
    a = agent(c)
    value, tile = digits.glyph_pose(item(height=0.014), glyph(2, 42), [48, 48], 1000)
    assert value == 2
    tile = replace(tile, xy=np.array([-0.22, -0.195]))
    dst = np.array([0.17, -0.085])
    assert arms(c, tile.xy, dst)[0] == "right"
    job = Job(tile, dst, 0.003, "digit", -tile.jaw, digit=2)
    contacts = []
    for step in digits._place(a, job):
        if step is None:
            continue
        for _ in motion.interpolate(a.hold, step):
            pass
        if step.label in ("pinch", "release"):
            side, (q, _) = next(iter(step.goals.items()))
            assert side == "left"
            _, rotation = arm.chain(q, c.robot[side])[-1]
            assert abs(rotation[2, 1]) * 0.033 < 0.002
            contacts.append(step.label)
    assert contacts == ["pinch", "release"]


def test_oblique_three_limits_tip_acceleration_on_equal_length_carries():
    from . import arm, motion
    from .skills import Job
    from .test_hl_a import agent

    def peak_acceleration(x):
        c = Replay()
        a = agent(c)
        value, tile = digits.glyph_pose(
            item(height=0.014), glyph(3, -44), [48, 48], 1000
        )
        assert value == 3
        tile = replace(tile, xy=np.array([x - 0.415, -0.060]))
        job = Job(tile, np.array([x, -0.075]), 0.003, "digit", -tile.jaw, digit=3)
        tips = []
        for step in digits._place(a, job):
            if step is None:
                continue
            side = next(iter(step.goals))
            for _ in motion.interpolate(a.hold, step):
                if step.label == "carry":
                    p, rot = arm.chain(a.joints(side), c.robot[side])[-1]
                    tips.append(p + arm.TIP * rot[:, 0])
        return np.linalg.norm(np.diff(tips, n=2, axis=0), axis=1).max()

    # Translating the route to the far pad forces an angled pinch.
    assert peak_acceleration(0.085) < 0.7 * peak_acceleration(0.010)


@pytest.mark.parametrize("angle, repair", [(180, False), (90, True)])
def test_centered_eight_requires_visible_axis_error(angle, repair):
    from .skills import Job
    from .test_r17_dolls_digits import metric_face

    c = Replay()
    source = replace(item(height=0.014), color=np.array([35, 58, 209]))
    job = Job(source, np.array([-0.13, -0.07]), 0.003, "digit", digit=8)
    c.wrist_metric_patch = lambda *args: metric_face(8, angle, (0.004, 0), 0.046)
    assert (digits.pad_correction(c, "left", job) is not None) == repair
